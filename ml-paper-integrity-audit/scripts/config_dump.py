#!/usr/bin/env python3
"""Extract every hyper-parameter-like setting a repository defines, for comparison with the paper's tables.

Sources (static, nothing is imported or executed):
  - YAML / JSON / TOML / INI config files (flat key: value lines; nested keys joined with '.')
  - argparse  add_argument("--name", default=...)          (Python AST)
  - dataclass / class-level fields  name: type = value      (Python AST)
  - keyword arguments in calls to common trainer/optimizer constructors (lr=, batch_size=, ...)
  - shell / launch scripts:  --flag value  and  key=value  overrides
Usage: config_dump.py <repo_dir> [--grep lr,batch,epoch,seed,temperature] [--out hparams.csv]
       config_dump.py <repo_dir> --paper paper_hparams.csv [--compare hparam_compare.md]
         paper_hparams.csv: name,value,aliases,location   (aliases = code names split by '|', e.g. lr|learning_rate)
         verdicts: match / mismatch / ambiguous (paper value is one of several; resolve via the launch script) / not found
Vendored third-party directories (same rule as repo_scan.py) are skipped unless --include-vendored.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from repo_scan import SKIP_DIRS, vendored_dirs  # noqa: E402

HP_WORDS = re.compile(r"(lr|learning_rate|batch|epoch|step|warmup|decay|weight_decay|dropout|seed|temperature|top_[kp]|beta|eps|"
                      r"momentum|clip|grad|hidden|layers?|heads?|dim|width|depth|lambda|gamma|alpha|tau|coef|coeff|entropy|"
                      r"max_(new_)?tokens|max_len|seq_len|num_|n_|k\b|shots?|samples?|rollouts?|envs?|horizon|update|schedule|optim)", re.I)
CALL_NAMES = re.compile(r"(Adam\w*|SGD|RMSprop|Trainer|TrainingArguments|\w*Config|\w*Args|optax\.\w+|LoraConfig|SamplingParams|DataLoader)$")


def lit(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        try:
            return ast.unparse(node)[:80]
        except Exception:
            return "?"


def from_python(p: Path, rel: str, rows: list):
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            if fn.endswith("add_argument") and node.args:
                name = lit(node.args[0])
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                if "default" in kw:
                    rows.append((rel, node.lineno, "argparse", str(name).lstrip("-"), lit(kw["default"])))
            elif CALL_NAMES.search(fn.split(".")[-1]) or CALL_NAMES.search(fn):
                for k in node.keywords:
                    if k.arg and HP_WORDS.search(k.arg):
                        rows.append((rel, node.lineno, f"call:{fn[:40]}", k.arg, lit(k.value)))
        elif isinstance(node, ast.ClassDef):
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                    v = st.value
                    if isinstance(v, ast.Call) and ast.unparse(v.func).endswith("field"):
                        kw = {k.arg: k.value for k in v.keywords}
                        v = kw.get("default", v)
                    rows.append((rel, st.lineno, f"class:{node.name}", st.target.id, lit(v)))
        elif isinstance(node, ast.Assign) and isinstance(getattr(node, "col_offset", 1), int) and node.col_offset == 0:
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper() and HP_WORDS.search(t.id):
                    rows.append((rel, node.lineno, "module-const", t.id, lit(node.value)))


def flatten(prefix, o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(o, list) and len(o) <= 8 and all(not isinstance(x, (dict, list)) for x in o):
        out.append((prefix, o))
    elif not isinstance(o, list):
        out.append((prefix, o))


def from_config(p: Path, rel: str, rows: list):
    t = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix == ".json":
        try:
            out = []
            flatten("", json.loads(t), out)
            rows += [(rel, 0, "json", k, v) for k, v in out]
        except Exception:
            pass
        return
    stack = []  # (indent, key) for simple YAML nesting
    for i, line in enumerate(t.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith(("#", ";", "//")):
            continue
        m = re.match(r"^(\s*)([\w.\-\[\]\"']+)\s*[:=]\s*(.*?)\s*(#.*)?$", line)
        if not m:
            continue
        ind, key, val = len(m.group(1)), m.group(2).strip("\"'[]"), m.group(3)
        while stack and stack[-1][0] >= ind:
            stack.pop()
        if val == "" or val in ("|", ">"):
            stack.append((ind, key))
            continue
        full = ".".join([k for _, k in stack] + [key])
        rows.append((rel, i, p.suffix.lstrip("."), full, val.strip("\"'")))


def from_shell(p: Path, rel: str, rows: list):
    t = p.read_text(encoding="utf-8", errors="replace").replace("\\\n", " ")
    for i, line in enumerate(t.splitlines(), 1):
        if line.strip().startswith("#"):
            continue
        for m in re.finditer(r"--([\w.\-]+)[ =]([^\s\\-][^\s\\]*)", line):
            rows.append((rel, i, "cli", m.group(1), m.group(2)))
        for m in re.finditer(r"(?:^|\s)([\w.]+(?:\.[\w]+)+)=([^\s\\]+)", line):  # hydra-style a.b=c
            rows.append((rel, i, "override", m.group(1), m.group(2)))


def same(a: str, b) -> bool:
    a, b = str(a).strip().strip("\"'").lower(), str(b).strip().strip("\"'").lower()
    try:
        x, y = float(a.replace(",", "")), float(b.replace(",", ""))
        return abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-30)
    except ValueError:
        return a == b


def compare(paper: str, rows: list) -> str:
    norm = lambda k: re.sub(r"[^a-z0-9]", "", str(k).split(".")[-1].lower())  # noqa: E731
    out = ["# Hyperparameters: paper vs code", "", "| verdict | parameter | paper location | paper value | code value (file:line) |", "|---|---|---|---|---|"]
    count = {}
    with open(paper, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            names = {norm(x) for x in [r["name"], *(r.get("aliases") or "").split("|")] if x.strip()}
            hits = [h for h in rows if norm(h[3]) in names]
            good = [h for h in hits if same(r["value"], h[4])]
            verdict = "not found" if not hits else "mismatch" if not good else "match" if len(good) == len(hits) else "ambiguous"
            count[verdict] = count.get(verdict, 0) + 1
            shown = "; ".join(f"{str(h[4])[:30]} ({h[0]}:{h[1]})" for h in (good[:2] + [h for h in hits if h not in good][:4]))
            out.append(f"| {verdict} | {r['name']} | {r.get('location') or ''} | {r['value']} | {shown.replace('|', '/')} |")
    return "\n".join(out[:2] + ["- " + "，".join(f"{k} {v}" for k, v in count.items()), ""] + out[2:]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--grep", default="")
    ap.add_argument("--include-vendored", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--paper", default="", help="paper_hparams.csv to compare with")
    ap.add_argument("--compare", default="", help="write the comparison here")
    a = ap.parse_args()
    root = Path(a.repo).resolve()
    vend = [] if a.include_vendored else vendored_dirs(root)
    rows: list = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        rel = str(p.relative_to(root))
        if any(rel == v or rel.startswith(v + "/") for v in vend) or re.search(r"(^|/)tests?/", rel):
            continue
        if p.stat().st_size > 2_000_000:
            continue
        if p.suffix == ".py":
            from_python(p, rel, rows)
        elif p.suffix in (".yaml", ".yml", ".toml", ".ini", ".cfg", ".gin") or (p.suffix == ".json" and "config" in rel.lower()):
            from_config(p, rel, rows)
        elif p.suffix in (".sh", ".bash", ".slurm") or p.name in ("Makefile",):
            from_shell(p, rel, rows)
    if a.paper:
        md = compare(a.paper, rows)
        if a.compare:
            Path(a.compare).write_text(md, encoding="utf-8")
        print(md)
    if a.grep:
        rx = re.compile("|".join(re.escape(x) for x in a.grep.split(",")), re.I)
        rows = [r for r in rows if rx.search(str(r[3]))]
    else:
        rows = [r for r in rows if HP_WORDS.search(str(r[3])) or r[2] in ("cli", "override", "argparse")]
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "line", "source", "key", "value"])
            w.writerows(rows)
    by_key = {}
    for r in rows:
        by_key.setdefault(r[3].split(".")[-1].lower(), set()).add(str(r[4])[:40])
    print(f"{len(rows)} settings from {len({r[0] for r in rows})} files; vendored skipped: {vend}")
    print("keys with more than one value across the repo (check which one the paper used):")
    for k, v in sorted(by_key.items()):
        if len(v) > 1:
            print(f"  {k}: {sorted(v)[:8]}")


if __name__ == "__main__":
    main()
