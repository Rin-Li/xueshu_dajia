#!/usr/bin/env python3
"""Data-level leakage check: train/val/test overlap and evaluation items hidden in prompts, few-shot files or code.

Usage:
  leakage_check.py --auto <data_dir>                      # split files detected by name (train/val/dev/test/eval)
  leakage_check.py --train a.jsonl --test b.jsonl [--val c.jsonl]
  options: --field question --field input ...            # which record fields hold the item text (default: all strings)
           --search-repo <repo_dir>                       # look for test items inside prompts / few-shot files / code
           --jaccard 0.8  --out leakage.md
Formats: .jsonl .json .csv .tsv .txt (one item per line) .xlsx (stdlib reader). Parquet is reported as unreadable.
Method: exact match on normalized text (sha1) + near-duplicates via word 8-gram MinHash/LSH, verified by exact Jaccard.
Standard library only; never imports or executes repository code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
SPLIT_RE = {"train": re.compile(r"(^|[_\-./])(train|training)([_\-./]|$)", re.I),
            "val": re.compile(r"(^|[_\-./])(val|valid|validation|dev)([_\-./]|$)", re.I),
            "test": re.compile(r"(^|[_\-./])(test|eval|evaluation|heldout|held_out)([_\-./]|$)", re.I)}
ID_KEY = re.compile(r"(^|_)(id|ids|idx|index|uuid|key|hash|path|file|url)$", re.I)
TEXT_EXT = {".jsonl", ".json", ".csv", ".tsv", ".txt", ".xlsx"}
NP = 64          # MinHash permutations
BANDS, ROWS = 16, 4
SHINGLE = 8


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z\u3040-\u30ff\u4e00-\u9fff]+", " ", t.lower()).split())


def records(path: Path, fields: list[str]) -> list[str]:
    suf = path.suffix.lower()
    def from_obj(o):
        if isinstance(o, str):
            return o
        if isinstance(o, dict):
            if fields:
                return " ".join(str(o.get(f, "")) for f in fields)
            return " ".join(str(v) for k, v in o.items() if isinstance(v, (str, int, float)) and not isinstance(v, bool)
                            and not ID_KEY.search(str(k)))
        if isinstance(o, list):
            return " ".join(from_obj(x) for x in o)
        return str(o)
    try:
        if suf == ".jsonl":
            out = []
            for line in path.open(encoding="utf-8", errors="replace"):
                line = line.strip()
                if line:
                    try:
                        out.append(from_obj(json.loads(line)))
                    except json.JSONDecodeError:
                        out.append(line)
            return out
        if suf == ".json":
            o = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(o, dict):
                lists = [v for v in o.values() if isinstance(v, list)]
                o = max(lists, key=len) if lists else [o]
            return [from_obj(x) for x in o]
        if suf in (".csv", ".tsv"):
            rd = csv.DictReader(path.open(encoding="utf-8", errors="replace"), delimiter="\t" if suf == ".tsv" else ",")
            return [from_obj(r) for r in rd]
        if suf == ".txt":
            return [l for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if suf == ".xlsx":
            from xlsx_rows import rows
            rs = rows(str(path))
            if not rs:
                return []
            h = rs[0]
            return [from_obj(dict(zip(h, r))) for r in rs[1:]]
    except Exception as ex:
        print(f"[warn] cannot read {path}: {ex}")
    return []


def shingles(t: str) -> set[str]:
    w = t.split()
    if len(w) < SHINGLE:
        return {t} if t else set()
    return {" ".join(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def minhash(sh: set[str]) -> tuple[int, ...]:
    if not sh:
        return tuple([0] * NP)
    hs = [int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") for s in sh]
    return tuple(min((h ^ (0x9E3779B97F4A7C15 * (k + 1))) & 0xFFFFFFFFFFFFFFFF for h in hs) for k in range(NP))


def overlap(a: list[str], b: list[str], thr: float):
    an, bn = [norm(x) for x in a], [norm(x) for x in b]
    exact_idx = defaultdict(list)
    for i, t in enumerate(an):
        if len(t) >= 20:
            exact_idx[hashlib.sha1(t.encode()).hexdigest()].append(i)
    exact = [(exact_idx[hashlib.sha1(t.encode()).hexdigest()][0], j) for j, t in enumerate(bn)
             if len(t) >= 20 and hashlib.sha1(t.encode()).hexdigest() in exact_idx]
    exact_j = {j for _, j in exact}
    ash = [shingles(t) for t in an]
    bsh = [shingles(t) for t in bn]
    buckets = defaultdict(list)
    for i, s in enumerate(ash):
        if len(s) >= 2:
            m = minhash(s)
            for bnd in range(BANDS):
                buckets[(bnd, m[bnd * ROWS:(bnd + 1) * ROWS])].append(i)
    near = []
    for j, s in enumerate(bsh):
        if j in exact_j or len(s) < 2:
            continue
        m = minhash(s)
        cands = set()
        for bnd in range(BANDS):
            cands.update(buckets.get((bnd, m[bnd * ROWS:(bnd + 1) * ROWS]), []))
        best = (0.0, None)
        for i in cands:
            jac = len(s & ash[i]) / len(s | ash[i])
            if jac > best[0]:
                best = (jac, i)
        if best[0] >= thr:
            near.append((best[1], j, best[0]))
    return exact, near


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto")
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--field", action="append", default=[])
    ap.add_argument("--search-repo")
    ap.add_argument("--group-key", action="append", default=[], help="record field whose values must not be shared across splits (scene_id, patient_id, repo, source, ...)")
    ap.add_argument("--jaccard", type=float, default=0.8)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    splits = {"train": [Path(x) for x in a.train], "val": [Path(x) for x in a.val], "test": [Path(x) for x in a.test]}
    if a.auto:
        for p in Path(a.auto).rglob("*"):
            if p.is_file() and p.suffix.lower() in TEXT_EXT | {".parquet"} and ".git" not in p.parts:
                for k, rx in SPLIT_RE.items():
                    if rx.search(p.name) or rx.search(p.parent.name):
                        splits[k].append(p)
                        break
    md = ["# leakage_check", ""]
    data = {}
    groups = {k: defaultdict(set) for k in splits}

    def collect_groups(split, path):
        if not a.group_key or path.suffix.lower() not in (".jsonl", ".json", ".csv", ".tsv"):
            return
        try:
            if path.suffix.lower() == ".jsonl":
                objs = [json.loads(l) for l in path.open(encoding="utf-8", errors="replace") if l.strip()]
            elif path.suffix.lower() == ".json":
                o = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                objs = o if isinstance(o, list) else max([v for v in o.values() if isinstance(v, list)] or [[o]], key=len)
            else:
                objs = list(csv.DictReader(path.open(encoding="utf-8", errors="replace"), delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
            for ob in objs:
                if isinstance(ob, dict):
                    for g in a.group_key:
                        if g in ob:
                            groups[split][g].add(str(ob[g]))
        except Exception as ex:
            md.append(f"- ⚠ group key read failed for {path}: {ex}")
    for k, ps in splits.items():
        items = []
        for p in ps:
            if p.suffix.lower() == ".parquet":
                md.append(f"- ⚠ {p}: parquet not readable with the standard library — convert or check manually")
                continue
            r = records(p, a.field)
            collect_groups(k, p)
            items += r
            md.append(f"- {k}: {p} ({len(r)} items)")
        data[k] = items
    md.append("")
    for x, y in (("train", "test"), ("val", "test"), ("train", "val")):
        if not data.get(x) or not data.get(y):
            continue
        ex, nr = overlap(data[x], data[y], a.jaccard)
        n = len(data[y])
        md += [f"## {x} ↔ {y}", f"- exact duplicates (normalized): {len(ex)} / {n} {y} items ({100*len(ex)/max(n,1):.2f}%); distinct {y} texts: {len({norm(data[y][j]) for _, j in ex})} / {len({norm(t) for t in data[y]})}",
               f"- near-duplicates (8-gram Jaccard ≥ {a.jaccard}): {len(nr)} ({100*len(nr)/max(n,1):.2f}%)"]
        for i, j in ex[:8]:
            md.append(f"  - exact: {y}[{j}] = {x}[{i}]: {data[y][j][:140]!r}")
        for i, j, jac in sorted(nr, key=lambda t: -t[2])[:8]:
            md.append(f"  - near {jac:.2f}: {y}[{j}] {data[y][j][:100]!r} ~ {x}[{i}] {data[x][i][:100]!r}")
        md.append("")

    for g in a.group_key:
        md.append(f"## group key `{g}` shared across splits")
        for x, y in (("train", "test"), ("val", "test"), ("train", "val")):
            gx, gy = groups[x].get(g, set()), groups[y].get(g, set())
            if gx and gy:
                sh = gx & gy
                md.append(f"- {x} ↔ {y}: {len(sh)} of {len(gy)} {y} groups also in {x}" + (f" (e.g. {sorted(sh)[:5]})" if sh else ""))
        md.append("")

    if a.search_repo and data.get("test"):
        root = Path(a.search_repo)
        test_split_files = {p.resolve() for p in splits["test"]}
        tn = [(j, norm(t)) for j, t in enumerate(data["test"]) if len(norm(t).split()) >= 12]
        idx = defaultdict(set)
        for j, t in tn:
            for s in list(shingles(t))[:40]:
                idx[s].add(j)
        hits = defaultdict(lambda: defaultdict(int))
        for p in root.rglob("*"):
            if not p.is_file() or ".git" in p.parts or p.resolve() in test_split_files or p.stat().st_size > 20_000_000:
                continue
            if p.suffix.lower() not in {".py", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".md", ".csv", ".tsv", ".j2", ".jinja", ".prompt", ".ipynb"}:
                continue
            t = norm(p.read_text(encoding="utf-8", errors="replace"))
            for s in shingles(t):
                for j in idx.get(s, ()):
                    hits[str(p.relative_to(root))][j] += 1
        md += ["## test items found inside other repo files (prompts, few-shot pools, code, configs)", ""]
        found = 0
        for f, d in sorted(hits.items(), key=lambda kv: -len(kv[1])):
            strong = [j for j, c in d.items() if c >= 3]
            if strong:
                found += 1
                md.append(f"- {f}: {len(strong)} test items share ≥3 8-grams (e.g. test[{strong[0]}]: {data['test'][strong[0]][:120]!r})")
        if not found:
            md.append("- none")
        md.append("")
        md.append("Note: shared 8-grams can be legitimate (instructions, templates, the dataset loader itself). Open each file.")
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
