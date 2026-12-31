#!/usr/bin/env python3
"""Static scan of an ML paper's code repository. Never executes repository code.

Usage: repo_scan.py <repo_dir> [--claims claims.csv] [--paper-date YYYY-MM-DD] [--out repo_scan.md]

Sections:
  1 inventory     what exists: train/eval entry points, configs, result files, logs, notebooks, checkpoints
  2 red flags     regex leads (confirm each by reading the file):
                  leakage: TEST_IN_TRAIN, SELECT_ON_TEST, FEWSHOT_FROM_TEST, INDEX_HAS_TEST, LABEL_IN_INPUT,
                           EVAL_ON_TRAIN, PREPROC_LEAK, THRESHOLD_ON_TEST
                  manipulation: SEED_SEARCH, RETRY_UNTIL, RESULT_OVERRIDE, CACHED_PREDICTIONS, EVAL_SUBSET,
                                RANDOM_IN_EVAL, DUMMY_CODE, HARDCODED_RESULT
                  evaluation logic (Python AST, not single-line regex):
                                ORACLE_METRIC, PRED_FROM_GOLD, ERROR_DROPPED, TEST_DROP_LAST
  2b security     SEC_EXEC, SEC_FETCH_RUN, SEC_OBFUSCATION, SEC_UNSAFE_LOAD, SEC_SECRETS_NET, SEC_PERSISTENCE,
                  SEC_INSTALL_HOOK, SEC_PTH_FILE
  3 tracing       every claim value from claims.csv searched in result files / logs / code / README
  4 git timeline  commits vs paper date, result files added without code changes
The only external program run is `git log` (read-only) when a .git directory exists.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "site-packages", "build", "dist", ".mypy_cache"}
CODE_EXT = {".py", ".sh", ".bash", ".jl", ".r", ".R", ".lua", ".cpp", ".cu", ".js", ".ts"}
CFG_EXT = {".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".gin", ".jsonnet"}
RES_EXT = {".xlsx", ".csv", ".tsv", ".json", ".jsonl", ".log", ".txt", ".out", ".md", ".tex", ".npy", ".pkl", ".pt", ".ckpt", ".safetensors", ".h5"}
RES_DIR_HINT = re.compile(r"(^|/)(results?|outputs?|logs?|runs|wandb|eval(uation)?s?|experiments?|tables?|figures?|plots?|scores?)(/|$)", re.I)
MAX_BYTES = 2_000_000

PATTERNS = {
    # test data touching training / model selection
    "TEST_IN_TRAIN": (re.compile(r"(test_(loader|dataset|data|set|split|ds)|split\s*=\s*['\"]test['\"]|X_test|y_test|\[['\"]test['\"]\])", re.I),
                      "train", "test split referenced in a training/finetuning file — check it is only used for final reporting"),
    "SELECT_ON_TEST": (re.compile(r"((best|max|min|early.?stop|patience|select|save).{0,40}test_?(acc|loss|score|metric|f1|result))|"
                                  r"(test_?(acc|loss|score|metric|f1).{0,30}(>|<|>=|<=)\s*best)", re.I),
                       "any", "model/checkpoint/hyper-parameter selection appears to use test metrics"),
    "SEED_SEARCH": (re.compile(r"for\s+\w*seed\w*\s+in\s+(range\(\s*\d{2,}|\[[^\]]{20,}\])|seeds?\s*=\s*(range\(\s*\d{2,}|\[(\s*\d+\s*,){5,})", re.I),
                    "any", "loop over many seeds — check whether the reported number is a mean or a best-of"),
    "EVAL_SUBSET": (re.compile(r"(\.select\(\s*range\(|\[\s*:\s*\d{2,}\s*\]|\.head\(\s*\d+|\.sample\(\s*n\s*=|max_(eval_)?samples\s*=\s*\d+|num_(eval|test)_samples\s*=\s*\d+|"
                               r"(skip|exclude|ignore|blacklist|filter)\w*\s*[=(])", re.I),
                    "eval", "evaluation set sliced/filtered — check the paper discloses the subset"),
    "PREPROC_LEAK": (re.compile(r"(fit_transform\(\s*(X|data|df|features)\b(?!_train))|(\.fit\(\s*(X|data|df|features)\s*[,)])", re.I),
                     "any", "preprocessing fitted on full data (possible train/test leakage) — check it happens after the split"),
    "DUMMY_CODE": (re.compile(r"(raise\s+NotImplementedError|#\s*TODO|#\s*FIXME|placeholder|dummy|fake_(result|score|acc)|hard.?coded)", re.I),
                   "any", "unfinished/dummy code — check whether it sits on the path that produced reported numbers"),
    "RANDOM_IN_EVAL": (re.compile(r"(np\.random\.(rand|uniform|normal|randn)|random\.(random|uniform|gauss))\s*\(", re.I),
                       "eval", "random numbers generated inside evaluation/metric code — check they are not added to scores"),
    # leakage of test data into prompts / retrieval / training data construction
    "FEWSHOT_FROM_TEST": (re.compile(r"((few.?shot|demo(nstration)?s?|exemplars?|in.?context|icl|shots?)\w*.{0,60}(test|eval)\w*)|((test|eval)\w*.{0,60}(few.?shot|demo(nstration)?s?|exemplars?|shots?)\b)", re.I),
                          "any", "few-shot / in-context examples possibly drawn from the evaluation split — check they are disjoint from scored items"),
    "INDEX_HAS_TEST": (re.compile(r"((index|corpus|retriev\w*|knowledge.?base|kb|memory|faiss|bm25|vector.?store)\w*.{0,60}(test|eval)_?(set|split|data|ds|questions?))", re.I),
                       "any", "retrieval index / memory built from evaluation data — check scored items cannot retrieve themselves"),
    "LABEL_IN_INPUT": (re.compile(r"(prompt|input|context|query|text)\w*\s*(\+?=|\.format\(|f['\"]).{0,120}\b(gold|label|answer|target|ground.?truth|y_true)\b", re.I),
                       "eval", "gold label/answer interpolated into the model input at evaluation — check it is not visible to the model"),
    "EVAL_ON_TRAIN": (re.compile(r"(split\s*=\s*['\"]train['\"]|train_(loader|dataset|data|set|ds)|X_train|\[['\"]train['\"]\])", re.I),
                      "eval", "evaluation script reads the training split — check reported numbers are not training accuracy"),
    # result manipulation
    "RESULT_OVERRIDE": (re.compile(r"((acc|accuracy|score|f1|bleu|rouge|reward|return|success|win_?rate|pass_?at|result|metric)s?\w*(\[[^\]]+\])?\s*=\s*-?\d+\.\d+\s*(#.*)?$)", re.I),
                        "any", "metric variable assigned a literal number — check it is not overwriting a computed result"),
    "RETRY_UNTIL": (re.compile(r"(while\s+.{0,40}(acc|score|reward|return|loss|metric|success)\w*\s*[<>]=?)|((if|while)\s+.{0,40}(acc|score|metric)\w*\s*[<>]=?.{0,40}(retry|rerun|continue|again|resample))", re.I),
                    "any", "loop re-running until a metric crosses a threshold — check for best-of-N without disclosure"),
    "CACHED_PREDICTIONS": (re.compile(r"(load|read|open)\w*\(.{0,80}(pred(iction)?s?|outputs?|results?|answers?|generations?)\w*\.(json|jsonl|csv|pkl|npy|txt)", re.I),
                           "eval", "evaluation reads precomputed predictions/results — check where those files come from"),
    "THRESHOLD_ON_TEST": (re.compile(r"((threshold|temperature|calibrat\w*|cutoff|alpha|lambda)\w*.{0,60}(test|eval)_?(set|split|data|labels?|y))", re.I),
                          "any", "threshold / calibration fitted on evaluation data — check it uses a held-out split"),
}

AST_WHY = {
    "ORACLE_METRIC": "an item counts as correct if ANY candidate matches the gold label (top-k / best-of-k / optimistic tie-break) — check the paper calls it that and that baselines are scored the same way",
    "PRED_FROM_GOLD": "the prediction is overwritten after comparing it with the gold label — check the saved predictions and metric are not oracle-corrected",
    "ERROR_DROPPED": "items that raise an exception are skipped in evaluation code — check they are counted as wrong, and the denominator",
    "TEST_DROP_LAST": "test loader drops the last incomplete batch — scored test set depends on batch size; check baselines use the same batch size",
}
GOLD = re.compile(r"(^|_)(gold|labels?|answers?|targets?|truths?|gt|references?|y_true|solutions?)(_|s?$)", re.I)
GUESS = re.compile(r"(pred|guess|candidate|cand|topk|top_k|vote|hyp|sampl|generat|output|response|completion|pair|neighbou?r|label)", re.I)
VERDICT = re.compile(r"(correct|right|hit|match|acc|success|solved|score|passed|ok$)", re.I)


def ast_leads(text: str, is_eval: bool) -> list[tuple[str, int]]:
    """Evaluation-logic leads that need more than one line of context."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    names = lambda n: {x.id for x in ast.walk(n) if isinstance(x, ast.Name)} | {x.attr for x in ast.walk(n) if isinstance(x, ast.Attribute)}  # noqa: E731
    has_gold = lambda n: any(GOLD.search(x) for x in names(n))  # noqa: E731
    out = set()

    def compares_gold(test, loop_vars):
        """loop variable == gold (exactly one side holds the loop variable, the other side a gold name)"""
        for c in ast.walk(test):
            if isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Eq):
                for a, b in ((c.left, c.comparators[0]), (c.comparators[0], c.left)):
                    if names(a) & loop_vars and not names(b) & loop_vars and has_gold(b):
                        return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            lv = names(node.target)
            for st in ast.walk(node):
                if not isinstance(st, ast.If) or not compares_gold(st.test, lv):
                    continue
                for a in st.body:
                    if isinstance(a, ast.Return) and isinstance(a.value, ast.Constant) and a.value.value in (True, 1):
                        out.add(("ORACLE_METRIC", st.lineno))
                    if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name):
                        t = a.targets[0].id
                        if isinstance(a.value, ast.Constant) and a.value.value in (True, 1) and VERDICT.search(t):
                            out.add(("ORACLE_METRIC", st.lineno))
                        elif names(a.value) & lv and GUESS.search(t):
                            out.add(("PRED_FROM_GOLD", a.lineno))
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else ""
            if fn in ("any", "max") and node.args and isinstance(node.args[0], (ast.GeneratorExp, ast.ListComp)):
                g = node.args[0]
                lv = set().union(*(names(c.target) for c in g.generators))
                over_guess = any(GUESS.search(x) and not GOLD.search(x) for c in g.generators for x in names(c.iter) | names(c.target))
                scored = compares_gold(g.elt, lv) if fn == "any" else (isinstance(g.elt, ast.Call) and has_gold(g.elt) and bool(names(g.elt) & lv))
                if over_guess and scored:
                    out.add(("ORACLE_METRIC", node.lineno))
            dl = next((k for k in node.keywords if k.arg == "drop_last"), None)
            if dl and isinstance(dl.value, ast.Constant) and dl.value.value is True and node.args and re.search(r"(^|_)test", " ".join(names(node.args[0])), re.I):
                out.add(("TEST_DROP_LAST", node.lineno))
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.In) and has_gold(node.left) and len(names(node.left)) <= 3:
            right = node.comparators[0]
            if is_eval and any(re.search(r"(pred|top_?k|cand|guess|output|response|generat|completion)", x, re.I) for x in names(right)):
                out.add(("ORACLE_METRIC", node.lineno))
        if isinstance(node, ast.If) and re.search(r"['\"]test['\"]", ast.unparse(node.test)) and not isinstance(node.test, ast.UnaryOp):
            if any(isinstance(o, (ast.NotEq, ast.NotIn)) for c in ast.walk(node.test) if isinstance(c, ast.Compare) for o in c.ops):
                continue
            for a in node.body:
                if isinstance(a, ast.Assign) and isinstance(a.value, ast.Constant) and a.value.value is True and "drop_last" in names(a.targets[0]):
                    out.add(("TEST_DROP_LAST", a.lineno))
        if is_eval and isinstance(node, (ast.For, ast.While)):
            for tr in (x for x in ast.walk(node) if isinstance(x, ast.Try)):
                for h in tr.handlers:
                    if any(isinstance(b, ast.Continue) for b in h.body) or all(isinstance(b, ast.Pass) for b in h.body):
                        out.add(("ERROR_DROPPED", h.lineno))
    return sorted(out, key=lambda x: x[1])


# supply-chain / malicious-code checks (also protects the auditor); scanned in every file, not only code
SECURITY = {
    "SEC_EXEC": re.compile(r"((?<![.\w])(?<!def )eval\((?!\))|(?<![.\w])exec\(|__import__\(|compile\(.{0,40}exec|os\.system\(|subprocess\.\w+\(.{0,80}shell\s*=\s*True|pty\.spawn)"),
    "SEC_FETCH_RUN": re.compile(r"(curl|wget)[^|\n]{0,200}\|\s*(ba|z)?sh|pip\s+install\s+(git\+|https?://)|requests\.get\(.{0,120}\)\.(text|content).{0,40}(exec|eval)", re.I),
    "SEC_OBFUSCATION": re.compile(r"(base64\.b64decode|codecs\.decode\(.{0,40}rot|zlib\.decompress|marshal\.loads|bytes\.fromhex|\\x[0-9a-f]{2}(\\x[0-9a-f]{2}){15,}|[A-Za-z0-9+/]{200,}={0,2})", re.I),
    "SEC_UNSAFE_LOAD": re.compile(r"(pickle\.loads?\(|joblib\.load\(|torch\.load\((?![^)]*weights_only\s*=\s*True)|yaml\.load\((?![^)]*Loader\s*=\s*yaml\.SafeLoader)|np\.load\([^)]*allow_pickle\s*=\s*True|trust_remote_code\s*=\s*True)"),
    "SEC_SECRETS_NET": re.compile(r"(os\.environ|getenv|\.ssh|id_rsa|\.aws|\.netrc|keychain|cookies?\b).{0,120}(requests\.(post|put)|urlopen|socket|smtplib|webhook|discord|telegram)|(requests\.(post|put)|urlopen).{0,120}(os\.environ|getenv|\.ssh|\.aws)", re.I),
    "SEC_PERSISTENCE": re.compile(r"((>>?|open\(|write_text\(|copy\w*\().{0,80}(~|home|expanduser|\$HOME).{0,40}(\.bashrc|\.zshrc|\.profile|\.ssh/|authorized_keys|\.claude/|LaunchAgents|crontab)|crontab\s+-[el]?\s*[^-]|site-packages.{0,40}\.pth)", re.I),
    "SEC_INSTALL_HOOK": re.compile(r"(cmdclass\s*=|class\s+\w+\((install|develop|egg_info|build_py)\)|post_?install|preinstall|\"(pre|post)install\"\s*:)", re.I),
}


VENDOR_NAMES = re.compile(r"^(third_?party|vendor(ed)?|external|extern|deps|submodules?|LLaMA-Factory|verl|transformers|trl|peft|lm-evaluation-harness|open_clip|fairseq|mmdetection|detectron2|nanoGPT|OpenRLHF|vllm|DeepSpeed|Megatron-LM|alignment-handbook|axolotl|torchtune)$", re.I)


def vendored_dirs(root: Path) -> list[str]:
    """Top-level or second-level directories that look like copies of third-party projects."""
    out = []
    for d in list(root.iterdir()) + [x for y in root.iterdir() if y.is_dir() and y.name not in SKIP_DIRS for x in y.iterdir()]:
        if not d.is_dir() or d.name in SKIP_DIRS or d.name.startswith("."):
            continue
        own_pkg = any((d / f).exists() for f in ("setup.py", "pyproject.toml", "setup.cfg")) and (d / "LICENSE").exists()
        if VENDOR_NAMES.match(d.name) or own_pkg:
            if d != root:
                out.append(str(d.relative_to(root)))
    return sorted(set(out))


def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and not any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            yield p


def xlsx_text(p: Path) -> str:
    """Cell values of an .xlsx (stdlib zip+xml only; formulas are not evaluated). One row per line, tab-separated."""
    import zipfile
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    out = []
    with zipfile.ZipFile(p) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si"):
                shared.append("".join(t.text or "" for t in si.iter(ns + "t")))
        for name in sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")):
            out.append(f"## {name}")
            for row in ET.fromstring(z.read(name)).iter(ns + "row"):
                vals = []
                for c in row.iter(ns + "c"):
                    v = c.find(ns + "v")
                    t = c.get("t")
                    if t == "inlineStr":
                        vals.append("".join(x.text or "" for x in c.iter(ns + "t")))
                    elif v is not None:
                        vals.append(shared[int(v.text)] if t == "s" and v.text and v.text.isdigit() and int(v.text) < len(shared) else (v.text or ""))
                    else:
                        vals.append("")
                out.append("\t".join(vals))
    return "\n".join(out)


def read_text(p: Path) -> str:
    try:
        if p.suffix.lower() == ".xlsx":
            return xlsx_text(p) if p.stat().st_size < 50_000_000 else ""
        if p.stat().st_size > MAX_BYTES:
            return ""
        if p.suffix == ".ipynb":
            nb = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            cells = nb.get("cells", [])
            return "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code")
        raw = p.read_bytes()
        if b"\x00" in raw[:8192]:
            return ""  # binary file: never regex-search raw bytes
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return ""


TRAIN_BODY = re.compile(r"(optax\.|torch\.optim|optimizer\.step|\.backward\(|jax\.grad|value_and_grad|train_step|update_step|trainer\.train|\.fit\()")
EVAL_BODY = re.compile(r"(def evaluate|calc_acc|def \w*(accuracy|_acc|score)\w*\(|def eval_|evaluate\(|compute_metrics|accuracy_score|\bpass@|exact_match|test_acc|eval_returns?)")
MAIN_RE = re.compile(r"if __name__ == ['\"]__main__['\"]|@hydra\.main|tyro\.cli|argparse\.ArgumentParser|fire\.Fire")


def role(rel: str, text: str = "") -> str:
    r = rel.lower()
    if re.search(r"(^|/|_)(train|finetune|fine_tune|pretrain|fit|sft|rl_?train|learn)\w*\.(py|sh|ipynb)$", r):
        return "train"
    if re.search(r"(^|/|_)(eval|evaluate|evaluation|test|inference|infer|predict|benchmark|score|metric)s?\w*\.(py|sh|ipynb)$", r) and "tests/" not in r:
        return "eval"
    if re.search(r"(plot|figure|fig|visuali[sz]e|draw|chart|table|make_table|latex)", r):
        return "plot"
    if text and "tests/" not in r:   # content-based fallback for names like ppo.py / pqn.py / main.py
        if TRAIN_BODY.search(text) and MAIN_RE.search(text):
            return "train"
        if EVAL_BODY.search(text) and MAIN_RE.search(text):
            return "eval"
    return "other"


def value_variants(v: str) -> list[str]:
    s = v.strip().rstrip("%")
    out = {s}
    try:
        f = float(s)
    except ValueError:
        return [s]
    dec = len(s.split(".")[1]) if "." in s else 0
    if f > 1.0 and "." in s:          # 94.4 -> 0.944
        out.add(f"{f/100:.{dec+2}f}".rstrip("0").rstrip(".") if dec else f"{f/100:.2f}")
        out.add(f"{f/100:.{dec+2}f}")
    if f <= 1.0 and dec >= 2:         # 0.944 -> 94.4
        out.add(f"{f*100:.{max(dec-2,0)}f}")
    return [x for x in out if len(x.replace(".", "").lstrip("0")) >= 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--claims", default="")
    ap.add_argument("--paper-date", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--include-vendored", action="store_true", help="also apply integrity patterns to vendored third-party dirs")
    a = ap.parse_args()
    root = Path(a.repo).resolve()
    all_files = list(iter_files(root))
    vend = vendored_dirs(root)
    def is_vendored(p):
        rel = str(p.relative_to(root))
        return any(rel == v or rel.startswith(v + "/") for v in vend)
    files = all_files if a.include_vendored else [p for p in all_files if not is_vendored(p)]
    # tests/ of the authors' own code are fixtures, not experiments
    files = [p for p in files if not re.search(r"(^|/)tests?/", str(p.relative_to(root)))]
    rels = {p: str(p.relative_to(root)) for p in files}
    md = [f"# repo_scan: {root.name}", ""]
    if vend:
        md += [f"- vendored third-party dirs excluded from integrity checks ({len(vend)}): " + ", ".join(vend),
               "  - security scan still covers them; to check for silent modifications, diff each against its upstream release tag",
               ""]

    # 1 inventory
    ext = Counter(p.suffix.lower() for p in files)
    roles = defaultdict(list)
    role_of = {}
    for p in files:
        if p.suffix in CODE_EXT or p.suffix == ".ipynb":
            role_of[p] = role(rels[p], read_text(p))
            roles[role_of[p]].append(rels[p])
    result_files = [rels[p] for p in files if p.suffix.lower() in RES_EXT and (RES_DIR_HINT.search(rels[p]) or p.suffix in {".log", ".out", ".csv", ".tsv", ".jsonl"})
                    and not rels[p].lower().startswith(("readme", "license"))]
    cfgs = [rels[p] for p in files if p.suffix.lower() in CFG_EXT and not RES_DIR_HINT.search(rels[p])]
    readme = next((p for p in files if rels[p].lower() in ("readme.md", "readme.rst", "readme.txt", "readme")), None)
    rtext = read_text(readme) if readme else ""
    ck_note = " — mentions checkpoints/weights" if re.search(r"checkpoint|weights|huggingface\.co|drive\.google|download", rtext, re.I) else ""
    tbl_note = " — has a results table" if re.search(r"\|\s*[-:]{3,}", rtext) else ""
    md += ["## 1. Inventory", "",
           f"- files: {len(files)}; code: {sum(ext[e] for e in CODE_EXT)} ; notebooks: {ext['.ipynb']}; configs: {len(cfgs)}; result/log files: {len(result_files)}",
           f"- README: {'yes' if readme else 'NO'}{ck_note}{tbl_note}",
           f"- train entry points ({len(roles['train'])}): " + ", ".join(roles["train"][:12]),
           f"- eval entry points ({len(roles['eval'])}): " + ", ".join(roles["eval"][:12]),
           f"- plotting/table scripts ({len(roles['plot'])}): " + ", ".join(roles["plot"][:12]),
           f"- result/log files (first 20): " + ", ".join(result_files[:20]),
           f"- requirements/env: " + ", ".join(r for r in rels.values() if re.search(r"(requirements.*\.txt|environment\.ya?ml|pyproject\.toml|setup\.py|Dockerfile)$", r)),
           ""]
    if not roles["train"]:
        md.append("- ⚠ no training entry point recognised")
    if not roles["eval"]:
        md.append("- ⚠ no evaluation entry point recognised")

    # 2 red flags
    hits = defaultdict(list)
    texts = {}
    for p in files:
        if p.suffix not in CODE_EXT and p.suffix != ".ipynb" and p.suffix.lower() not in CFG_EXT:
            continue
        t = read_text(p)
        texts[p] = t
        r = role_of.get(p, "other")
        for name, (rx, scope, why) in PATTERNS.items():
            if scope == "train" and r != "train":
                continue
            if scope == "eval" and r != "eval":
                continue
            if name == "DUMMY_CODE" and p.suffix.lower() in CFG_EXT:
                continue
            for i, line in enumerate(t.splitlines(), 1):
                if rx.search(line) and not line.strip().startswith(("import ", "from ")):
                    hits[name].append(f"{rels[p]}:{i}: {line.strip()[:160]}")
        if p.suffix in (".py", ".ipynb"):
            lines = t.splitlines()
            for name, i in ast_leads(t, r == "eval" or bool(EVAL_BODY.search(t))):
                hits[name].append(f"{rels[p]}:{i}: {lines[i - 1].strip()[:160]}")
    md += ["## 2. Red-flag leads (regex — read each file before reporting)", ""]
    for name, (rx, scope, why) in PATTERNS.items():
        h = hits.get(name, [])
        md.append(f"### {name} ({len(h)}) — {why}")
        md += [f"- `{x}`" for x in h[:25]]
        if len(h) > 25:
            md.append(f"- … {len(h)-25} more")
        md.append("")

    for name, why in AST_WHY.items():
        h = hits.get(name, [])
        md.append(f"### {name} ({len(h)}) — {why}")
        md += [f"- `{x}`" for x in h[:25]] + ([f"- … {len(h)-25} more"] if len(h) > 25 else []) + [""]

    # 2b security
    sec = defaultdict(list)
    rels.update({p: str(p.relative_to(root)) for p in all_files})
    for p in all_files:
        rel = rels[p]
        if p.name in ("Dockerfile",) or p.name.startswith("Dockerfile") or p.suffix.lower() in (".md", ".rst"):
            continue  # docs and container recipes: install one-liners there are normal
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".pt", ".ckpt", ".safetensors", ".npy", ".h5", ".xlsx", ".pptx", ".zip"}:
            continue
        if p.name.endswith(".pth") and "site-packages" not in rel:
            sec["SEC_PTH_FILE"].append(f"{rel}: .pth file (auto-executed by Python if placed in site-packages)")
        t = texts.get(p) or read_text(p)
        if not t:
            continue
        for i, line in enumerate(t.splitlines(), 1):
            for name, rx in SECURITY.items():
                if rx.search(line):
                    sec[name].append(f"{rel}:{i}: {line.strip()[:160]}")
    md += ["## 2b. Security / supply-chain leads (read before opening the repo in any tool that executes code)", ""]
    if not sec:
        md.append("- none")
    for name, h in sec.items():
        md.append(f"### {name} ({len(h)})")
        md += [f"- `{x}`" for x in h[:15]]
        if len(h) > 15:
            md.append(f"- … {len(h)-15} more")
        md.append("")
    for k, v in sec.items():
        hits[k] = v

    # 3 claim tracing
    if a.claims:
        rows = list(csv.DictReader(open(a.claims, encoding="utf-8")))
        searchable = []
        for p in files:
            if p.suffix.lower() in {".npy", ".pkl", ".pt", ".ckpt", ".safetensors", ".h5", ".png", ".jpg", ".pdf"}:
                continue
            t = texts.get(p) or read_text(p)
            if t:
                kind = ("result" if rels[p] in result_files else
                        "readme" if p == readme else
                        "plot-code" if role_of.get(p) == "plot" else
                        "code" if p.suffix in CODE_EXT or p.suffix == ".ipynb" else "config/other")
                searchable.append((rels[p], kind, t))
        md += ["## 3. Claim tracing (value found where?)", "",
               "| claim | value | where found | verdict |", "|---|---|---|---|"]
        counts = Counter()
        for r in rows:
            if r.get("metric") == "delta" or not r.get("value"):
                continue
            vs = value_variants(r["value"])
            found = []
            for rel, kind, t in searchable:
                for v in vs:
                    if re.search(rf"(?<![\d.]){re.escape(v)}(?!\d)", t):
                        found.append((kind, rel))
                        break
            kinds = {k for k, _ in found}
            if "result" in kinds:
                verdict = "traced (result/log file)"
            elif "code" in kinds or "plot-code" in kinds:
                verdict = "⚠ literal in code only — check for hard-coded result"
                hits["HARDCODED_RESULT"].append(r["claim_id"])
            elif "readme" in kinds:
                verdict = "README only (no raw output)"
            else:
                verdict = "not traced"
            counts[verdict] += 1
            where = "; ".join(f"{k}:{rel}" for k, rel in found[:3]) or "—"
            md.append(f"| {r['claim_id']} | {r['value']} | {where} | {verdict} |")
        md += ["", "Summary: " + ", ".join(f"{k}: {v}" for k, v in counts.items()), ""]

    # 4 git timeline
    md += ["## 4. Git timeline", ""]
    if (root / ".git").exists() and shutil.which("git"):
        log = subprocess.run(["git", "-C", str(root), "-c", "core.fsmonitor=false", "log", "--date=short",
                              "--name-only", "--format=@@%h|%ad|%an|%s"], capture_output=True, text=True).stdout
        commits = []
        for block in log.split("@@")[1:]:
            head, *names = block.strip().splitlines()
            h, d, au, s = (head.split("|", 3) + ["", "", "", ""])[:4]
            commits.append((h, d, au, s, [n for n in names if n.strip()]))
        if commits:
            md.append(f"- commits: {len(commits)}; first {commits[-1][1]}; last {commits[0][1]}; authors: {', '.join(sorted({c[2] for c in commits})[:8])}")
            if len(commits) <= 3:
                md.append("- ⚠ ≤3 commits: code dumped at release time; history cannot show how results were produced")
            if a.paper_date:
                after = [c for c in commits if c[1] > a.paper_date]
                md.append(f"- commits after paper date {a.paper_date}: {len(after)}")
                for c in after[:15]:
                    touched_res = [n for n in c[4] if n in result_files]
                    flag = " ⚠ touches result files" if touched_res else ""
                    md.append(f"  - {c[1]} {c[0]} {c[3][:80]}{flag}")
            res_only = [c for c in commits if c[4] and all(n in result_files or n.lower().startswith("readme") for n in c[4])
                        and any(n in result_files for n in c[4])]
            if res_only:
                md.append(f"- commits that add/change only result files or README ({len(res_only)}):")
                md += [f"  - {c[1]} {c[0]} {c[3][:80]} ({len(c[4])} files)" for c in res_only[:10]]
        else:
            md.append("- git log empty (shallow clone?) — re-clone with `--filter=blob:none` for full history")
    else:
        md.append("- no .git directory (archive download) — timeline not assessable")

    md += ["", "## Lead counts", ""] + [f"- {k}: {len(v)}" for k, v in hits.items() if v]
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
