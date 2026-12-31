#!/usr/bin/env python3
"""Compare the baseline numbers a paper prints with the numbers in the baselines' own papers.

paper.csv      method,dataset,metric,value[,ours][,location]      ours=1 marks the proposed method's rows
published.csv  method,dataset,metric,value[,source]               copied from the original publications
Percent and fraction scales are aligned automatically. Direction: higher is better unless the metric name looks like an
error (mse, loss, fid, ...); override with --lower "metricA,metricB".

Reports per method: same / lower / higher, a sign test on the direction of the changes, changes that turn a loss or tie of
the proposed method into a win, and edits by one round step (0.1, 1, 10) or by one digit.
Differences are leads: a re-run, another split or another backbone explains them if the paper says so. What matters is
undisclosed changes that all point the same way.
Usage: baseline_check.py paper.csv published.csv [--lower fid,loss] [--out baseline_check.md]
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

LOWER = re.compile(r"mse|mae|rmse|error|loss|fid|latency|perplexity|ppl|wer|cer|lpips|distortion", re.I)
key = lambda r: tuple(re.sub(r"[^0-9a-z]+", "", (r.get(c) or "").lower()) for c in ("method", "dataset", "metric"))  # noqa: E731
num = lambda s: float(str(s).strip().rstrip("%").replace(",", ""))  # noqa: E731


def dec(s: str) -> int:
    s = str(s).strip().rstrip("%")
    return len(s.split(".")[1]) if "." in s else 0


def align(p: str, q: str):
    """Both values on the paper's scale, with the coarser printed precision: (paper, published, decimals)."""
    a, b, da, db = num(p), num(q), dec(p), dec(q)
    if b and a and 60 < abs(b / a) < 170 and abs(a) <= 1 < abs(b):
        b, db = b / 100, db + 2
    elif b and a and 60 < abs(a / b) < 170 and abs(b) <= 1 < abs(a):
        b, db = b * 100, max(db - 2, 0)
    return a, b, min(da, db)


def pattern(a: float, b: float, d: int) -> str:
    diff = abs(a - b)
    for step in (0.1, 1.0, 10.0):
        if step >= 10 ** -d * 5 and abs(diff - step) < 0.5 * 10 ** -(d + 2):
            return f"differs by exactly {step:g}"
    x, y = f"{abs(a):.{d}f}", f"{abs(b):.{d}f}"
    if len(x) == len(y) and len(x.replace(".", "")) >= 3:
        if sum(i != j for i, j in zip(x, y)) == 1:
            return "one digit differs"
        if sorted(x) == sorted(y):
            return "digits transposed"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paper")
    ap.add_argument("published")
    ap.add_argument("--lower", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    with open(a.paper, encoding="utf-8", newline="") as f:
        paper = [r for r in csv.DictReader(f) if (r.get("value") or "").strip()]
    with open(a.published, encoding="utf-8", newline="") as f:
        pub = {key(r): r for r in csv.DictReader(f) if (r.get("value") or "").strip()}
    lower = {re.sub(r"[^0-9a-z]+", "", m.lower()) for m in a.lower.split(",") if m}
    ours = {key(r)[1:]: r for r in paper if (r.get("ours") or "").strip() in ("1", "true", "yes")}
    stat, rows, missing = defaultdict(lambda: [0, 0, 0, 0]), [], 0
    for r in paper:
        k = key(r)
        if (r.get("ours") or "").strip() in ("1", "true", "yes"):
            continue
        if k not in pub:
            missing += 1
            continue
        x, y, d = align(r["value"], pub[k]["value"])
        s = stat[r["method"]]
        if abs(x - y) <= 0.5 * 10 ** -d + 1e-9:
            s[0] += 1
            continue
        low = k[2] in lower or bool(LOWER.search(r["metric"]))
        worse = (x > y) if low else (x < y)
        s[1 if worse else 2] += 1
        flip = ""
        o = ours.get(k[1:])
        if o:
            v = num(o["value"])
            beats = lambda t: v < t if low else v > t  # noqa: E731
            if beats(x) and not beats(y):
                flip, s[3] = "loss/tie → win", s[3] + 1
            elif beats(y) and not beats(x):
                flip = "win → loss/tie"
        rows.append((not flip.startswith("loss"), not worse, r["method"], r["dataset"], r["metric"], r["value"], pub[k]["value"],
                     "worse" if worse else "better", flip, pattern(x, y, d), pub[k].get("source") or ""))
    w, b = sum(s[1] for s in stat.values()), sum(s[2] for s in stat.values())
    n = w + b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, b) + 1)) / 2 ** n) if n else 1.0
    md = ["# baseline_check", "", f"- compared {sum(sum(s[:3]) for s in stat.values())} cells; not in published.csv: {missing}",
          f"- changed cells: {n} ({w} make the baseline worse, {b} better); sign test p = {p:.2g} (cells of one table are correlated, so read it as descriptive)",
          f"- comparisons flipped to a win for the proposed method: {sum(s[3] for s in stat.values())}", "",
          "| baseline | same | worse than published | better | flips to our win |", "|---|---|---|---|---|"]
    md += [f"| {m} | {s[0]} | {s[1]} | {s[2]} | {s[3]} |" for m, s in stat.items()]
    if rows:
        md += ["", "| baseline | dataset | metric | paper prints | published | baseline is | effect | pattern | source |", "|---|---|---|---|---|---|---|---|---|"]
        md += ["| " + " | ".join(str(c).replace("|", "/") for c in r[2:]) + " |" for r in sorted(rows, key=lambda r: r[:2])]
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
