#!/usr/bin/env python3
"""Recompute statements that relate several printed numbers. One CSV row per statement.

Columns: check_id,location,kind,params,reported,quote      params = 'key=value;key=value', lists use '|'
kind      params                                          reported (keep the printed decimals)
pvalue    stat=t|F|chi2|z|r;val=;df=[;df2=][;tails=1]     p, e.g. 0.03 or <0.05
corr      r=;n=                                           p or empty; always prints p and the 95% CI
mcnemar   b=;c=                                           p or empty (exact two-sided)
welch     m1=;s1=;n1=;m2=;s2=;n2=                         p or empty
mean      values=a|b|c[;weights=...]                      the printed average
best      values=a|b|c;pick=<1-based index>;dir=max|min   -     is the bolded cell really the best?
ratio     a=;b=                                           stated a/b ("2.3x")
change    a=;b=                                           stated relative change a vs b in % ; pp=1 for points
subset    m=;s=;n=;ms=;ss=;ns=                            -     can the ns runs be a subset of the n runs?
constant  num=a|b|c;den=x|y|z[;tol=0.05]                  -     num/den should be one shared constant
flops     params=;tokens=[;passes=3];gpus=;hours=;peak=   -     implied utilisation; peak in FLOP/s per device
tparams   layers=;d=[;ffn=4][;vocab=][;tied=1]            stated parameter count (dense Transformer)

flops uses 2*params*tokens per forward pass; passes=3 is forward+backward, passes=1 is inference. Dense models only.
Take peak FLOP/s for the stated precision from the vendor data sheet, never from memory.
Usage: formula_check.py checks.csv [--out formula_check.md]
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _dist import chi2_sf, f_sf, norm_sf2, r_sf2, t_sf2  # noqa: E402


def half(s: str) -> float:
    """Half a unit in the last printed place."""
    try:
        return 0.5 * 10.0 ** Decimal(s.strip().rstrip("%x")).as_tuple().exponent
    except InvalidOperation:
        return 0.0


def num(s: str) -> float:
    return float(s.strip().rstrip("%x").replace(",", ""))


def around(s: str):
    v, h = num(s), half(s)
    return v - h, v, v + h


def compare_p(p_lo: float, p_hi: float, reported: str):
    """(ok, decision_flip). p range comes from the rounding of the test statistic."""
    m = re.match(r"\s*([<>=≤]?)\s*([\d.eE-]+)", reported)
    if not m:
        return None, False
    op, txt = m.group(1), m.group(2)
    v, h = float(txt), half(txt)
    if op in ("<", "≤"):
        return p_lo < v + 1e-12, v <= 0.05 and p_lo > 0.05
    if op == ">":
        return p_hi > v - 1e-12, v >= 0.05 and p_hi < 0.05
    return p_lo <= v + h + 1e-12 and p_hi >= v - h - 1e-12, (v <= 0.05 and p_lo > 0.05) or (v > 0.05 and p_hi < 0.05)


def p_result(ps, reported):
    lo, hi = min(ps), max(ps)
    text = f"p = {lo:.3g}" if hi - lo < 1e-3 * max(hi, 1e-12) else f"p in [{lo:.3g}, {hi:.3g}]"
    ok, flip = compare_p(lo, hi, reported) if reported.strip() else (None, False)
    if ok is False:
        text += f"; reported {reported}" + (" — significance at 0.05 flips" if flip else "")
    return ok, "high" if flip else "medium", text


def check(kind: str, q: dict, rep: str):
    """Returns (ok True/False/None, severity, message). None = information only."""
    g = lambda k, d=None: float(q[k].replace(",", "")) if k in q else d  # noqa: E731
    lst = lambda k: [x.strip() for x in q[k].split("|")]  # noqa: E731
    if kind == "pvalue":
        st, df, ps = q["stat"].lower(), g("df"), []
        for v in around(q["val"]):
            v = abs(v) if st in ("t", "z", "r") else max(v, 0)
            p = {"t": lambda: t_sf2(v, df), "z": lambda: norm_sf2(v), "r": lambda: r_sf2(v, df),
                 "f": lambda: f_sf(v, df, g("df2")), "chi2": lambda: chi2_sf(v, df)}[st]()
            ps.append(p / 2 if q.get("tails") == "1" else p)
        return p_result(ps, rep)
    if kind == "corr":
        n, (a, r, b) = g("n"), around(q["r"])
        if n < 4 or abs(r) >= 1:
            return None, "low", "needs n >= 4 and |r| < 1"
        z, w = math.atanh(r), 1.959964 / math.sqrt(n - 3)
        ok, sev, t = p_result([r_sf2(max(min(x, 0.999999), -0.999999), n - 2) for x in (a, r, b)], rep)
        return ok, sev, f"r={r:g}, n={n:g}: {t}; 95% CI [{math.tanh(z - w):.2f}, {math.tanh(z + w):.2f}]"
    if kind == "mcnemar":
        b, c = int(g("b")), int(g("c"))
        n, k = b + c, min(b, c)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
        return p_result([p], rep)
    if kind == "welch":
        va, vb = g("s1") ** 2 / g("n1"), g("s2") ** 2 / g("n2")
        t = abs(g("m1") - g("m2")) / math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (g("n1") - 1) + vb ** 2 / (g("n2") - 1))
        ok, sev, s = p_result([t_sf2(t, df)], rep)
        return ok, sev, f"t={t:.2f}, df={df:.1f}, {s} (unpaired)"
    if kind == "mean":
        v = lst("values")
        w = [num(x) for x in lst("weights")] if "weights" in q else [1.0] * len(v)
        if len(w) != len(v):
            raise ValueError("values and weights differ in length")
        mu = sum(num(x) * y for x, y in zip(v, w)) / sum(w)
        slack = sum(half(x) * y for x, y in zip(v, w)) / sum(w)
        return abs(mu - num(rep)) <= slack + half(rep) + 1e-12, "medium", f"recomputed {mu:.6g} (cell rounding ±{slack:.2g}), printed {rep}"
    if kind == "best":
        v = [num(x) for x in lst("values")]
        top, pick = (max if q.get("dir", "max") == "max" else min)(v), v[int(g("pick")) - 1]
        ties = v.count(top)
        if pick != top:
            return False, "medium", f"marked cell {pick:g} is not the best; best is {top:g} (#{v.index(top) + 1})"
        return (None, "low", f"{ties} cells tie at {top:g}; are all of them marked?") if ties > 1 else (True, "low", f"best = {top:g}")
    if kind in ("ratio", "change"):
        (al, a, ah), (bl, b, bh) = around(q["a"]), around(q["b"])
        if bl <= 0 <= bh:
            return None, "low", "denominator may be zero"
        if kind == "ratio":
            f = lambda x, y: x / y  # noqa: E731
        elif q.get("pp") == "1":
            f = lambda x, y: x - y  # noqa: E731
        else:
            f = lambda x, y: (x - y) / y * 100  # noqa: E731
        c = [f(x, y) for x in (al, ah) for y in (bl, bh)]
        v, h = num(rep), half(rep)
        return min(c) - h - 1e-9 <= v <= max(c) + h + 1e-9, "medium", f"recomputed {f(a, b):.4g} (range {min(c):.4g} to {max(c):.4g}), stated {rep}"
    if kind == "subset":
        n, k = int(g("n")), int(g("ns"))
        r = n - k
        if not (k >= 2 and r >= 1):
            raise ValueError("need 2 <= ns < n")
        best = -math.inf  # largest variance left for the other runs, over all rounding corners
        for m in around(q["m"]):
            for ms in around(q["ms"]):
                mr = (n * m - k * ms) / r
                best = max(best, (n - 1) * around(q["s"])[2] ** 2 - (k - 1) * max(around(q["ss"])[0], 0) ** 2 - k * (ms - m) ** 2 - r * (mr - m) ** 2)
        mr = (n * g("m") - k * g("ms")) / r
        if best < 0:
            return False, "medium", f"the {k} runs cannot be a subset of the {n} runs (left-over sum of squares {best:.3g} < 0)"
        if r == 1 and best > 0:
            return True, "low", f"possible; the remaining run would be {mr:.4g}"
        return True, "low", f"possible; the other {r} runs would average {mr:.4g}" + (" (negative: check whether the metric allows it)" if mr < 0 else "")
    if kind == "constant":
        c = [num(a) / num(b) for a, b in zip(lst("num"), lst("den"))]
        spread = max(c) / min(c) - 1
        return spread <= g("tol", 0.05), "low", f"implied constants {', '.join(f'{x:.4g}' for x in c)} (spread {spread:.0%}); a mean of per-item ratios also causes this"
    if kind == "flops":
        need = 2 * g("params") * g("tokens") * g("passes", 3)
        have = g("gpus") * g("hours") * 3600 * g("peak")
        u = need / have
        return u <= 1, "high", f"needs {need:.3g} FLOP, hardware peak gives {have:.3g}: utilisation {u:.1%}" + (" — impossible as stated" if u > 1 else " — very high, check" if u > 0.6 else "")
    if kind == "tparams":
        L, d = g("layers"), g("d")
        n = L * d * d * (4 + 2 * g("ffn", 4)) + g("vocab", 0) * d * (1 if q.get("tied", "1") == "1" else 2)
        r = num(rep) / n
        return 0.75 <= r <= 1.33, "medium", f"about {n:.4g} parameters expected (full-width K/V, ungated FFN), stated {rep} ({r:.2f}x)"
    raise ValueError(f"unknown kind '{kind}'")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checks")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = []
    with open(a.checks, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                q = dict(x.split("=", 1) for x in r["params"].split(";") if x.strip())
                q = {k.strip(): v.strip() for k, v in q.items()}
                ok, sev, msg = check(r["kind"].strip(), q, r.get("reported") or "")
                status = "FAIL" if ok is False else "pass" if ok else "info"
            except (KeyError, ValueError, ZeroDivisionError, IndexError, OverflowError) as e:
                status, sev, msg = "input error", "", f"{type(e).__name__}: {e}"
            res.append((status, sev if status == "FAIL" else "", r.get("check_id", ""), r.get("location", ""), r.get("kind", ""), msg, (r.get("quote") or "")[:160]))
    order = {"FAIL": 0, "input error": 1, "info": 2, "pass": 3}
    res.sort(key=lambda x: (order[x[0]], {"high": 0, "medium": 1}.get(x[1], 2)))
    count = {k: sum(x[0] == k for x in res) for k in order}
    lines = [f"# formula_check: {a.checks}", "", "- " + "，".join(f"{k} {v}" for k, v in count.items()), "",
             "| result | severity | ID | location | check | recomputed | quote |", "|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(c).replace("|", "/").replace("\n", " ") for c in x) + " |" for x in res]
    md = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    print(md)
    return 2 if count["input error"] else 0


if __name__ == "__main__":
    sys.exit(main())
