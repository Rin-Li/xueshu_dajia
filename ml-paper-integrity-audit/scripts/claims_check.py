#!/usr/bin/env python3
"""Deterministic checks on a claims table extracted from an ML paper.

Columns: claim_id,page,location,method,dataset,split,metric,value,unit,n_eval,runs,pm,setting,quote
Checks:
  G  granularity (GRIM for proportions): with n_eval items and k runs averaged, a percentage must equal
     100*j/(n*k) for some integer j, within the printed rounding.
  C  consistency: same (method, dataset, split, metric, setting) printed with different values.
  D  stated deltas: rows with metric=delta and setting 'delta:A-B' must match value(A)-value(B)
     (absolute or relative interpretation; both reported).
  P  ± patterns: pm == 0 with runs > 1, identical pm across many rows, pm printed without runs.
  S  impossible SD (assumes ± is a sample SD; an SEM or CI is even tighter): k values in [0,1] with a given
     mean have a largest possible SD; a non-negative metric needs SD <= mean*sqrt(k).
  M  GRIMMER for accuracy over k runs on the same n items: is there any set of k integer counts with this mean and SD?
  N  noise: a stated delta between two rows, tested with Welch's t (both have ± and runs) or, for two single-run
     accuracies on the same n items, the best case McNemar p over every possible pairing.
  Z  false precision: far more trailing zeros than chance, i.e. rounded values padded to look more precise.
Values may be written in scientific notation (9.390e-5); the printed decimals are kept.
Usage: claims_check.py claims.csv [--out claims_check.md]
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _dist import t_sf2  # noqa: E402

PROPORTION_METRICS = re.compile(r"acc|accuracy|success|solve|pass@1|exact|em\b|correct|win.?rate|hit|recall@|precision@|rate", re.I)

NONNEG_METRICS = re.compile(r"mse|mae|rmse|rms|error|loss|latency|time|hours|div|perplexity|ppl|fid|distortion|residual|wer|cer", re.I)


def decimals(s: str) -> int:
    """Printed decimal places of the value itself: '95.20%' -> 2, '9.390e-5' -> 8."""
    try:
        return max(0, -Decimal(str(s).strip().rstrip("%").replace(",", "")).as_tuple().exponent)
    except (InvalidOperation, TypeError):
        return 0


def mantissa(s: str) -> str:
    return re.split(r"[eE]", str(s).strip().rstrip("%"))[0]


def count_sets_exist(p: float, sd: float, n: int, k: int, hp: float, hs: float) -> bool:
    """Is there a set of k integers in [0, n] whose mean/n rounds to p and sample SD/n rounds to sd?
    Exact for k=2,3; for larger k only necessary conditions (parity and minimum sum of squares) are used."""
    e = 1e-9
    v_lo, v_hi = max(sd - hs, 0) * n, (sd + hs) * n
    for total in range(max(0, math.ceil((p - hp) * n * k - e)), min(n * k, math.floor((p + hp) * n * k + e)) + 1):
        lo, hi = (k - 1) * v_lo ** 2 + total * total / k, (k - 1) * v_hi ** 2 + total * total / k
        if k == 2:
            for q in {math.ceil(lo - e), math.floor(hi + e)} | set(range(math.ceil(lo - e), min(math.floor(hi + e), math.ceil(lo - e) + 200000) + 1)):
                d2 = 2 * q - total * total
                if lo - e <= q <= hi + e and d2 >= 0 and math.isqrt(d2) ** 2 == d2 and (total + math.isqrt(d2)) % 2 == 0 and total + math.isqrt(d2) <= 2 * n:
                    return True
            continue
        if k == 3:
            m, reach = total / 3, math.sqrt(max(hi - total * total / 3, 0)) + 1
            for x in range(max(0, math.floor(m - reach)), min(n, math.ceil(m + reach)) + 1):
                rest = total - x                       # y + z = rest, y^2 + z^2 in [lo-x^2, hi-x^2]
                a, b = 2 * (lo - x * x) - rest * rest, 2 * (hi - x * x) - rest * rest  # (y-z)^2 range
                if b < -e:
                    continue
                d = max(0, math.ceil(math.sqrt(max(a, 0)) - e))
                d += (d - rest) % 2
                if d * d <= b + e and rest - d >= 0 and rest + d <= 2 * n:
                    return True
            continue
        q, r = divmod(total, k)
        qmin = r * (q + 1) ** 2 + (k - r) * q * q
        c = math.ceil(max(lo, qmin) - e)
        c += (c - total) % 2
        if c <= hi + e:
            return True
    return False


def max_sd(p: float, k: int) -> float:
    """Largest sample SD of k values in [0,1] with mean p: as many ones as fit, one remainder, zeros elsewhere."""
    p = min(max(p, 0.0), 1.0)
    ones, rest = divmod(p * k, 1)
    return math.sqrt(max(ones + rest * rest - p * p * k, 0) / (k - 1))


def mcnemar_best_p(diff: float, n: int) -> float:
    """Smallest exact two-sided McNemar p over all pairings: every discordant item favours the same method."""
    b = round(abs(diff) * n)
    return min(1.0, 2.0 * 0.5 ** b) if b else 1.0


def fnum(s: str):
    try:
        return float(str(s).strip().rstrip("%").replace(",", ""))
    except ValueError:
        return None


def grim_ok(pct: float, n: int, k: int, dec: int) -> tuple[bool, float]:
    """Is there an integer j with round(100*j/(n*k), dec) == pct ?  Returns (ok, nearest achievable)."""
    denom = n * k
    half = 0.5 * 10 ** (-dec) + 1e-9
    j0 = pct * denom / 100.0
    best = None
    for j in (math.floor(j0) - 1, math.floor(j0), math.ceil(j0), math.ceil(j0) + 1):
        if 0 <= j <= denom:
            v = 100.0 * j / denom
            if best is None or abs(v - pct) < abs(best - pct):
                best = v
            if abs(v - pct) <= half:
                return True, v
    return False, best if best is not None else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("claims")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.claims, encoding="utf-8")))
    by_id = {r["claim_id"]: r for r in rows}
    out = [f"# claims_check: {a.claims}", "", f"- rows: {len(rows)}"]
    findings = []

    # G — granularity
    g_tested = 0
    for r in rows:
        v, n = fnum(r.get("value", "")), fnum(r.get("n_eval", ""))
        if v is None or not n or r.get("metric", "") == "delta":
            continue
        is_pct = r.get("unit", "").strip() == "%" or str(r.get("value", "")).strip().endswith("%")
        if not is_pct and v <= 1.0 and PROPORTION_METRICS.search(r.get("metric", "")):
            v, is_pct = v * 100, True
        if not is_pct or not PROPORTION_METRICS.search(r.get("metric", "") or "acc"):
            continue
        k = int(fnum(r.get("runs", "")) or 1)
        dec = decimals(r["value"]) if str(r["value"]).strip().endswith("%") or r.get("unit") == "%" else max(decimals(r["value"]) - 2, 0)
        g_tested += 1
        ok, near = grim_ok(v, int(n), k, dec)
        if not ok:
            findings.append(("G", "high" if k == 1 else "medium", r["claim_id"],
                             f"{r['value']}{'' if str(r['value']).endswith('%') else ' ' + r.get('unit','')} with n_eval={int(n)}, runs={k} is not achievable "
                             f"(nearest {near:.{dec+2}f}%). If runs>1 were averaged over different n, re-check.",
                             r.get("quote", "")[:160]))
    out.append(f"- granularity-tested rows: {g_tested}")

    # C — consistency
    groups = defaultdict(list)
    for r in rows:
        if r.get("metric") == "delta":
            continue
        key = tuple((r.get(c) or "").strip().lower() for c in ("method", "dataset", "split", "metric", "setting"))
        if fnum(r.get("value", "")) is not None:
            groups[key].append(r)
    for key, rs in groups.items():
        vals = {fnum(r["value"]) for r in rs}
        if len(vals) > 1:
            spread = max(vals) - min(vals)
            decs = {decimals(r["value"]) for r in rs}
            # same printed precision -> must be identical; mixed precision -> allow rounding of the coarser one
            tol = 0.0 if len(decs) == 1 else 0.5 * 10 ** -min(decs)
            if spread > tol + 1e-9:
                findings.append(("C", "medium", ",".join(r["claim_id"] for r in rs),
                                 f"same result printed as {sorted(vals)} at " + "; ".join(f"{r['claim_id']}@p{r.get('page','?')} {r.get('location','')}" for r in rs),
                                 " | ".join(key)))

    # D — deltas
    for r in rows:
        if r.get("metric") != "delta":
            continue
        m = re.match(r"delta:\s*(\S+)\s*-\s*(\S+)", r.get("setting", ""))
        v = fnum(r.get("value", ""))
        if not m or v is None or m.group(1) not in by_id or m.group(2) not in by_id:
            continue
        x, y = fnum(by_id[m.group(1)]["value"]), fnum(by_id[m.group(2)]["value"])
        if x is None or y is None:
            continue
        absd = x - y
        reld = (x - y) / y * 100 if y else float("nan")
        tol = 10 ** -decimals(r["value"]) + 1e-9
        if abs(abs(absd) - abs(v)) > tol and abs(abs(reld) - abs(v)) > tol:
            findings.append(("D", "medium", r["claim_id"], f"stated delta {r['value']} but {x}-{y} = {absd:.3g} (abs) / {reld:.3g}% (rel)", r.get("quote", "")[:160]))
        elif abs(abs(absd) - abs(v)) <= tol and abs(abs(reld) - abs(v)) > tol and "%" in r.get("quote", ""):
            findings.append(("D", "low", r["claim_id"], f"'{r['value']}%' is a percentage-point difference ({x}-{y}); wording may read as relative", r.get("quote", "")[:160]))

    # P — ± patterns
    pm_counts = defaultdict(list)
    grouped = defaultdict(list)  # one line per table, not one per cell
    for r in rows:
        pm, k = fnum(r.get("pm", "")), fnum(r.get("runs", ""))
        if pm is None:
            continue
        pm_counts[r["pm"].strip()].append(r["claim_id"])
        if pm == 0 and (k or 0) > 1:
            grouped[("medium", r.get("location") or "?", f"± 0 with runs={int(k)} (fine only if the quantity is deterministic)")].append(r["claim_id"])
        if not k:
            grouped[("low", r.get("location") or "?", "± printed but number of runs/seeds not stated")].append(r["claim_id"])
    for (sev, loc, msg), ids in grouped.items():
        findings.append(("P", sev, ",".join(ids[:6]) + (f" … ({len(ids)})" if len(ids) > 6 else ""), f"{loc}: {msg}", ""))
    for pm, ids in pm_counts.items():
        if len(ids) >= 5 and len(ids) >= 0.5 * sum(len(v) for v in pm_counts.values()) and fnum(pm) != 0:
            findings.append(("P", "low", ",".join(ids[:8]), f"identical ± {pm} on {len(ids)} rows", ""))

    def is_prop(r):
        return bool(PROPORTION_METRICS.search(r.get("metric", "")))

    def scale(r):  # divisor that maps the printed value to a proportion
        return 100.0 if r.get("unit", "").strip() == "%" or str(r["value"]).strip().endswith("%") else 1.0

    # S / M — SDs that cannot exist
    m_tested = 0
    for r in rows:
        v, sd, k, n = fnum(r.get("value", "")), fnum(r.get("pm", "")), fnum(r.get("runs", "")), fnum(r.get("n_eval", ""))
        if None in (v, sd, k) or k < 2 or r.get("metric") == "delta":
            continue
        k = int(k)
        hv, hs = 0.5 * 10.0 ** -decimals(r["value"]), 0.5 * 10.0 ** -decimals(r["pm"])
        if is_prop(r) and 0 <= v / scale(r) <= 1:
            sc = scale(r)
            p, q, dp = v / sc, sd / sc, hv / sc
            if q - hs / sc > max(max_sd(p + dp * i / 10, k) for i in range(-10, 11)) + 1e-9:
                findings.append(("S", "high", r["claim_id"], f"SD {r['pm']} is larger than any {k} values in [0,1] with mean {r['value']} allow", r.get("quote", "")[:160]))
            elif n and n * k <= 2_000_000:
                m_tested += 1
                f = math.sqrt(k / (k - 1))  # np.std default (ddof=0) is common in ML code, so accept both definitions
                if not count_sets_exist(p, q, int(n), k, dp, hs / sc) and not count_sets_exist(p, q * f, int(n), k, dp, hs / sc * f):
                    findings.append(("M", "medium", r["claim_id"], f"no {k} integer counts out of {int(n)} give {r['value']} ± {r['pm']} under either SD definition (ddof 0 or 1). Check: SEM/CI, different n per run, metric not a plain proportion",
                                     r.get("quote", "")[:160]))
        elif v > 0 and NONNEG_METRICS.search(r.get("metric", "")) and sd - hs > (v + hv) * math.sqrt(k) + 1e-12:
            findings.append(("S", "medium", r["claim_id"], f"SD/mean = {sd / v:.2f} > sqrt({k}): impossible for {k} non-negative values, so ± is not over the stated {k} runs", r.get("quote", "")[:160]))
    out.append(f"- GRIMMER-tested rows: {m_tested}")

    # N — is a stated difference larger than noise?
    for r in rows:
        m = re.match(r"delta:\s*(\S+)\s*-\s*(\S+)", r.get("setting", "") or "")
        if r.get("metric") != "delta" or not m or m.group(1) not in by_id or m.group(2) not in by_id:
            continue
        A, B = by_id[m.group(1)], by_id[m.group(2)]
        x, y, sa, sb = fnum(A["value"]), fnum(B["value"]), fnum(A.get("pm", "")), fnum(B.get("pm", ""))
        ka, kb, na, nb = (fnum(R.get(c, "")) for R, c in ((A, "runs"), (B, "runs"), (A, "n_eval"), (B, "n_eval")))
        if None in (x, y):
            continue
        if None not in (sa, sb, ka, kb) and min(ka, kb) >= 2 and sa + sb > 0:
            va, vb = sa * sa / ka, sb * sb / kb
            t, df = abs(x - y) / math.sqrt(va + vb), (va + vb) ** 2 / (va * va / (ka - 1) + vb * vb / (kb - 1))
            p = t_sf2(t, df)
            if p > 0.05:
                findings.append(("N", "low", r["claim_id"], f"{A['value']}±{sa:g} vs {B['value']}±{sb:g} (runs {int(ka)}/{int(kb)}): Welch p={p:.2g}, unpaired; a paired test on shared seeds could differ",
                                 r.get("quote", "")[:160]))
        elif na and na == nb and (ka or 1) == 1 and (kb or 1) == 1 and is_prop(A) and is_prop(B):
            p = mcnemar_best_p(x / scale(A) - y / scale(B), int(na))
            if p > 0.05:
                findings.append(("N", "medium", r["claim_id"], f"{A['value']} vs {B['value']} on n={int(na)}: best-case McNemar p={p:.2g}, so not significant under any pairing", r.get("quote", "")[:160]))

    # Z — padded zeros, per table/location. Only cells with >= 3 significant digits.
    by_loc = defaultdict(list)
    for r in rows:
        for c in ("value", "pm"):
            mt = mantissa(r.get(c, "") or "")
            if "." in mt and len(mt.replace(".", "").replace("-", "").lstrip("0")) >= 3:
                by_loc[(r.get("location") or "?").strip()].append((r["claim_id"], mt))
    for loc, cells in by_loc.items():
        n, z = len(cells), sum(mt.endswith("0") for _, mt in cells)
        tail = sum(math.comb(n, i) * 0.1 ** i * 0.9 ** (n - i) for i in range(z, n + 1))
        if n >= 8 and z / n >= 0.3 and tail < 1e-3:
            findings.append(("Z", "low", ",".join(list(dict.fromkeys(i for i, mt in cells if mt.endswith("0")))[:6]) + " …",
                             f"{loc}: {z}/{n} cells end in 0 (10% expected, p={tail:.1g}); values were probably rounded and then padded, so real precision is lower than printed", ""))
    no_runs = sum(1 for r in rows if r.get("metric") != "delta" and not r.get("runs") and not r.get("pm"))
    out.append(f"- rows with neither runs nor ± (point scores): {no_runs}")

    out += ["", "| check | severity | claim(s) | finding | context |", "|---|---|---|---|---|"]
    order = {"high": 0, "medium": 1, "low": 2}
    for f in sorted(findings, key=lambda f: order[f[1]]):
        out.append("| " + " | ".join(str(x).replace("|", "/").replace("\n", " ") for x in f) + " |")
    if not findings:
        out.append("| — | — | — | no deterministic inconsistency found | |")
    md = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
