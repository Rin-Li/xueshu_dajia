#!/usr/bin/env python3
"""Deterministic checks on a claims table extracted from an ML paper.

Columns: claim_id,page,location,method,dataset,split,metric,value,unit,n_eval,runs,pm,setting,quote
Checks:
  G  granularity (GRIM for proportions): with n_eval items and k runs averaged, a percentage must equal
     100*j/(n*k) for some integer j, within the printed rounding. Only for metrics that score each item 0 or 1;
     rates with another denominator (WER, FPR, balanced or macro accuracy, ...) are left out.
  C  consistency: same (method, dataset, split, metric, setting) printed with different values (94.4% = 0.944).
  D  stated deltas: rows with metric=delta and setting 'delta:A-B' (A = the result the sentence puts first) must match
     A-B, 100*(A-B), the relative change vs B, or A/B when the unit is x. Also checks the direction of the wording.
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
# proportions whose denominator is not the number of evaluated items, so neither GRIM nor McNemar applies
OTHER_DENOMINATOR = re.compile(r"balanced|macro|weighted|per.?class|class.?(avg|average|mean|wise)|mean.?class|word.?err|char\w*.?err|\b[wc]er\b|token|"
                               r"false.?(pos|neg|alarm|acc|rej)|true.?(pos|neg)|\b[ft][pn]r\b|\beer\b|precision|normali[sz]ed|soft|partial|"
                               r"(learning|frame|bit|sampl\w*|compress\w*|refresh|hallucination|acceptance|mask\w*|dropout|keep).?rate", re.I)

NONNEG_METRICS = re.compile(r"mse|mae|rmse|rms|error|loss|latency|time|hours|div|perplexity|ppl|fid|distortion|residual|wer|cer", re.I)


def clean(s) -> str:
    """The bare number: '+95.20%' -> '95.20', '2.3×' -> '2.3', '≈1,000' -> '1000'."""
    return str(s).strip().strip("~≈<>≤≥+ ").rstrip("%x×X ").replace(",", "").replace("−", "-")


def decimals(s: str) -> int:
    """Printed decimal places of the value itself: '95.20%' -> 2, '9.390e-5' -> 8."""
    try:
        return max(0, -Decimal(clean(s)).as_tuple().exponent)
    except (InvalidOperation, TypeError):
        return 0


def mantissa(s: str) -> str:
    return re.split(r"[eE]", clean(s))[0]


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
        return float(clean(s))
    except ValueError:
        return None


def is_percent(r) -> bool:
    return (r.get("unit") or "").strip() == "%" or str(r.get("value") or "").strip().endswith("%")


def as_pct(r):
    """(value, half a printed unit) in percent for a percentage or a fraction in [0, 1]; None for anything else."""
    v, h = fnum(r.get("value")), 0.5 * 10.0 ** -decimals(r.get("value"))
    if v is None:
        return None
    if is_percent(r):
        return v, h
    return (v * 100, h * 100) if 0 <= v <= 1 and PROPORTION_METRICS.search(r.get("metric") or "") else None


def per_item(r) -> bool:
    """Is this metric a count of correct items divided by n_eval?"""
    m = r.get("metric") or ""
    return bool(PROPORTION_METRICS.search(m)) and not OTHER_DENOMINATOR.search(m)


UP = re.compile(r"\b(higher|increas\w*|rais(e[sd]?|ing)|exceed\w*)\b", re.I)
DOWN = re.compile(r"\b(lower\w*|reduc\w*|decreas\w*|drop\w*|declin\w*|fewer)\b", re.I)
BETTER = re.compile(r"\b(improv\w*|outperform\w*|better|surpass\w*|beats?|superior|boost\w*|gains?)\b", re.I)


def check_delta(r, A, B):
    """[(severity, message)] for a stated difference between two claims. Ranges come from the printed rounding."""
    v, x, y = fnum(r.get("value")), fnum(A.get("value")), fnum(B.get("value"))
    if None in (v, x, y):
        return []
    hx, hy, unit = 0.5 * 10.0 ** -decimals(A["value"]), 0.5 * 10.0 ** -decimals(B["value"]), (r.get("unit") or "").strip().lower()
    times = unit in ("x", "×", "times", "fold") or str(r["value"]).strip()[-1:] in "x×X"
    pa, pb, q = as_pct(A), as_pct(B), r.get("quote") or ""
    if pa and pb and is_percent(A) != is_percent(B):      # 94.4% next to 0.901
        (x, hx), (y, hy) = pa, pb
    forms = {"A-B": (lambda a, b: a - b, x, hx, y, hy)}
    if pa and pb and not is_percent(A) and not is_percent(B):
        forms["points"] = (lambda a, b: a - b, *pa, *pb)
    if (y - hy) * (y + hy) > 0:
        forms["relative to B"] = (lambda a, b: (a - b) / b * 100, x, hx, y, hy)
    if (x - hx) * (x + hx) > 0:
        forms["relative to A"] = (lambda a, b: (a - b) / a * 100, x, hx, y, hy)
    if times and (y - hy) * (y + hy) > 0 and (x - hx) * (x + hx) > 0:
        forms = {"A/B": (lambda a, b: a / b, x, hx, y, hy), "B/A": (lambda a, b: b / a, x, hx, y, hy)}
    tol, fits, shown = 10.0 ** -decimals(r["value"]) + 1e-9, [], []      # a full unit, so truncation also passes
    for name, (f, a, ha, b, hb) in forms.items():
        c = [abs(f(s, t)) for s in (a - ha, a + ha) for t in (b - hb, b + hb)]
        lo = 0.0 if abs(a - b) <= ha + hb and not times else min(c)
        shown.append(f"{name} = {f(a, b):.4g}{'%' if name.startswith('relative') or name == 'points' else ''}")
        if lo - tol <= abs(v) <= max(c) + tol:
            fits.append(name)
    out = []
    if not fits:
        out.append(("medium", f"stated {r['value']}{unit} but {A['value']} vs {B['value']} gives " + ", ".join(shown)))
    elif fits == ["relative to A"]:
        out.append(("low", f"stated {r['value']}{unit} only fits with {A['value']} as the base; relative to {B['value']} it is {(x - y) / y * 100:.4g}%"))
    elif "A-B" in fits + ["A-B" if f == "points" else "" for f in fits] and not any(f.startswith("rel") for f in fits) and "%" in q and not re.search(r"point|\bpp\b|p\.p", q, re.I):
        out.append(("low", f"'{r['value']}%' is a percentage-point difference ({A['value']} vs {B['value']}); the wording may read as relative"))
    better = -1 if NONNEG_METRICS.search(A.get("metric") or "") else 1
    says = {s for s, rx in ((1, UP), (-1, DOWN), (better, BETTER)) if rx.search(q)}   # mixed wording is left alone
    if len(says) == 1 and abs(x - y) > hx + hy and (x > y) != (says == {1}):
        out.append(("medium", f"the wording says {A.get('claim_id')} is {'higher' if says == {1} else 'lower'} than {B.get('claim_id')}, but {A['value']} vs {B['value']} shows the opposite (or the two ids are swapped)"))
    return out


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
    with open(a.claims, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {r["claim_id"]: r for r in rows}
    out = [f"# claims_check: {a.claims}", "", f"- rows: {len(rows)}"]
    if len(by_id) < len(rows):
        out.append(f"- ⚠ {len(rows) - len(by_id)} rows repeat a claim_id; deltas use the last one, so give every row its own id")
    findings = []

    # G — granularity
    g_tested = g_blind = 0
    for r in rows:
        v, n = as_pct(r), fnum(r.get("n_eval", ""))
        if v is None or not n or r.get("metric", "") == "delta" or not per_item(r):
            continue
        stated = fnum(r.get("runs", ""))
        k, dec = int(stated or 1), round(-math.log10(2 * v[1]))
        if 100 / (n * k) <= 10.0 ** -dec:     # every printed value is achievable: the test cannot fail
            g_blind += 1
            continue
        g_tested += 1
        ok, near = grim_ok(v[0], int(n), k, dec)
        if not ok:
            fits = next((j for j in range(2, 11) if grim_ok(v[0], int(n), j, dec)[0]), None) if not stated else None
            note = (f" The number of runs is not stated: it would fit as the mean of {fits} runs." if fits else
                    " The number of runs is not stated." if not stated else " Runs scored on different n would also explain it." if k > 1 else "")
            findings.append(("G", "high" if stated == 1 else "medium", r["claim_id"],
                             f"{r['value']}{'%' if is_percent(r) and not str(r['value']).strip().endswith('%') else ''} with n_eval={int(n)}, runs={k if stated else '?'} is not achievable "
                             f"(nearest {near:.{max(dec, 0) + 2}f}%).{note}", (r.get("quote") or "")[:160]))
    out.append(f"- granularity-tested rows: {g_tested} ({g_blind} more have n_eval, but so many items that every printed value is possible)")

    # C — consistency
    groups = defaultdict(list)
    for r in rows:
        if r.get("metric") == "delta":
            continue
        key = tuple((r.get(c) or "").strip().lower() for c in ("method", "dataset", "split", "metric", "setting"))
        if fnum(r.get("value", "")) is not None:
            groups[key].append(r)
    for key, rs in groups.items():
        vals, decs = {fnum(r["value"]) for r in rs}, {decimals(r["value"]) for r in rs}
        if len({is_percent(r) for r in rs}) > 1 and all(as_pct(r) for r in rs):      # 94.4% in the text, 0.944 in the table
            vals, decs = {round(as_pct(r)[0], 9) for r in rs}, {round(-math.log10(2 * as_pct(r)[1])) for r in rs}
        if len(vals) > 1:
            spread = max(vals) - min(vals)
            # same printed precision -> must be identical; mixed precision -> allow rounding of the coarser one
            tol = 0.0 if len(decs) == 1 else 0.5 * 10 ** -min(decs)
            if spread > tol + 1e-9:
                findings.append(("C", "medium", ",".join(r["claim_id"] for r in rs),
                                 f"same result printed as {sorted(vals)} at " + "; ".join(f"{r['claim_id']}@p{r.get('page','?')} {r.get('location','')}" for r in rs),
                                 " | ".join(key)))

    # D — deltas
    for r in rows:
        m = re.match(r"delta:\s*(\S+)\s*-\s*(\S+)", r.get("setting") or "")
        if r.get("metric") == "delta" and m and m.group(1) in by_id and m.group(2) in by_id:
            findings += [("D", sev, r["claim_id"], msg, (r.get("quote") or "")[:160]) for sev, msg in check_delta(r, by_id[m.group(1)], by_id[m.group(2)])]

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
            elif n and n * k <= 2_000_000 and per_item(r):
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
        elif na and na == nb and (ka or 1) == 1 and (kb or 1) == 1 and per_item(A) and per_item(B) and as_pct(A) and as_pct(B):
            p = mcnemar_best_p((as_pct(A)[0] - as_pct(B)[0]) / 100, int(na))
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
