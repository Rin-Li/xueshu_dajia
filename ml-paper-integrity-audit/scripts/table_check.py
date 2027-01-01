#!/usr/bin/env python3
"""Recompute every ruled table of a paper straight from the PDF. No transcription, so no typing errors and full coverage.

Each relation is calibrated on the table itself: it is used only when most rows (or columns) of that table satisfy it, and
then the cells that break it are reported. A misread table or an unusual definition (weighted average, macro F1, several
relevant items) fails for most rows and therefore stays silent.
  mean    an average or total column/row does not match its members
  f1      F1 is not the harmonic mean of the printed P and R
  rank    Hit@k, NDCG@k and MRR cannot hold together (one relevant item per query)
  order   Hit@k, Recall@k or top-k accuracy falls when k grows
  bold    the bold cell is not the best of its column (or row)
  gain    an improvement/difference row does not match the two rows it compares
  repeat  the same result printed in two tables with different values
  twin    two differently named rows or columns with identical numbers, or with the same digits after the decimal point
Hits are leads. Open the page and read the caption before reporting one.

Usage: table_check.py paper.pdf [more.pdf ...] [--pages 5,9] [--out table_check.md] [--claims claims_draft.csv]
  --claims writes every cell as a draft claims table for claims_check.py: fill in dataset, n_eval and runs, drop what you do not need.
Needs pymupdf (use a virtual environment). Reads the PDF only. Tables without horizontal rules and tables pasted as images are
not read; captions without a readable table are listed, check those by hand.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdf_tables import CAPTION, tables  # noqa: E402

AVG = re.compile(r"\b(avg|average|averaged|mean|overall|total|sum|all|aggregate)\b|^(μ|∅)$", re.I)
GAIN = re.compile(r"improv|\bimp\b|\bgains?\b|^[Δ∆]|[Δ∆]$|[Δ∆]\s*(%|\(|vs|prev|best|over|to\b)|\bdelta\b|\bdiff(\.|erence)?\s*($|%|\(|vs|to\b)|\b(rel(ative)?|abs(olute)?)\.?\s*(change|diff|imp|gain)|^sub$|^\W*vs\b|\bdrop\b", re.I)
LOWER = re.compile(r"\b(mse|mae|rmse|mape|smape|error|err|loss|fid|kid|latency|time|ppl|perplexity|wer|cer|eer|lpips|nfe|flops?|params?|memory|cost|ece|nll|hd95|assd|ate|rpe|epe|regret|rank|sec|seconds|ms)\b", re.I)
SKYLINE = re.compile(r"oracle|upper|human|ground.?truth|\bgt\b|skyline|teacher|reference|supervised|full.?data|real data|expert", re.I)
OURS = re.compile(r"\bours?\b|\(ours\)|proposed", re.I)


class Grid:
    """A table, or its transpose: cells[r][c] plus row and column names."""

    def __init__(self, t, flip=False):
        self.t, self.flip = t, flip
        cells, rows, cols, grp = [r[1] for r in t.rows], [r[0] for r in t.rows], t.header, [r[2] for r in t.rows]
        if flip:
            cells, rows, cols, grp = [list(c) for c in zip(*cells)], cols, rows, [0] * len(cols)
        self.cells, self.rows, self.cols, self.group = cells, rows, cols, grp
        self.nr, self.nc = len(rows), len(cols)

    def at(self, r, c):
        x = self.cells[r][c]
        return x if x is not None and x.value is not None else None

    def name(self, r, c):
        a, b = (self.cols[c], self.rows[r]) if self.flip else (self.rows[r], self.cols[c])
        return f"{a[:50] or '?'} × {b[:50] or '?'}"


def leaf(h: str) -> str:
    return h.split(" / ")[-1].strip()


# ---------------------------------------------------------------- mean / total
def member_sets(c, n):
    """Natural member sets of a summary column: neighbours on one side with stride 1-4, or every other column."""
    seen = set()
    for step in (1, 2, 3, 4):
        for sign in (-1, 1):
            ks = list(range(c + sign * step, -1 if sign < 0 else n, sign * step))
            for m in range(2, len(ks) + 1):
                s = tuple(sorted(ks[:m]))
                if s not in seen:
                    seen.add(s)
                    yield s
    s = tuple(k for k in range(n) if k != c)
    if len(s) >= 2 and s not in seen:
        yield s


# A relation is believed when its log-odds exceed SURE. Every row that fits adds log(1 / chance of fitting by luck), every row
# that does not costs MISS (a 2% error rate), and the number of relations tried is paid for. A clear relation therefore
# survives several wrong cells, while a two-member "average" that fits three rows by luck is dropped.
SURE, MISS = 4.6, 3.9


def relation(rows, tried):
    """rows = [(key, recomputed, printed, tolerance, width of the plausible range)] -> (log-odds, fitting rows, breaking rows)."""
    ok, bad = [x for x in rows if abs(x[1] - x[2]) <= x[3]], [x for x in rows if abs(x[1] - x[2]) > x[3]]
    pairs = [(a, b) for a in rows for b in rows if a is not b][:900]
    luck = sum(abs(a[1] - b[2]) <= a[3] for a, b in pairs) / max(len(pairs), 1)       # how often a row fits another row's value
    return sum(-math.log(min(1.0, max(luck, 2 * x[3] / x[4]))) for x in ok) - MISS * len(bad) - math.log(tried), ok, bad


def mean_leads(g):
    leads, info = [], []
    for c in range(g.nc):
        h, best = leaf(g.cols[c]), None
        named = bool(AVG.search(h))
        if GAIN.search(h):
            continue                        # the gain of an average is not the average of the gains
        kinds = ["mean"] + (["mean of absolute values"] if named else []) + (["sum"] if re.search(r"total|sum|overall|\ball\b", h, re.I) else [])
        sets = [s for s in member_sets(c, g.nc) if named or len(s) >= 3]
        for s in sets:
            data = []
            for r in range(g.nr):
                t, m = g.at(r, c), [g.at(r, k) for k in s]
                if t is not None and all(m) and len({x.dec for x in m}) <= 2 and not GAIN.search(leaf(g.rows[r])):
                    data.append((r, t, m))
            if len(data) < 3:
                continue
            for kind in kinds:
                rows, f1 = [], 0
                for r, t, m in data:
                    v, w = [abs(x.value) if "absolute" in kind else x.value for x in m], 1 if kind == "sum" else 1 / len(m)
                    mu, tol = w * sum(v), 2 * t.half + 2 * w * sum(x.half for x in m) + 1e-9        # one printed unit, so truncation passes
                    width = max(v) - min(v) if kind != "sum" else sum(v) - max(v)
                    if width < 4 * tol or ("absolute" in kind and min(x.value for x in m) >= 0):
                        continue            # members too similar: any average would fit
                    if abs(mu - t.value) > tol:
                        if len(v) == 2 and min(v) > 0 and abs(2 * v[0] * v[1] / (v[0] + v[1]) - t.value) <= tol:
                            f1 += 1
                            continue
                        if (kind == "sum" and (t.value < max(v) or "%" in t.text)) or (len(v) == 2 and not min(v) <= t.value <= max(v)):
                            continue        # another kind of row, not a wrong total
                    rows.append((r, mu, t.value, tol, width))
                if len(rows) < 3 or f1:     # a harmonic mean: see f1_leads
                    continue
                odds, ok, bad = relation(rows, len(sets) * len(kinds))
                if best is None or odds > best[0]:
                    best = (odds, s, kind, ok, bad)
        if best and len(best[3]) >= 3:
            odds, s, kind, ok, bad = best
            near = sum(abs(x[1] - x[2]) < 6 * x[3] for x in bad)
            if odds > SURE if named else (odds > 2 * SURE and len(ok) >= 6 and len(ok) >= 0.85 * (len(ok) + len(bad)) and near <= 1):
                for r, mu, _, _, _ in bad:
                    t = g.at(r, c)
                    leads.append(("mean", "medium", g.name(r, c), f"printed {t.text}, the {kind} of its {len(s)} members is {mu:.{t.dec + 1}f} "
                                  f"({', '.join(g.at(r, k).text for k in s[:8])}{' …' if len(s) > 8 else ''}); holds for {len(ok)} of {len(ok) + len(bad)} {'columns' if g.flip else 'rows'}"))
                continue
        if named and sum(g.at(r, c) is not None for r in range(g.nr)) >= 3:
            info.append(f"'{g.cols[c][:60]}' is not a plain mean of its neighbours (weighted, or over other items?)")
    return leads, info


# ---------------------------------------------------------------- precision / recall / F1
def f1_leads(g):
    kind = []
    for h in g.cols:
        x = re.sub(r"[↑↓()%\s\-_.*]", "", leaf(h)).lower()
        x = re.sub(r"^(macro|micro|mac|mic)|(macro|micro)$", "", x)
        kind.append("p" if re.fullmatch(r"p|pre|prec|precision|p(ans|ent|rel|arg)", x) else "r" if re.fullmatch(r"r|re|rec|recall|r(ans|ent|rel|arg)", x)
                    else "f" if re.fullmatch(r"f1?|f1?score|fmeasure|f1measure|f1(ans|ent|rel|arg)", x) else "")
    leads = []
    for c, k in enumerate(kind):
        if k != "f":
            continue
        p = next((i for i in sorted(range(g.nc), key=lambda i: abs(i - c)) if kind[i] == "p" and abs(i - c) <= 3), None)
        q = next((i for i in sorted(range(g.nc), key=lambda i: abs(i - c)) if kind[i] == "r" and abs(i - c) <= 3), None)
        if p is None or q is None:
            continue
        ok, bad = [], []
        for r in range(g.nr):
            P, R, F = g.at(r, p), g.at(r, q), g.at(r, c)
            if None in (P, R, F) or P.value <= 0 or R.value <= 0 or AVG.search(leaf(g.rows[r])):
                continue            # the F1 of averages is not the average F1
            f = lambda a, b: 2 * a * b / (a + b)  # noqa: E731
            lo, hi = f(max(P.value - 2 * P.half, 1e-12), max(R.value - 2 * R.half, 1e-12)), f(P.value + 2 * P.half, R.value + 2 * R.half)
            e = 2 * F.half + 1e-9 + (float(F.pm) if F.pm else 0)      # averaged over runs: the identity holds only roughly
            (ok if lo - e <= F.value <= hi + e else bad).append((r, f(P.value, R.value)))
        if len(ok) >= 3 and len(ok) >= 0.6 * (len(ok) + len(bad)):
            for r, v in bad:
                F = g.at(r, c)
                leads.append(("f1", "medium" if abs(v - F.value) > 0.02 * v else "low", g.name(r, c), f"printed {F.text}, but P={g.at(r, p).text} and R={g.at(r, q).text} give {v:.{F.dec + 1}f}; "
                              f"the identity holds for {len(ok)} of {len(ok) + len(bad)} rows (F1 averaged over classes or runs also breaks it)"))
    return leads


# ---------------------------------------------------------------- ranking metrics
RANK = re.compile(r"^(hits?|hr|h|r|recall|rec|top|acc|ndcg|n|mrr|m|pass|p@?ass|success|sr)\W*@?\W*(\d{1,4})?$", re.I)
KIND = {"hits": "hit", "hit": "hit", "hr": "hit", "h": "hit", "r": "hit", "recall": "hit", "rec": "hit", "top": "hit", "acc": "hit", "pass": "hit", "success": "hit", "sr": "hit",
        "ndcg": "ndcg", "n": "ndcg", "mrr": "mrr", "m": "mrr"}


def rank_blocks(g):
    """Consecutive ranking-metric columns of one dataset: {(kind, k): column}. A repeated metric starts a new block."""
    blocks, cur = [], {}
    for c, h in enumerate(g.cols):
        m = RANK.match(re.sub(r"[↑↓%()\s]", "", leaf(h)).strip())
        key = (KIND[m.group(1).lower()], int(m.group(2) or 0)) if m and m.group(1).lower() in KIND else None
        if key and not key[1] and key[0] != "mrr":
            key = None
        if key is None or key in cur:
            if cur:
                blocks.append(cur)
            cur = {}
        if key:
            cur[key] = c
    return blocks + ([cur] if cur else [])


def gain_bounds(hits, K, g_, tail):
    """Bounds of the mean gain when hits = [(k, lo, hi)] is the cumulative share of queries whose single relevant item is in the top k."""
    lo = hi = 0.0
    prev = (0, 0.0, 0.0)
    for k, a, b in hits:
        lo += max(a - prev[2], 0) * g_(k)
        hi += max(b - prev[1], 0) * g_(prev[0] + 1)
        prev = (k, a, b)
    return lo, hi + (max(1 - prev[1], 0) * g_(prev[0] + 1) if tail else 0)


def rank_leads(g):
    leads = []
    for b in rank_blocks(g):
        ks = sorted(k for kind, k in b if kind == "hit")
        if len(ks) >= 2:
            ok, bad = 0, []
            for r in range(g.nr):
                v = [g.at(r, b["hit", k]) for k in ks]
                if None in v:
                    continue
                drop = [(ks[i], ks[i + 1], v[i], v[i + 1]) for i in range(len(v) - 1) if v[i].value > v[i + 1].value + 1e-9]
                ok += not drop
                bad += [(r, d) for d in drop]
            if ok >= 3 and ok >= 0.75 * (ok + len({r for r, _ in bad})):
                leads += [("order", "medium", g.name(r, b["hit", k2]), f"@{k1} = {x.text} but @{k2} = {y.text}: this metric cannot fall when k grows") for r, (k1, k2, x, y) in bad]
        for (kind, K), c in b.items():
            use = [k for k in ks if not K or k <= K]
            if kind == "hit" or not use or (kind == "ndcg" and use[-1] != K) or (kind == "mrr" and K and use[-1] != K):
                continue
            g_ = (lambda x: 1 / math.log2(x + 1)) if kind == "ndcg" else (lambda x: 1 / x)
            ok, bad = 0, []
            for r in range(g.nr):
                t, v = g.at(r, c), [g.at(r, b["hit", k]) for k in use]
                if t is None or None in v:
                    continue
                sc = 100.0 if max(x.value for x in v + [t]) > 1 else 1.0
                lo, hi = gain_bounds([(k, (x.value - 2 * x.half) / sc, (x.value + 2 * x.half) / sc) for k, x in zip(use, v)], K, g_, kind == "mrr" and not K)
                y, e = t.value / sc, 2 * t.half / sc + 1e-9
                if lo - e <= y <= hi + e:
                    ok += 1
                else:
                    bad.append((r, f"{leaf(g.cols[c])} = {t.text} is outside [{lo * sc:.4g}, {hi * sc:.4g}], the range allowed by " + ", ".join(f"@{k} = {x.text}" for k, x in zip(use, v))))
            if ok >= 3 and ok >= 0.7 * (ok + len(bad)):
                leads += [("rank", "medium", g.name(r, c), f"{msg} with one relevant item per query; holds for {ok} of {ok + len(bad)} rows") for r, msg in bad]
    return leads


# ---------------------------------------------------------------- bold cells
def explained(col, marked, d):
    """Rows of `marked` that are NOT the best (direction d) under any split of the column into consecutive groups with one mark each."""
    val, rows = {r: d * x.value for r, x in col}, [r for r, _ in marked]
    wrong = set()
    for i, r in enumerate(rows):
        lo = rows[i - 1] if i else -1
        above = [q for q in val if lo < q < r]
        if i == 0:
            wrong |= {r} if any(val[q] > val[r] + 1e-9 for q in above) else set()
        else:       # every row between two marks must be beaten by the nearer mark's side of some cut
            cut = next((k for k in range(len(above) + 1) if all(val[q] <= val[lo] + 1e-9 for q in above[:k]) and all(val[q] <= val[r] + 1e-9 for q in above[k:])), None)
            if cut is None:
                wrong.add(min((lo, r), key=lambda q: val[q]))
    if rows and any(val[q] > val[rows[-1]] + 1e-9 for q in val if q > rows[-1]):
        wrong.add(rows[-1])
    return wrong


def bold_leads(g):
    """(number of bold cells that can be best, leads) for the column-wise reading of this grid. One lead per row."""
    good, bad = 0, defaultdict(list)
    filled = [[x for x in (g.at(r, c) for c in range(g.nc)) if x] for r in range(g.nr)]
    full = {r for r, xs in enumerate(filled) if len(xs) >= 3 and all(x.bold for x in xs)}
    cols, votes = [], Counter()
    for c in range(g.nc):
        col = [(r, g.at(r, c)) for r in range(g.nr) if g.at(r, c) and not GAIN.search(leaf(g.rows[r])) and not SKYLINE.search(g.rows[r])]
        marked = [(r, x) for r, x in col if x.bold]
        if len(col) < 3 or not marked or len(marked) > 0.5 * len(col) or GAIN.search(leaf(g.cols[c])):
            continue
        by = {d: explained(col, marked, d) for d in (1, -1)}
        cols.append((c, col, marked, by))
        votes.update(d for d in by if not by[d] and by[-d])
    for c, col, marked, by in cols:
        arrow = 1 if "↑" in g.cols[c] else -1 if "↓" in g.cols[c] else 0
        d = arrow or (-1 if LOWER.search(g.cols[c]) else 1 if votes[1] >= votes[-1] else -1)
        wrong = by[d] if arrow or by[-d] else set()         # without an arrow, either direction may be meant
        for r, x in marked:
            scope = [(q, y) for q, y in col if g.group[q] == g.group[r]]
            if r in wrong and (len(scope) < 2 or any(d * (y.value - x.value) > 1e-9 for _, y in scope)):
                q, y = max(scope if len(scope) >= 2 else col, key=lambda z: d * z[1].value)
                bad[r].append(f"{leaf(g.cols[c])[:24] or '?'}: {x.text} but {g.rows[q][:28] or '?'} {y.text}{'' if arrow else ' (higher' if d > 0 else ' (lower'}{'' if arrow else ' is better, inferred)'}")
            else:
                good += 1
    leads = []
    for r, xs in bad.items():
        leads.append(("bold", "low" if r in full or not OURS.search(g.rows[r]) else "medium", g.rows[r][:60] or "?", f"{len(xs)} bold cell(s) are not the best: {'; '.join(xs[:5])}{' …' if len(xs) > 5 else ''}"
                      + ("; the whole row is bold, so it may only mark the method" if r in full else "")))
    return good, leads


# ---------------------------------------------------------------- improvement rows
def gain_leads(g):
    """A labelled improvement row must be a - b or (a - b) / b for two rows, or for one row against the best of the others."""
    leads = []
    for r in range(g.nr):
        vals = [(c, g.at(r, c)) for c in range(g.nc) if g.at(r, c)]
        if len(vals) < 3 or not GAIN.search(leaf(g.rows[r])):
            continue
        others, best, tried = [q for q in range(g.nr) if q != r and not GAIN.search(leaf(g.rows[q]))], None, 0
        for a in others:
            for b in [None] + others:
                if a == b:
                    continue
                for rel in (True, False):
                    tried += 1
                    n_ok, bad, odds = 0, [], 0.0
                    for c, t in vals:
                        x, pool = g.at(a, c), [y for y in (g.at(q, c) for q in (others if b is None else [b]) if q != a) if y]
                        if x is None or not pool:
                            continue
                        up = x.value >= sum(z.value for z in pool) / len(pool)
                        y = (max if up else min)(pool, key=lambda z: z.value)
                        if rel and y.value == 0:
                            continue
                        f = (lambda u, v: (u - v) / v * 100) if rel else (lambda u, v: u - v)
                        c4 = [abs(f(u, v)) for u in (x.value - 2 * x.half, x.value + 2 * x.half) for v in (y.value - 2 * y.half, y.value + 2 * y.half) if v]
                        lo, hi = (0.0 if abs(x.value - y.value) <= 2 * (x.half + y.half) else min(c4)) - 2 * t.half - 1e-9, max(c4) + 2 * t.half + 1e-9
                        if lo <= abs(t.value) <= hi:
                            n_ok += 1
                            odds += max(0.0, math.log(max(max(abs(z.value) for _, z in vals), 1e-9) / (hi - max(lo, 0))))
                        else:
                            bad.append((c, t, x, y, f(x.value, y.value)))
                            odds -= MISS
                    if n_ok and (best is None or odds > best[0]):
                        best = (odds, a, rel, n_ok, bad)
        if best and best[0] - math.log(tried) > SURE and best[3] >= 3:
            for c, t, x, y, v in best[4]:
                leads.append(("gain", "medium", g.name(r, c), f"printed {t.text}, but {g.rows[best[1]][:30]} {x.text} vs {y.text} gives {v:.3g}{'%' if best[2] else ''}; "
                              f"this reading holds for {best[3]} of {best[3] + len(best[4])} {'rows' if g.flip else 'columns'}"))
    return leads


# ---------------------------------------------------------------- identical rows, shared decimals
def twin_leads(g):
    frac = defaultdict(Counter)
    for row in g.cells:
        for x in row:
            if x is not None and x.value is not None and x.dec and x.value % 1:
                frac[x.dec][round(abs(x.value) % 1, x.dec)] += 1
    share = {d: sum((n / sum(f.values())) ** 2 for n in f.values()) for d, f in frac.items()}     # chance that two cells share decimals
    leads, pairs = [], max(1, g.nr * (g.nr - 1) // 2)
    for a, b in combinations(range(g.nr), 2):
        if GAIN.search(leaf(g.rows[a])) or GAIN.search(leaf(g.rows[b])):
            continue
        both = [(x, y) for x, y in ((g.at(a, c), g.at(b, c)) for c in range(g.nc)) if x and y and x.dec and x.dec == y.dec and (x.value % 1 or y.value % 1)]
        if len(both) < 4:
            continue
        same = [(x, y) for x, y in both if round(abs(x.value) % 1, x.dec) == round(abs(y.value) % 1, y.dec)]
        p = pairs * math.comb(len(both), len(same)) * math.prod(share[x.dec] for x, _ in same)
        if len(same) < max(4, 0.75 * len(both)) or p > 1e-4:
            continue
        equal = sum(x.value == y.value for x, y in same)
        na, nb = g.rows[a], g.rows[b]
        if equal == len(both):
            words = [set(re.findall(r"[a-z]{3,}", leaf(s).lower())) for s in (na, nb)]
            if words[0] and words[1] and words[0] != words[1] and not any("*" in s for s in (na, nb)):      # default settings repeated in an ablation are normal
                leads.append(("twin", "low", f"{na[:50] or '?'} = {nb[:50] or '?'}", f"all {equal} numbers are identical: " + " ".join(x.text for x, _ in both[:8])))
        elif len(same) - equal >= 3:
            leads.append(("twin", "medium", f"{na[:50] or '?'} ~ {nb[:50] or '?'}", f"{len(same)} of {len(both)} cells have the same digits after the decimal point but differ before it (chance about {p:.0e}): "
                          + ", ".join(f"{x.text}/{y.text}" for x, y in same[:8])))
    return leads


# ---------------------------------------------------------------- the same result in two tables
def repeat_leads(ts):
    key = lambda s: re.sub(r"[^0-9a-z@α-ω]+", "", s.lower())  # noqa: E731
    maps = []
    for t in ts:
        m = {}
        for label, row, _ in t.rows:
            for h, x in zip(t.header, row):
                if x is not None and x.value is not None and x.dec and key(label) and key(h):
                    k = (key(label), key(h))
                    m[k] = None if k in m else (x, label, h)        # ambiguous names are dropped
        maps.append({k: v for k, v in m.items() if v})
    leads = []
    for i, j in combinations(range(len(ts)), 2):
        both = maps[i].keys() & maps[j].keys()
        diff = [k for k in both if abs(maps[i][k][0].value - maps[j][k][0].value) > maps[i][k][0].half + maps[j][k][0].half + 1e-9]
        same = len(both) - len(diff)
        if diff and same >= 4 and same >= 0.7 * len(both):
            msg = "; ".join(f"{maps[i][k][1][:30]} × {leaf(maps[i][k][2])[:24]}: {maps[i][k][0].text} vs {maps[j][k][0].text}" for k in sorted(diff)[:5])
            leads.append((same / len(both), ("repeat", "medium", f"{name(ts[i])} vs {name(ts[j])}", f"{same} shared cells agree, {len(diff)} differ: {msg}{' …' if len(diff) > 5 else ''}")))
    return [x for _, x in sorted(leads, key=lambda x: -x[0])[:8]]


def name(t) -> str:
    m = CAPTION.match(t.caption)
    return (f"Table {m.group(2)}" if m else "a table without caption") + f" (p{t.page})"


def check(t):
    """All leads of one table."""
    g, f = Grid(t), Grid(t, flip=True)
    leads, info = [], []
    for x in (g, f):
        a, b = mean_leads(x)
        leads, info = leads + a, info + b
        leads += f1_leads(x) + rank_leads(x) + gain_leads(x) + twin_leads(x)
    wrong = lambda ls: sum(int(x[3].split()[0]) for x in ls)  # noqa: E731
    (ga, ba), (gb, bb) = bold_leads(g), bold_leads(f)
    good, bad = (ga, ba) if ga * (gb + wrong(bb)) >= gb * (ga + wrong(ba)) else (gb, bb)
    if good >= 3 and good >= 0.75 * (good + wrong(bad)):
        leads += bad
    return leads, info


def captions(pdf):
    import pymupdf
    out = {}
    for i, page in enumerate(pymupdf.open(pdf), 1):
        for b in page.get_text("blocks"):
            m = CAPTION.match(b[4].strip().replace("\n", " "))
            if m and re.match(r"\s*([:.|]|[A-Z(])", b[4].strip().replace("\n", " ")[m.end():] or ":"):
                out.setdefault(m.group(2), i)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--pages", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--claims", default="", help="write all cells as a draft claims.csv")
    a = ap.parse_args()
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        sys.exit("table_check needs pymupdf: python3 -m venv v && v/bin/pip install pymupdf")
    want, md, draft = {int(p) for p in a.pages.split(",") if p.strip()}, ["# table_check", ""], []
    for pdf in a.pdf:
        ts = tables(pdf, want)
        found = {CAPTION.match(t.caption).group(2) for t in ts if t.caption}
        missed = [f"{k} (p{p})" for k, p in captions(pdf).items() if k not in found and (not want or p in want)]
        leads, info = [], []
        for t in ts:
            ls, inf = check(t)
            leads += [(t, *x) for x in ls]
            info += [f"{name(t)}: {x}" for x in inf]
        leads += [(None, *x) for x in repeat_leads(ts)]
        cells = sum(c is not None for t in ts for _, r, _ in t.rows for c in r)
        md += [f"## {Path(pdf).name}", "", f"- tables read {len(ts)}, numeric cells {cells}, leads {len(leads)}"]
        if missed:
            md.append(f"- ⚠ captions without a readable table, check by hand: {', '.join(missed)}")
        if leads:
            md += ["", "| check | severity | table | cell | finding |", "|---|---|---|---|---|"]
            for t, kind, sev, cell, msg in sorted(leads, key=lambda x: (x[2] != "medium", x[1])):
                md.append("| " + " | ".join(s.replace("|", "/") for s in (kind, sev, name(t) if t else "two tables", cell, msg)) + " |")
        if info:
            md += ["", "Not recomputable automatically:"] + [f"- {x}" for x in info[:20]]
        md.append("")
        for t in ts:
            for r, (label, row, _) in enumerate(t.rows, 1):
                for c, x in enumerate(row, 1):
                    if x is not None:
                        up, low = ([""] + t.header[c - 1].split(" / "))[-2:]
                        draft.append(dict(claim_id=f"p{t.page}y{t.bbox[1]:.0f}r{r}c{c}", page=t.page, location=name(t), method=label, dataset=up, metric=low, value=re.split(r"±|\+/-|\(", x.text)[0].strip(),
                                          unit="%" if "%" in x.text or "%" in t.header[c - 1] or "%" in t.caption else "", pm=x.pm, quote=t.caption[:100]))
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    if a.claims:
        with open(a.claims, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, "claim_id,page,location,method,dataset,split,metric,value,unit,n_eval,runs,pm,setting,quote".split(","), restval="")
            w.writeheader()
            w.writerows(draft)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
