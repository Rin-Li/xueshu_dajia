#!/usr/bin/env python3
"""Do plotted "results" in a PDF come from a seeded random number generator?

Extracts vector curves and scatter markers from the PDF and compares their noise with the output of
numpy.random.default_rng / numpy.random.seed (normal and uniform) for common seeds, at every stream offset and for
common smoothings (moving average, EMA, running sum). Curves on the same page with the same number of points are also
compared pairwise, which exposes "seed runs" made as mean + noise.

A lead needs a correlation far above what the other seeds reach on the same series (the control group), so it is
calibrated on the figure itself. Raster figures, log axes, unlisted seeds and other generators are not covered:
no lead does not mean the figure is genuine.

Usage: rng_figure_check.py paper.pdf [more.pdf ...] [--pages 5,9] [--seeds 7,2026] [--out rng.md]
Needs pymupdf and numpy (use a virtual environment). Reads the PDF only.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("rng_figure_check needs numpy and pymupdf: python3 -m venv v && v/bin/pip install numpy pymupdf")

SEEDS = [*range(0, 32), 42, 43, 44, 45, 64, 77, 88, 99, 100, 101, 111, 123, 128, 200, 256, 314, 456, 512, 666, 777, 789,
         888, 999, 1000, 1024, 1234, 1337, 2020, 2021, 2022, 2023, 2024, 2025, 2026, 2027, 2028, 3407, 12345]
GENS = {"default_rng.normal": lambda s, n: np.random.default_rng(s).standard_normal(n),
        "seed.randn": lambda s, n: np.random.RandomState(s).randn(n),
        "default_rng.uniform": lambda s, n: np.random.default_rng(s).random(n),
        "seed.rand": lambda s, n: np.random.RandomState(s).rand(n)}
NFFT = 4096
CHUNK = 128                      # rows per FFT block, bounds memory
MIN_POINTS, MAX_POINTS = 30, 1200
MIN_R, MIN_Z = 0.60, 10.0        # or r >= 0.9 with z >= 8 (short series cannot reach a high z)


def smooth(z, name):
    if name == "raw":
        return z
    if name == "cumsum":
        return np.cumsum(z, axis=-1)
    kind, p = name.split(":")
    if kind == "ma":
        w = int(p)
        c = np.cumsum(np.pad(z, ((0, 0), (w, 0))), axis=-1)
        out = np.zeros_like(z)
        out[:, w // 2: z.shape[1] - (w - 1 - w // 2)] = (c[:, w:] - c[:, :-w])[:, w - 1:]
        return out
    a, out = float(p), np.empty_like(z)
    out[:, 0] = z[:, 0]
    for i in range(1, z.shape[1]):
        out[:, i] = a * out[:, i - 1] + (1 - a) * z[:, i]
    return out


FILTERS = ["raw", "ma:3", "ma:5", "ma:7", "ma:9", "ma:15", "ema:0.6", "ema:0.8", "ema:0.9", "ema:0.95", "cumsum"]


class Bank:
    """Streams of all generators, seeds and filters, differenced (curves) or not (scatter), with their FFTs."""

    def __init__(self, seeds, filters, diff):
        self.seeds, self.keys, blocks = list(dict.fromkeys(seeds)), [], []
        for g, f in GENS.items():
            z = np.stack([f(s, NFFT) for s in self.seeds])
            for name in (filters if "uniform" not in g and g != "seed.rand" else filters[:1]):
                y = smooth(z, name)
                blocks.append(np.diff(y, axis=1, append=y[:, -1:]) if diff else y - y.mean(1, keepdims=True))
                self.keys.append((g, name))
        self.x = np.concatenate(blocks).astype(np.float32)
        self.f = np.empty((len(self.x), NFFT // 2 + 1), np.complex64)
        for i in range(0, len(self.x), CHUNK):
            self.f[i:i + CHUNK] = np.conj(np.fft.rfft(self.x[i:i + CHUNK], axis=1))
        self.n, self.norm = None, None

    def _norm(self, n):
        """Window norms for length n; only the last length is kept, in small blocks, to stay low on memory."""
        if n != self.n:
            self.n, self.norm = n, np.empty((len(self.x), NFFT - n + 1), np.float32)
            for i in range(0, len(self.x), CHUNK):
                x = np.pad(self.x[i:i + CHUNK].astype(np.float64), ((0, 0), (1, 0)))
                c1, c2 = np.cumsum(x, axis=1), np.cumsum(x * x, axis=1)
                s1, s2 = c1[:, n:] - c1[:, :-n], c2[:, n:] - c2[:, :-n]
                self.norm[i:i + CHUNK] = np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-9))
        return self.norm

    def search(self, y):
        """Best |r| over offsets, compared across seeds within each (generator, filter)."""
        n = len(y)
        y = y - y.mean()
        sd = np.sqrt(y @ y)
        if n < MIN_POINTS or not np.isfinite(sd) or sd < 1e-9:
            return None
        norm = self._norm(n)
        fy = np.fft.rfft(y / sd, NFFT)
        # correlation at offset o = sum_t y[t] x[o+t]
        top, arg = np.empty(len(self.x)), np.empty(len(self.x), int)
        for i in range(0, len(self.x), CHUNK):
            r = np.fft.irfft(np.conj(fy * self.f[i:i + CHUNK]), NFFT, axis=1)[:, :NFFT - n + 1] / norm[i:i + CHUNK]
            r = np.abs(r[:, :-1])
            top[i:i + CHUNK], arg[i:i + CHUNK] = r.max(1), r.argmax(1)
        best, S = None, len(self.seeds)
        for i, key in enumerate(self.keys):
            t = top[i * S:(i + 1) * S]
            j = int(t.argmax())
            rest = np.delete(t, j)
            z = (t[j] - rest.mean()) / max(rest.std(), 1e-3)
            if best is None or z > best["z"]:
                best = dict(r=float(t[j]), z=float(z), control=float(rest.max()), gen=key[0], filter=key[1], seed=self.seeds[j], offset=int(arg[i * S + j]))
        return best


def is_lead(b):
    return b is not None and (b["r"] >= MIN_R and b["z"] >= MIN_Z or b["r"] >= 0.9 and b["z"] >= 8)


def regular(x, y):
    """Put a polyline on its uniform x grid (plotting libraries drop collinear vertices). None if there is no grid."""
    d = np.diff(x)
    if len(x) < MIN_POINTS or (d <= 0).any():
        return None
    step = np.median(d)
    k = np.rint(d / step)
    if (k < 1).any() or np.abs(d / step - k).max() > 0.08 or k.sum() > 3 * len(x):
        return None
    grid = np.concatenate([[0], np.cumsum(k)])
    return np.interp(np.arange(int(grid[-1]) + 1), grid, y)[:MAX_POINTS]


def extract(page):
    """(curves, scatters): curves = [(label, y)], scatters = [(label, x, y)], both in drawing order."""
    curves, groups, last = [], defaultdict(list), None
    for n, d in enumerate(page.get_drawings()):
        items = d["items"]
        col = d.get("color") or d.get("fill")
        hexc = "#" + "".join(f"{round(255 * c):02x}" for c in col) if col else "none"
        if len(items) >= MIN_POINTS - 1 and d.get("color") and all(i[0] == "l" for i in items):
            joined = all(abs(a[2].x - b[1].x) < 1e-3 and abs(a[2].y - b[1].y) < 1e-3 for a, b in zip(items, items[1:]))
            if joined:
                p = np.array([[items[0][1].x, items[0][1].y]] + [[i[2].x, i[2].y] for i in items])
                y = regular(p[:, 0], -p[:, 1])
                if y is not None:
                    curves.append((f"curve {len(curves) + 1} {hexc} w={d.get('width') or 0:.2f}", y))
            continue
        r = d["rect"]
        if 0.5 < r.width < 15 and 0.5 < r.height < 15:
            key = (hexc, len(items), round(r.width, 1), round(r.height, 1))
            groups[key].append(((r.x0 + r.x1) / 2, -(r.y0 + r.y1) / 2))
    scat = []
    for (hexc, *_), v in groups.items():
        if MIN_POINTS <= len(v) <= MAX_POINTS:
            a = np.array(v)
            scat.append((f"scatter {hexc} n={len(a)}", a[:, 0], a[:, 1]))
    return curves, scat


def fir_r2(y, gen, seed, offset, lags=9):
    """Fit y as an arbitrary short linear filter of the matched stream; also the same fit for a neighbouring seed."""
    out = []
    for s in (seed, seed + 1):
        z, best = GENS[gen](s, NFFT), 0.0
        for o in range(max(0, offset - 12), offset + 13):
            t = np.arange(lags, len(y) - lags)
            if o + len(y) > NFFT or len(t) < 3 * lags:
                continue
            X = np.stack([z[o + t + k] for k in range(-lags, lags + 1)], 1)
            X, v = X - X.mean(0), y[t] - y[t].mean()
            b, *_ = np.linalg.lstsq(X, v, rcond=None)
            best = max(best, 1 - ((v - X @ b) ** 2).sum() / (v @ v))
        out.append(best)
    return out


def scan_page(page, cb, sb, max_pairs=300):
    curves, scat = extract(page)
    leads, tested, explained = [], 0, set()
    for name, y in curves:
        b = cb.search(np.diff(y))
        tested += 1
        if is_lead(b):
            leads.append((name, b, None))
            explained.add(name)
    by_len = defaultdict(list)
    for c in curves:
        by_len[len(c[1])].append(c)
    # a pair adds information only when neither curve is a lead on its own
    pairs = [(a, b) for v in by_len.values() for i, a in enumerate(v) for b in v[i + 1:] if not {a[0], b[0]} & explained]
    skipped = max(0, len(pairs) - max_pairs)
    for (na, ya), (nb, yb) in pairs[:max_pairs]:
        d = ya - yb
        if np.ptp(d) < 1e-3:
            continue
        b = cb.search(np.diff(d))
        tested += 1
        if is_lead(b):
            leads.append((f"{na} − {nb}", b, fir_r2(d, b["gen"], b["seed"], b["offset"])))
    for name, x, y in scat:
        t = (x - x.mean()) / max(x.std(), 1e-9)
        A = np.stack([np.ones_like(t), t, t * t], 1)
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        for lab, v in (("x", x), ("y", y), ("y − trend(x)", res)):
            b = sb.search(v)
            tested += 1
            if is_lead(b):
                leads.append((f"{name} {lab}", b, None))
    return len(curves), len(scat), tested, skipped, leads


def _group(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r[0], r[2]["gen"], r[2]["seed"])].append(r)
    return g


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--pages", default="")
    ap.add_argument("--seeds", default="", help="extra seeds, comma separated (e.g. the paper's own seed or submission id)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    try:
        import pymupdf
    except ImportError:
        sys.exit("rng_figure_check needs pymupdf: python3 -m venv v && v/bin/pip install numpy pymupdf")
    seeds = SEEDS + [int(s) for s in a.seeds.split(",") if s.strip()]
    cb, sb = Bank(seeds, FILTERS, True), Bank(seeds, ["raw"], False)
    want = {int(p) for p in a.pages.split(",") if p.strip()}
    md = ["# rng_figure_check", ""]
    for f in a.pdf:
        rows, nc, ns, nt, sk, raster = [], 0, 0, 0, 0, 0
        for i, page in enumerate(pymupdf.open(f), 1):
            if want and i not in want:
                continue
            c, s, t, k, leads = scan_page(page, cb, sb)
            nc, ns, nt, sk = nc + c, ns + s, nt + t, sk + k
            raster += len(page.get_images())
            rows += [(i, *x) for x in leads]
        md += [f"## {Path(f).name}", "", f"- curves {nc}, scatter groups {ns}, series tested {nt}, pairs skipped {sk}, raster images not checked {raster}",
               f"- leads: {len(rows)}"]
        if not nc + ns:
            md.append("- ⚠ no vector data found: not assessable, not clean")
        for (pg, gen, seed), v in sorted(_group(rows).items()):
            if len(v) >= 3:
                o = [x[2]["offset"] for x in v]
                md.append(f"- **page {pg}: {len(v)} series share {gen}({seed})**, offsets {sorted(o)[:30]}: evenly spaced offsets mean consecutive draws from one script")
        if rows:
            md += ["", "| page | series | generator | seed | offset | smoothing | \\|r\\| | best other seed | z | FIR R² (seed / seed+1) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for p, name, b, fir in sorted(rows, key=lambda x: (x[0], x[2]["offset"]))[:60]:
                md.append(f"| {p} | {name} | {b['gen']} | {b['seed']} | {b['offset']} | {b['filter']} | {b['r']:.3f} | {b['control']:.3f} | {b['z']:.0f} | "
                          + (f"{fir[0]:.3f} / {fir[1]:.3f}" if fir else "—") + " |")
        md.append("")
    text = "\n".join(md)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
