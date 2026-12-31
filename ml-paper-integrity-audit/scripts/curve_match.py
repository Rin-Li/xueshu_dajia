#!/usr/bin/env python3
"""Find plotted curves that are copies of other curves, rescaled, shifted or relabelled.

Extracts vector polylines from one or more PDFs and compares every pair of curves that share the same number of
points. A plotted curve is an affine image of its data (each figure has its own axis mapping), so a curve copied and
multiplied by a constant (e.g. x0.931 or x13/11) or shifted shows up as an exact affine relation between the two
polylines. Two different smooth trends can also be close to affine, so a match additionally requires that the
high-frequency wiggles of both curves agree: independent runs have different noise even when their trends match.

Pairs inside one figure that are identical (legend entries, duplicate draws, error-band edges) are skipped unless
--same-page is given. Raster figures are not covered.

Usage: curve_match.py a.pdf [b.pdf ...] [--min-points 20] [--same-page] [--out curve_match.md]
Needs numpy and pymupdf (use a virtual environment). Reads the PDFs only.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("curve_match needs numpy and pymupdf: python3 -m venv v && v/bin/pip install numpy pymupdf")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rng_figure_check import extract  # noqa: E402

AFFINE_R2 = 0.99999   # 1 - residual variance after the best affine fit
WIGGLE_R = 0.97       # correlation of the high-pass components


def highpass(y: np.ndarray, w: int = 5) -> np.ndarray:
    """Remove a centred moving average, leaving the point-to-point wiggles."""
    if len(y) <= 2 * w:
        return y - y.mean()
    k = np.ones(2 * w + 1) / (2 * w + 1)
    return (y - np.convolve(np.pad(y, w, mode="edge"), k, mode="valid"))


def informative(y: np.ndarray) -> bool:
    """Curves with almost no wiggle (straight lines, smooth fits) match each other trivially."""
    h = highpass(y)
    return np.ptp(y) > 1e-6 and h.std() > 1e-3 * np.ptp(y) and len(np.unique(np.round(y, 3))) > len(y) // 3


def compare(a: np.ndarray, b: np.ndarray):
    """(scale, offset, affine R^2, wiggle correlation) of a ~ scale*b + offset."""
    A = np.stack([b, np.ones_like(b)], 1)
    coef, *_ = np.linalg.lstsq(A, a, rcond=None)
    res = a - A @ coef
    r2 = 1 - res.var() / max(a.var(), 1e-18)
    ha, hb = highpass(a), highpass(b)
    wr = float(np.corrcoef(ha, hb)[0, 1]) if ha.std() > 0 and hb.std() > 0 else 0.0
    return float(coef[0]), float(coef[1]), float(r2), wr


def collect(paths, min_points):
    curves = []
    import pymupdf
    for p in paths:
        for i, page in enumerate(pymupdf.open(p), 1):
            cs, _ = extract(page)
            for name, y in cs:
                if len(y) >= min_points and informative(y):
                    curves.append((Path(p).name, i, name, y))
    return curves


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--same-page", action="store_true", help="also report matches inside one page")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    curves = collect(a.pdf, a.min_points)
    by_len = defaultdict(list)
    for c in curves:
        by_len[len(c[3])].append(c)
    hits, tested = [], 0
    for group in by_len.values():
        for i, x in enumerate(group):
            for y in group[i + 1:]:
                same_page = x[0] == y[0] and x[1] == y[1]
                if same_page and not a.same_page:
                    continue
                tested += 1
                s, o, r2, wr = compare(x[3], y[3])
                if r2 >= AFFINE_R2 and wr >= WIGGLE_R:
                    hits.append((x, y, s, o, r2, wr))
    md = ["# curve_match", "", f"- PDFs {len(a.pdf)}, informative curves {len(curves)}, pairs compared {tested}, matches {len(hits)}",
          "- A match means one curve is an exact affine image of the other, wiggles included. Read both captions:",
          "  the same run plotted twice (e.g. main text and appendix) is benign; the same curve under two methods, tasks or papers is not.", ""]
    if hits:
        md += ["| curve A | curve B | scale (plot units) | offset | affine R² | wiggle r |", "|---|---|---|---|---|---|"]
        for x, y, s, o, r2, wr in sorted(hits, key=lambda h: (h[0][0] == h[1][0], -h[5])):
            md.append(f"| {x[0]} p{x[1]} {x[2]} | {y[0]} p{y[1]} {y[2]} | {s:.5g} | {o:.4g} | {r2:.7f} | {wr:.4f} |")
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
