#!/usr/bin/env python3
"""Find results shared between papers, and table rows derived from other rows by an offset.

Across papers (give two or more PDFs, e.g. one author's submissions of the same season):
  - runs of >= N consecutive decimal numbers that appear in more than one paper (a result row reused as another
    paper's own result, or a shared baseline table);
  - byte-identical embedded images (figures reused across papers; logos are skipped by size and frequency).
Inside each paper:
  - number rows equal to another row of the same paper plus a constant offset in every cell, or differing only by
    whole multiples of a round step (5, 10, 20 ...) in most cells.

Shared baseline tables copied from a public source with attribution are common and benign. What matters is a row
that one paper presents as its own result, rows that two papers on different methods both claim, and offsets that
change who ranks first. Every hit is a lead to read in context.

Usage: cross_paper_check.py a.pdf b.pdf ... [--ngram 5] [--out cross_paper.md]
Needs pymupdf (use a virtual environment) for images; text uses pdftotext when present, else pymupdf.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

NUM = re.compile(r"(?<![\w.])[-−]?\d{1,4}\.\d{1,4}(?![\w.])")


def page_texts(pdf: str) -> list[str]:
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True, errors="replace").stdout
        return out.split("\f")
    import pymupdf
    return [p.get_text() for p in pymupdf.open(pdf)]


def number_rows(pdf: str):
    """[(page, line text, [numbers as printed])] for lines with >= 3 decimal numbers."""
    rows = []
    for pg, t in enumerate(page_texts(pdf), 1):
        for line in t.splitlines():
            nums = [m.group(0).replace("−", "-") for m in NUM.finditer(line)]
            if len(nums) >= 3:
                rows.append((pg, " ".join(line.split())[:140], nums))
    return rows


def shared_ngrams(papers: dict, n: int):
    seen = defaultdict(set)
    where = defaultdict(dict)
    for name, rows in papers.items():
        for pg, line, nums in rows:
            for i in range(len(nums) - n + 1):
                g = tuple(nums[i:i + n])
                if len(set(g)) < 3:          # 0.00 0.00 0.00 ... carries no information
                    continue
                seen[g].add(name)
                where[g].setdefault(name, (pg, line))
    groups = defaultdict(list)          # merge overlapping n-grams of the same line pair
    for g, names in seen.items():
        if len(names) >= 2:
            key = tuple(sorted((nm, where[g][nm]) for nm in names))
            groups[key].append(g)
    return groups


def offset_rows(rows, min_cells: int = 4):
    """Pairs of rows in one paper whose cells differ by one constant, or by round steps in most cells."""
    hits = []
    for (pa, la, a), (pb, lb, b) in combinations(rows, 2):
        if len(a) != len(b) or len(a) < min_cells or a == b or len(set(a)) < 3 or len(set(b)) < 3:
            continue        # rows of repeated values differ by a constant trivially
        try:
            x, y = [float(v) for v in a], [float(v) for v in b]
        except ValueError:
            continue
        d = [round(u - v, 4) for u, v in zip(x, y)]
        nz = [v for v in d if v != 0]
        if not nz:
            continue
        if len(set(d)) == 1 and abs(d[0]) >= 0.05:
            hits.append((pa, la, pb, lb, f"every cell differs by exactly {d[0]:g}"))
            continue
        for step in (5.0, 10.0):
            whole = [v for v in nz if abs(v) >= step and abs(v / step - round(v / step)) < 1e-6]
            if len(whole) >= max(min_cells - 1, int(0.75 * len(d))):
                hits.append((pa, la, pb, lb, f"{len(whole)}/{len(d)} cells differ by whole multiples of {step:g}: {sorted(set(whole))[:6]}"))
                break
    return hits


def image_hashes(pdf: str, min_bytes: int = 8000):
    try:
        import pymupdf
    except ImportError:
        return {}
    doc, out = pymupdf.open(pdf), {}
    for pg, page in enumerate(doc, 1):
        for img in page.get_images(full=True):
            try:
                data = doc.extract_image(img[0])["image"]
            except Exception:
                continue
            if len(data) >= min_bytes:
                out.setdefault(hashlib.sha1(data).hexdigest(), (pg, len(data)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--ngram", type=int, default=5)
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    papers = {Path(p).name: number_rows(p) for p in a.pdf}
    md = ["# cross_paper_check", "", f"- PDFs {len(papers)}, number rows {sum(map(len, papers.values()))}", ""]
    if len(papers) >= 2:
        groups = shared_ngrams(papers, a.ngram)
        md += [f"## Number runs (>= {a.ngram} decimals) shared between papers: {len(groups)}", ""]
        for key, gs in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:80]:
            longest = max(gs, key=len)
            md.append(f"- {len(gs)} shared {a.ngram}-grams, e.g. `{' '.join(longest)}`")
            for nm, (pg, line) in key:
                md.append(f"  - {nm} p{pg}: {line}")
        md.append("")
        if not a.no_images:
            owners = defaultdict(list)
            for p in a.pdf:
                for h, (pg, size) in image_hashes(p).items():
                    owners[h].append((Path(p).name, pg, size))
            dup = {h: v for h, v in owners.items() if 2 <= len({x[0] for x in v}) <= max(2, len(a.pdf) // 3)}
            md += [f"## Byte-identical images in more than one paper: {len(dup)}", ""]
            md += ["- " + "; ".join(f"{n} p{pg} ({size // 1024} KB)" for n, pg, size in v) for v in dup.values()]
            md.append("")
    md += ["## Offset-derived rows inside one paper", ""]
    for nm, rows in papers.items():
        seen = set()
        for pa, la, pb, lb, why in offset_rows(rows):
            if (la, lb) in seen:
                continue
            seen.add((la, lb))
            md += [f"- {nm}: {why}", f"  - p{pa}: {la}", f"  - p{pb}: {lb}"]
    text = "\n".join(md) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
