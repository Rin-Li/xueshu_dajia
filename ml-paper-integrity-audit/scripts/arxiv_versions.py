#!/usr/bin/env python3
"""Download all arXiv versions of a paper and diff the numbers between consecutive versions.

Usage: arxiv_versions.py <arxiv_id> <outdir>
Writes: versions/vN.pdf, versions/vN.txt, version_diff.md
"""
from __future__ import annotations

import argparse
import difflib
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

UA = {"User-Agent": "ml-paper-integrity-audit/1.0"}
NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?%?")


def get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()


def numeric_lines(text: str) -> list[str]:
    """Sentences/lines that contain at least one decimal number or percentage, normalised for diffing."""
    text = re.sub(r"-\n", "", text)
    units = re.split(r"(?<=[.!?])\s+|\n", text)
    keep = []
    for u in units:
        u = " ".join(u.split())
        if re.match(r"arXiv:\d{4}\.\d+v\d+", u) or re.search(r"arXiv(?: preprint)?(?: arXiv)?:\s?\d{4}\.\d{4,5}|abs/\d{4}\.\d{4,5}|doi\.org", u):
            continue  # page header / reference entries
        if len(u) > 4 and re.search(r"\d+\.\d+|\d+%", u):
            keep.append(u)
    return keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arxiv_id")
    ap.add_argument("outdir")
    a = ap.parse_args()
    aid = re.sub(r"v\d+$", "", a.arxiv_id)
    out = Path(a.outdir)
    vd = out / "versions"
    vd.mkdir(parents=True, exist_ok=True)

    abs_html = get(f"https://arxiv.org/abs/{aid}").decode("utf-8", "replace")
    vers = sorted({int(v) for v in re.findall(rf"/abs/{re.escape(aid)}v(\d+)", abs_html)} | {1})
    dates = dict(re.findall(r"\[v(\d+)\](?:</strong>)?\s*([^<(]+?)\s*\(", abs_html))
    print(f"{aid}: versions {vers}")
    texts = {}
    for v in vers:
        pdf = vd / f"v{v}.pdf"
        if not pdf.exists():
            data = get(f"https://arxiv.org/pdf/{aid}v{v}")
            if not data.startswith(b"%PDF"):
                print(f"v{v}: not a PDF, skipped")
                continue
            pdf.write_bytes(data)
            time.sleep(3)
        if shutil.which("pdftotext"):
            t = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True).stdout.decode("utf-8", "replace")
            (vd / f"v{v}.txt").write_text(t, encoding="utf-8")
            texts[v] = t

    md = [f"# arXiv version diff: {aid}", "", "| version | date |", "|---|---|"]
    md += [f"| v{v} | {dates.get(str(v), '').strip()} |" for v in vers]
    if len(texts) < 2:
        md += ["", "Only one version available — nothing to diff."]
    for v0, v1 in zip(sorted(texts), sorted(texts)[1:]):
        a0, a1 = numeric_lines(texts[v0]), numeric_lines(texts[v1])
        s0, s1 = set(a0), set(a1)
        removed = [l for l in a0 if l not in s1]
        added = [l for l in a1 if l not in s0]
        md += ["", f"## v{v0} → v{v1}", f"- numeric sentences: {len(a0)} → {len(a1)}; removed {len(removed)}, added {len(added)}", ""]
        # pair changed sentences by similarity so value changes are visible side by side
        used = set()
        pairs = []
        for r in removed:
            best, score = None, 0.0
            for i, ad in enumerate(added):
                if i in used:
                    continue
                sc = difflib.SequenceMatcher(None, r, ad).ratio()
                if sc > score:
                    best, score = i, sc
            if best is not None and score > 0.75:
                used.add(best)
                n0, n1 = NUM.findall(r), NUM.findall(added[best])
                if n0 != n1:
                    pairs.append((r, added[best], [(x, y) for x, y in zip(n0, n1) if x != y]))
        md.append(f"### Changed numbers in matching sentences ({len(pairs)})")
        for r, ad, ch in pairs[:200]:
            md += [f"- **{', '.join(f'{x}→{y}' for x, y in ch) or 'count changed'}**", f"  - v{v0}: {r[:300]}", f"  - v{v1}: {ad[:300]}"]
        md.append(f"\n### Only in v{v0} (first 40)")
        md += [f"- {r[:250]}" for r in removed if r not in {p[0] for p in pairs}][:40]
        md.append(f"\n### Only in v{v1} (first 40)")
        md += [f"- {ad[:250]}" for i, ad in enumerate(added) if i not in used][:40]
    (out / "version_diff.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
