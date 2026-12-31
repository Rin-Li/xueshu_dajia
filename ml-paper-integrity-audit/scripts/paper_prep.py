#!/usr/bin/env python3
"""Extract text, pages, references and code/data links from a paper PDF.

Usage: paper_prep.py <pdf> <outdir> [--arxiv ID]
Writes: text.txt, pages/NNN.txt, references.txt, links.json, meta.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LINK_RE = re.compile(
    r"(?:https?://)?(?:www\.)?"
    r"(github\.com/[\w.-]+/[\w.-]+|gitlab\.com/[\w.-]+/[\w.-]+|huggingface\.co/(?:datasets/|spaces/)?[\w.-]+/[\w.-]+"
    r"|anonymous\.4open\.science/r/[\w.-]+|zenodo\.org/records?/\d+|bitbucket\.org/[\w.-]+/[\w.-]+"
    r"|[\w-]+\.github\.io/[\w./-]*)",
    re.I,
)


def pdf_text(pdf: Path) -> str:
    if not shutil.which("pdftotext"):
        sys.exit("pdftotext (poppler) is required: brew install poppler")
    # default (non -layout) mode: -layout drops glyphs on some LaTeX fonts
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True, check=True)
    return out.stdout.decode("utf-8", "replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("outdir")
    ap.add_argument("--arxiv", default="")
    a = ap.parse_args()
    pdf, out = Path(a.pdf), Path(a.outdir)
    (out / "pages").mkdir(parents=True, exist_ok=True)

    text = pdf_text(pdf)
    (out / "text.txt").write_text(text, encoding="utf-8")
    pages = text.split("\f")
    for i, p in enumerate(pages, 1):
        if p.strip():
            (out / "pages" / f"{i:03d}.txt").write_text(p, encoding="utf-8")

    # references: from the last "References" heading to the first appendix-like heading after it
    m = None
    for m in re.finditer(r"\n\s*R\s?EFERENCES\s*\n|\n\s*References\s*\n|\n\s*Bibliography\s*\n", text):
        pass
    refs = ""
    if m:
        tail = text[m.end():]
        stop = re.search(r"\n\s*(?:A\s+[A-Z][A-Za-z ]{3,}|Appendix|APPENDIX|Supplementary Material)\s*\n", tail)
        refs = tail[: stop.start()] if stop else tail
    (out / "references.txt").write_text(refs, encoding="utf-8")

    # links: join hyphen/line breaks inside URLs first
    # only re-join URLs broken right after "/" or "-"; never glue the next line's footnote/"https"
    joined = re.sub(r"(?<=[/-])\n(?=[\w./-])", "", text)
    links = {}
    for mm in LINK_RE.finditer(joined):
        url = re.sub(r"(\d+)?(https?)?$", "", mm.group(1).rstrip(".,;:)]}")) if re.search(r"\d*https?$", mm.group(1)) else mm.group(1).rstrip(".,;:)]}")
        page = text[: text.find(mm.group(0)[:20])].count("\f") + 1 if mm.group(0)[:20] in text else None
        links.setdefault(url, page)
    arx = a.arxiv or (re.search(r"arXiv:(\d{4}\.\d{4,5})(v\d+)?", text) or [None, ""])[1] or ""
    (out / "links.json").write_text(json.dumps([{"url": k, "page": v} for k, v in links.items()], indent=1), encoding="utf-8")
    meta = {"pdf": str(pdf), "arxiv": arx, "n_pages": len([p for p in pages if p.strip()]),
            "n_chars": len(text), "n_links": len(links), "refs_chars": len(refs)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    for k, v in links.items():
        print(f"  link p{v}: {k}")


if __name__ == "__main__":
    main()
