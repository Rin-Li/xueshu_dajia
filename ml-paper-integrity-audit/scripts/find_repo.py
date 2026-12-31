#!/usr/bin/env python3
"""Find candidate code repositories for a paper.

Sources: links.json from paper_prep.py, the arXiv abstract comment, GitHub repository search by title.
Usage: find_repo.py <outdir> --title "Paper title" [--arxiv ID]
Writes: repos.json (candidates, most likely first). Only metadata is fetched; nothing is cloned.
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.parse
import urllib.request
import time
import xml.etree.ElementTree as ET
from pathlib import Path

UA = {"User-Agent": "ml-paper-integrity-audit/1.0"}
CODE_HOSTS = ("github.com/", "gitlab.com/", "anonymous.4open.science/", "bitbucket.org/")
THIRD_PARTY_HINT = re.compile(r"github\.com/(pytorch|huggingface|openai|google|facebookresearch|microsoft|nvidia|tensorflow|"
                              r"keras-team|vllm-project|deepmind|google-deepmind|meta-llama|EleutherAI|allenai)/", re.I)


LIST_REPO = re.compile(r"awesome|paper(s|hub|-?list)|survey|daily|arxiv|reading|collection|-list\b|_list\b|ECCV-20|CVPR-20|ICLR-20", re.I)


def get(url: str, timeout: int = 20) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--title", required=True)
    ap.add_argument("--arxiv", default="")
    a = ap.parse_args()
    out = Path(a.outdir)
    cands: dict[str, dict] = {}

    lj = out / "links.json"
    if lj.exists():
        for l in json.loads(lj.read_text()):
            if any(h in l["url"].lower() for h in CODE_HOSTS):
                third = bool(THIRD_PARTY_HINT.search(l["url"]))
                early = (l.get("page") or 99) <= 2   # official code links usually sit in the abstract/first-page footnote
                cands[l["url"]] = {"url": "https://" + l["url"], "source": f"pdf p{l['page']}",
                                   "note": "likely third-party dependency" if third else ("first-page link" if early else ""),
                                   "score": 1 if third else (4 if early else 3)}

    arx = a.arxiv
    if not arx and (out / "meta.json").exists():
        arx = json.loads((out / "meta.json").read_text()).get("arxiv", "")
    if arx:
        try:
            x = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={arx}"))
            ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
            e = x.find("a:entry", ns)
            c = e.find("x:comment", ns) if e is not None else None
            if c is not None and c.text:
                for m in re.finditer(r"(github\.com/[\w.-]+/[\w.-]+|anonymous\.4open\.science/r/[\w.-]+)", c.text):
                    u = m.group(1).rstrip(".,;)")
                    cands.setdefault(u, {"url": "https://" + u, "source": "arXiv comment", "note": "", "score": 4})
        except Exception as ex:  # network optional
            print("arXiv lookup failed:", ex)

    res = {}
    q = urllib.parse.quote(f'"{a.title[:120]}" in:name,description,readme')
    for attempt in range(3):
        try:
            res = json.loads(get(f"https://api.github.com/search/repositories?q={q}&per_page=8"))
            break
        except Exception as ex:  # unauthenticated search: 10 requests/min
            print(f"GitHub search attempt {attempt+1} failed: {ex}; waiting 65s")
            time.sleep(65)
    try:
        tnorm = norm(a.title)[:40]
        for r in res.get("items", []):
            u = r["html_url"].replace("https://", "")
            hit = tnorm in norm((r.get("description") or "") + r["name"])
            if not hit and LIST_REPO.search(r["full_name"]):
                continue  # paper lists / surveys / daily-arxiv digests, not code
            cands.setdefault(u, {"url": r["html_url"], "source": "GitHub search",
                                 "note": f"★{r['stargazers_count']} pushed {r['pushed_at'][:10]}" + (" title-match" if hit else ""),
                                 "score": 2 + hit})
    except Exception as ex:
        print("GitHub search failed (rate limit is 10/min unauthenticated):", ex)

    ranked = sorted(cands.values(), key=lambda d: -d["score"])
    (out / "repos.json").write_text(json.dumps(ranked, indent=1), encoding="utf-8")
    if not ranked:
        print("No repository candidates found -> record 'code not released' in the report.")
    for d in ranked:
        print(f"[{d['score']}] {d['url']}  ({d['source']}) {d['note']}")


if __name__ == "__main__":
    main()
