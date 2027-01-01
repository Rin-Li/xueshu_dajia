"""Read ruled tables (booktabs, \\hline) from a PDF with cell positions and bold flags. Library for table_check.py.

tables(pdf) -> [Table]. A table is found from its horizontal rules: rules with the same left and right end belong to one
table and give its exact width, which also keeps the text of a neighbouring page column out. Tables without rules,
rotated tables and tables pasted as images are not read. Needs pymupdf.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUM = re.compile(r"^([-+−–]?)(\d{1,3}(?:,\d{3})+|\d+)?(\.\d+)?\s*(%?)$")
TAIL = re.compile(r"[*†‡§¶∗⋆⋄◦•♠♣♦♥↑↓▲▼△▽✓✗]+|(?<=\d)(?:ms|[a-zA-Z×])$")
PM = re.compile(r"^(.*?\d%?)\s*(?:±|\+/-|\\pm|∓)\s*(\d*\.?\d+)%?$")
PAREN = re.compile(r"^(\d*\.?\d+%?)\s*[(\[]\s*([-+−±]?\d*\.?\d+)%?\s*[)\]]$")
CAPTION = re.compile(r"^(Table|TABLE|Tab\.)\s*([A-Z]?\.?\d+(?:\.\d+)?|[IVXL]+)\b")
HEADWORD = re.compile(r"^(methods?|models?|datasets?|tasks?|metrics?|approach|algorithms?|settings?|config\w*|backbone|variants?|benchmarks?)$", re.I)


@dataclass
class Cell:
    text: str
    x0: float
    x1: float
    y: float
    bold: bool = False
    size: float = 0.0
    value: float | None = None
    dec: int = 0
    pm: str = ""

    @property
    def half(self) -> float:
        return 0.5 * 10.0 ** -self.dec


@dataclass
class Table:
    page: int
    caption: str
    header: list            # column headers, one string per numeric column, levels joined with ' / '
    rows: list              # [(label, [Cell or None per column], group index)]
    bbox: tuple = ()
    top: list = field(default_factory=list)      # text of the header rows, as printed


def parse(text: str):
    """(value, decimals, pm) of a numeric cell, else None. '71.2±0.3*' -> (71.2, 1, '0.3')."""
    t, pm = TAIL.sub("", text.replace(" ", "")).strip(), ""
    m = PM.match(t) or PAREN.match(t)
    if m:
        t, pm = m.group(1), m.group(2)
    if t[:1] + t[-1:] in ("()", "[]"):
        t = t[1:-1]
    m = NUM.match(t)
    if not m or not (m.group(2) or m.group(3)):
        return None
    s = (m.group(2) or "0").replace(",", "") + (m.group(3) or "")
    return (-float(s) if m.group(1) in ("-", "−", "–") else float(s)), len(m.group(3) or ".") - 1, pm


def _rows_of_chars(page):
    """Characters grouped into printed lines by the baseline of the largest glyphs, so sub- and superscripts stay in line."""
    lines = []
    for b in page.get_text("rawdict", flags=0)["blocks"]:
        for ln in b.get("lines", []):
            if abs(ln["dir"][0] - 1) > 1e-3:
                continue
            ch = [(c["bbox"][0], c["bbox"][2], c["c"], bool(s["flags"] & 16) or bool(re.search(r"bold|black|heavy|medi\b|cmbx|-bd", s["font"], re.I)), s["size"], c["origin"][1])
                  for s in ln["spans"] for c in s["chars"]]
            if ch:
                big = max(c[4] for c in ch)
                ys = sorted(c[5] for c in ch if c[4] > 0.9 * big)
                lines.append([ys[len(ys) // 2], big, ch])
    lines.sort(key=lambda r: r[0])
    rows = []
    for y, big, ch in lines:
        if rows and y - rows[-1][0] < 0.28 * max(big, rows[-1][1]):
            rows[-1][2].extend(ch)
            rows[-1][1] = max(rows[-1][1], big)
        else:
            rows.append([y, big, list(ch)])
    # a line made only of small glyphs close to a normal line is its sub- or superscript
    out = []
    for r in rows:
        if out and r[1] < 0.8 * out[-1][1] and r[0] - out[-1][0] < 0.5 * out[-1][1]:
            out[-1][2].extend(r[2])
        elif out and out[-1][1] < 0.8 * r[1] and r[0] - out[-1][0] < 0.5 * r[1]:
            out[-1] = [r[0], r[1], out[-1][2] + r[2]]
        else:
            out.append(r)
    return out


def _cells(chars, y, x0, x1):
    """Split the characters of one line that lie in [x0, x1] into cells."""
    ch = sorted(c for c in chars if c[0] >= x0 - 3 and c[1] <= x1 + 3)
    words, cur = [], []
    for c in ch:
        if c[2].isspace() or c[2] == "\xa0":
            if cur:
                words.append(cur)
            cur = []
            continue
        if cur and c[0] - cur[-1][1] > 0.18 * max(c[4], cur[-1][4]):
            words.append(cur)
            cur = []
        cur.append(c)
    if cur:
        words.append(cur)
    cells = []
    for w in words:
        t = "".join(c[2] for c in w)
        c = Cell(t, w[0][0], w[-1][1], y, sum(k[3] for k in w) * 2 > len(w), max(k[4] for k in w))
        p = cells[-1] if cells else None
        if p is not None:
            gap, joined = c.x0 - p.x1, p.text + " " + c.text
            glue = re.search(r"(±|\+/-|∓)$", p.text) or re.match(r"^(±|\+/-|∓)", c.text) or (c.text[0] in "([" and gap < 0.6 * c.size and parse(joined) and parse(p.text))
            words_ = parse(p.text) is None and parse(c.text) is None
            unit = parse(p.text) and re.fullmatch(r"(ms|[a-zA-Z%×]|[*†‡§¶∗⋆↑↓]+)", c.text) and gap < 0.45 * c.size
            if (glue and gap < 1.2 * c.size) or (words_ and gap < 0.75 * max(c.size, p.size)) or unit:
                p.text, p.x1, p.bold, p.size = joined, c.x1, p.bold if parse(p.text) else (p.bold and c.bold), max(p.size, c.size)
                continue
        cells.append(c)
    for c in cells:
        v = parse(c.text)
        if v:
            c.value, c.dec, c.pm = v
    return cells


def _rules(page):
    """Horizontal rules as (y, x0, x1), collinear pieces joined."""
    seg = []
    for d in page.get_cdrawings():
        for it in d["items"]:
            if it[0] == "l":
                (ax, ay), (bx, by) = it[1], it[2]
                if abs(ay - by) < 0.6 and abs(ax - bx) > 8:
                    seg.append(((ay + by) / 2, min(ax, bx), max(ax, bx)))
            elif it[0] == "re":
                x0, y0, x1, y1 = it[1]
                if abs(y1 - y0) < 2.0 and x1 - x0 > 8:
                    seg.append(((y0 + y1) / 2, x0, x1))
    seg.sort(key=lambda s: (round(s[0], 0), s[1]))
    out = []
    for y, a, b in seg:
        if out and abs(out[-1][0] - y) < 0.8 and a - out[-1][2] < 1.5:
            out[-1] = (out[-1][0], out[-1][1], max(out[-1][2], b))
        else:
            out.append((y, a, b))
    return sorted(out)


def _segments(chars):
    """(x0, x1, text) of the pieces of a line that are separated by wide gaps."""
    out = []
    for c in sorted(chars):
        if c[2].isspace():
            continue
        gap = c[0] - out[-1][1] if out else 1e9
        if gap > 1.5 * c[4]:
            out.append([c[0], c[1], c[2]])
        else:
            out[-1][1] = max(out[-1][1], c[1])
            out[-1][2] += (" " if gap > 0.18 * c[4] else "") + c[2]
    return out


def _regions(rules, lines):
    """[(y_top, y_bottom, x0, x1, inner rule ys, partial rules)] from rules that share both ends."""
    regs, used = [], set()
    for i, (y, a, b) in enumerate(rules):
        if i in used or b - a < 60:
            continue
        same = [j for j in range(i, len(rules)) if j not in used and abs(rules[j][1] - a) < 3 and abs(rules[j][2] - b) < 3]
        ys = [rules[i][0]]
        mine = [i]
        for j in same[1:]:
            text = [s for ln in lines if ys[-1] < ln[0] < rules[j][0] for s in _segments(ln[2]) if s[0] < b and s[1] > a]
            if any(CAPTION.match(s[2]) for s in text):
                break
            prose = [s for s in text if len(s[2]) > 60 and sum(ch.isdigit() for ch in s[2]) < 0.08 * len(s[2])]
            if len(prose) >= 3:
                break
            ys.append(rules[j][0])
            mine.append(j)
        used.update(mine)
        if len(ys) >= 2 and ys[-1] - ys[0] > 15:
            part = [(y2, a2, b2) for y2, a2, b2 in rules if ys[0] < y2 < ys[-1] and a2 > a - 3 and b2 < b + 3 and b2 - a2 < 0.97 * (b - a)]
            regs.append((ys[0], ys[-1], a, b, ys[1:-1], part))
    # rules under column groups also share their ends; keep only the widest region of each place
    keep = []
    for r in sorted(regs, key=lambda r: (r[2] - r[3], r[0])):
        if not any(min(r[3], k[3]) - max(r[2], k[2]) > 0.8 * (r[3] - r[2]) and min(r[1], k[1]) - max(r[0], k[0]) > 0.2 * (r[1] - r[0]) for k in keep):
            keep.append(r)
    return sorted(keep)


def _columns(rows):
    """Clusters of x-ranges of numeric cells: [(x0, x1)]. Numbers inside row labels ("ResNet 50") are left out."""
    cols = []
    for r in sorted(rows, key=lambda r: -sum(c.value is not None for c in r)):
        for c in r:
            if c.value is None:
                continue
            hit = [k for k in cols if min(k[1], c.x1) - max(k[0], c.x0) > 0.3 * min(k[1] - k[0], c.x1 - c.x0)]
            if not hit:
                cols.append([c.x0, c.x1])
            elif len(hit) == 1:
                hit[0][0], hit[0][1] = min(hit[0][0], c.x0), max(hit[0][1], c.x1)
    cols.sort()
    use = [sum(any(c.value is not None and min(k[1], c.x1) - max(k[0], c.x0) > 0 for c in r) for r in rows) for k in cols]
    full = max(use, default=0)
    while cols and use[0] < 0.5 * full:
        cols.pop(0)
        use.pop(0)
    return [tuple(c) for c in cols]


def _header(head_rows, cols, partial, x0):
    """One header string per column; levels from top to bottom joined with ' / '."""
    out = []
    first = cols[0][0] if cols else 0
    for a, b in cols:
        mid, lev = (a + b) / 2, []
        for y, cells in head_rows:
            cs = [c for c in cells if c.x1 > x0]
            direct = [c for c in cs if min(c.x1, b + 2) - max(c.x0, a - 2) > 0]
            span = next(((p0, p1) for py, p0, p1 in partial if 0 < py - y < 9 and p0 - 2 <= mid <= p1 + 2), None)
            if span:       # text centred over a \cmidrule
                direct = [c for c in cs if span[0] - 4 <= (c.x0 + c.x1) / 2 <= span[1] + 4] or direct
            elif not direct and cs:
                near = min(cs, key=lambda c: abs((c.x0 + c.x1) / 2 - mid))
                if near.x1 > first - 5:
                    direct = [near]
            if direct:
                txt = " ".join(c.text for c in direct)
                w = re.findall(r"[^\s↑↓]+[↑↓]*", txt)
                over = [i for i, (p, q) in enumerate(cols) if len(direct) == 1 and min(q, direct[0].x1) - max(p, direct[0].x0) > 0.3 * (q - p)]
                if not span and len(over) == len(w) > 1 and cols.index((a, b)) in over:      # "Precision↑Recall↑" printed without a gap
                    txt = w[over.index(cols.index((a, b)))]
                lev.append(txt)
        out.append(" / ".join(dict.fromkeys(lev)))
    return out


def page_tables(page, number):
    lines = _rows_of_chars(page)
    if sum(len(re.findall(r"\d", "".join(c[2] for c in ln[2]))) > 5 for ln in lines) < 3:
        return []
    out, parts = [], []
    for top, bottom, x0, x1, inner, partial in _regions(_rules(page), lines):
        body = [(ln[0], _cells(ln[2], ln[0], x0, x1)) for ln in lines if top - 1 < ln[0] < bottom + 1]
        body = [(y, c) for y, c in body if c]
        # "Method ..." again below a rule starts a new table stacked in the same frame
        cut = [i for i, (y, c) in enumerate(body) if i > 2 and HEADWORD.match(c[0].text) and any(body[i - 1][0] < r < y for r in inner) and any(y < r for r in inner)]
        for a, b in zip([0] + cut, cut + [len(body)]):
            ys = (top if a == 0 else max(r for r in inner if r < body[a][0]), bottom if b == len(body) else max(r for r in inner if r < body[b][0]))
            parts.append((*ys, x0, x1, [r for r in inner if ys[0] < r < ys[1]], partial, body[a:b]))
    for top, bottom, x0, x1, inner, partial, body in parts:
        numeric = [sum(k.value is not None for k in c) for _, c in body]
        start = next((i for i, n in enumerate(numeric) if n >= 1 and any(r > top + 2 and r < body[i][0] for r in inner + [p[0] for p in partial])), None)
        # the header ends at the first rule below the first line when there is one, else at the first numeric row
        if start is None:
            start = next((i for i, n in enumerate(numeric) if n >= 2), None)
        if start is None:
            continue
        fixed = [r for r in inner if r > top + 2]
        if fixed:
            k = next((i for i, (y, _) in enumerate(body) if y > fixed[0]), None)
            if k is not None and k > 0 and any(n >= 1 for n in numeric[k:]):
                start = k
        data = body[start:]
        cols = _columns([c for _, c in data])
        if len(cols) < 2 or sum(n >= 2 for n in numeric[start:]) < 2:
            continue
        rows, group, last_y = [], 0, None
        marks = sorted(inner + [p[0] for p in partial])
        steps = sorted(b[0] - a[0] for a, b in zip(data, data[1:]))
        pitch = steps[len(steps) // 2] if steps else 0
        for y, cells in data:
            if last_y is not None and (any(last_y < r < y for r in marks) or y - last_y > 1.45 * pitch or not any(c.value is not None for c in cells)):
                group += 1
            last_y = y
            row = [None] * len(cols)
            for c in cells:
                if c.value is None:
                    continue
                k = max(range(len(cols)), key=lambda i: min(cols[i][1], c.x1) - max(cols[i][0], c.x0))
                if row[k] is None and c.x1 > cols[0][0] - 1:
                    row[k] = c
            label = " ".join(c.text for c in cells if c.x1 <= cols[0][0] + 1 or (c.value is None and c.x0 < cols[0][0])) or " ".join(c.text for c in cells if c.value is None)
            rows.append((label, row, group))
        # a label printed on its own line (multi-row cell, group title) belongs to the next lines
        full, pending = [], ""
        for label, row, g in rows:
            if all(c is None for c in row):
                pending = label
                full.append((label, row, g))
                continue
            full.append(((pending + " " if pending and not label else "") + label, row, g))
        rows = [r for r in full if any(c is not None for c in r[1])]
        cap = _caption(lines, top, bottom, x0, x1)
        head = body[:start]
        out.append(Table(number, cap, _header(head, cols, partial, x0), rows, (x0, top, x1, bottom), [" | ".join(c.text for c in cs) for _, cs in head]))
    return out


def _caption(lines, top, bottom, x0, x1):
    best = ("", 1e9)
    for ln in lines:
        d = top - ln[0] if ln[0] < top else ln[0] - bottom if ln[0] > bottom else 1e9
        if d > 160:
            continue
        for a in (x0 - 60, None):
            ch = sorted(c for c in ln[2] if a is None or (c[0] >= a and c[1] <= x1 + 60))
            t, prev = "", None
            for c in ch:
                t += (" " if prev is not None and c[0] - prev > 0.18 * c[4] and not t.endswith(" ") else "") + c[2]
                prev = c[1]
            if CAPTION.match(t.strip()) and d < best[1]:
                best = (" ".join(t.split())[:160], d)
                break
    return best[0]


def tables(pdf: str, pages=None):
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)
    doc, out = pymupdf.open(pdf), []
    for i, page in enumerate(doc, 1):
        if pages and i not in pages:
            continue
        out += page_tables(page, i)
    return out


if __name__ == "__main__":
    import sys
    for t in tables(sys.argv[1], {int(p) for p in sys.argv[2:]}):
        print(f"\n== p{t.page} {t.caption}\n   head: {t.top}\n   cols: {t.header}")
        for lab, row, g in t.rows:
            print(f"   [{g}] {lab[:38]:38s} " + " ".join(f"{(c.text + ('*' if c.bold else '')) if c else '·':>10s}" for c in row))
