"""Read .xlsx rows with the standard library only (no formulas evaluated). rows(path, sheet=1) -> list[list[str]]."""
import zipfile, xml.etree.ElementTree as ET
NS="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
def col_idx(ref):
    s=''.join(ch for ch in ref if ch.isalpha()); n=0
    for ch in s: n=n*26+ord(ch)-64
    return n-1
def rows(path, sheet=1):
    z=zipfile.ZipFile(path); shared=[]
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(NS+"si"):
            shared.append("".join(t.text or "" for t in si.iter(NS+"t")))
    out=[]
    for r in ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml")).iter(NS+"row"):
        vals={}
        for c in r.iter(NS+"c"):
            v=c.find(NS+"v"); t=c.get("t"); i=col_idx(c.get("r"))
            if t=="inlineStr": vals[i]="".join(x.text or "" for x in c.iter(NS+"t"))
            elif v is not None: vals[i]=shared[int(v.text)] if t=="s" else v.text
        if vals: out.append([vals.get(i,"") for i in range(max(vals)+1)])
    return out
def sheets(path):
    return sorted(n for n in zipfile.ZipFile(path).namelist() if n.startswith("xl/worksheets/sheet"))
