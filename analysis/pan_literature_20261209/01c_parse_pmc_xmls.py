"""Parse downloaded PMC XMLs to list embedded tables and supplementary file links, and download Gavish 3CA MP_list.RDS.gz."""
from pathlib import Path
import xml.etree.ElementTree as ET
import urllib.request, re

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")

# 1. Fetch Gavish 2023 3CA MP_list.RDS.gz from tiroshlab/3ca
mp_dest = OA / "Gavish_2023_3CA_MP_list.RDS.gz"
if not mp_dest.exists():
    url = "https://raw.githubusercontent.com/tiroshlab/3ca/main/ITH_hallmarks/MPs_distribution/MP_list.RDS.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=30).read()
    mp_dest.write_bytes(data)
    print(f"[OK] Gavish 3CA MP_list.RDS.gz: {len(data):,} B")

# 2. Inspect every downloaded PMC XML for <table-wrap> and <supplementary-material>
XLINK = "{http://www.w3.org/1999/xlink}href"
summary = []
for xp in sorted(OA.glob("*.xml")):
    if xp.stat().st_size < 10000:
        print(f"[SMALL XML] {xp.name} ({xp.stat().st_size} B)")
        continue
    try:
        root = ET.parse(xp).getroot()
    except Exception as e:
        print(f"[PARSE ERR] {xp.name}: {e}")
        continue
    title_el = root.find(".//article-title")
    title = "".join(title_el.itertext()).strip()[:90] if title_el is not None else "?"
    pmcid = re.search(r"(PMC\d+)", xp.name).group(1)
    tables = root.findall(".//table-wrap")
    supps = root.findall(".//supplementary-material")
    media = root.findall(".//media")
    print(f"\n=== {xp.name} | {title} ===")
    print(f"  Inline tables: {len(tables)} | supplementary-material: {len(supps)} | media: {len(media)}")
    for t in tables[:6]:
        lbl = "".join((t.find("label").itertext() if t.find("label") is not None else []))
        cap = "".join((t.find("caption").itertext() if t.find("caption") is not None else [])).strip().replace("\n", " ")[:120]
        print(f"    [TAB] {lbl}: {cap}")
    seen = set()
    for s in supps + media:
        href = s.attrib.get(XLINK, "")
        for m in s.findall(".//media"):
            if m.attrib.get(XLINK):
                href = m.attrib.get(XLINK)
        if not href or href in seen:
            continue
        seen.add(href)
        lbl = "".join((s.find("label").itertext() if s.find("label") is not None else [])).strip()
        cap = "".join((s.find("caption").itertext() if s.find("caption") is not None else [])).strip().replace("\n", " ")[:110]
        print(f"    [SUPP] href={href} | {lbl}: {cap}")
        summary.append((xp.name, pmcid, href, lbl, cap))

import pandas as pd
pd.DataFrame(summary, columns=["xml", "pmcid", "href", "label", "caption"]).to_csv(
    OA / "PMC_SUPPLEMENTARY_INDEX.tsv", sep="\t", index=False
)
print(f"\nTotal supplementary hrefs indexed: {len(summary)}")
