"""Fetch primary OA supplementary files via Springer/Nature/BMC static CDN, GitHub official repos,
and extract verbatim inline tables/gene lists from verified PMC XMLs.
"""
from pathlib import Path
import urllib.request, urllib.parse, hashlib, json, re, xml.etree.ElementTree as ET

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
SUPP = OA / "suppl_tables"
SUPP.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Academic Research; mailto:minhao.liu@ttu.edu)"}

def fetch_bin(url, dest, label):
    if dest.exists() and dest.stat().st_size > 200:
        print(f"[SKIP] {label}: {dest.stat().st_size:,} B", flush=True)
        return True
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        data = urllib.request.urlopen(req, timeout=45).read()
        if len(data) < 200 or data[:40].lstrip().startswith((b"<!DOCTYPE", b"<html")):
            print(f"[HTML/EMPTY] {label} ({len(data)} B) from {url}", flush=True)
            return False
        dest.write_bytes(data)
        print(f"[OK] {label}: {len(data):,} B sha256={hashlib.sha256(data).hexdigest()[:12]}", flush=True)
        return True
    except Exception as e:
        print(f"[FAIL] {label}: {e}", flush=True)
        return False

# 1. Direct publisher OA static files (Springer Nature / BMC / JITC) & official GitHubs
DIRECT = [
    # Chakravarthy et al., Nature Communications 2018 (C-ECM / TGF-beta CAF signature)
    ("Chakravarthy_2018_MOESM3.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-018-06654-8/MediaObjects/41467_2018_6654_MOESM3_ESM.xlsx"),
    ("Chakravarthy_2018_MOESM4.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-018-06654-8/MediaObjects/41467_2018_6654_MOESM4_ESM.xlsx"),
    # Danaher et al., JITC 2017 (NanoString TIL markers)
    ("Danaher_2017_MOESM1.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1186%2Fs40425-017-0215-8/MediaObjects/40425_2017_215_MOESM1_ESM.xlsx"),
    ("Danaher_2017_MOESM4.csv",
     "https://static-content.springer.com/esm/art%3A10.1186%2Fs40425-017-0215-8/MediaObjects/40425_2017_215_MOESM4_ESM.csv"),
    # Senbabaoglu et al., Genome Biology 2016 (Pan-cancer immune cell signatures)
    ("Senbabaoglu_2016_MOESM2.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1186%2Fs13059-016-1092-z/MediaObjects/13059_2016_1092_MOESM2_ESM.xlsx"),
    ("Senbabaoglu_2016_MOESM3.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1186%2Fs13059-016-1092-z/MediaObjects/13059_2016_1092_MOESM3_ESM.xlsx"),
    # Chu et al., Nature Medicine 2023 (Pan-cancer T cell atlas + Tstr!)
    ("Chu_2023_NatMed_MOESM3.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-023-02371-y/MediaObjects/41591_2023_2371_MOESM3_ESM.xlsx"),
    ("Chu_2023_NatMed_MOESM4.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-023-02371-y/MediaObjects/41591_2023_2371_MOESM4_ESM.xlsx"),
    # Cabrita et al., Nature 2020 (TLS melanoma)
    ("Cabrita_2020_MOESM2.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-019-1914-8/MediaObjects/41586_2019_1914_MOESM2_ESM.xlsx"),
    ("Cabrita_2020_MOESM3.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-019-1914-8/MediaObjects/41586_2019_1914_MOESM3_ESM.xlsx"),
    # Maier et al., Nature 2020 (mregDC)
    ("Maier_2020_MOESM3.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-2134-y/MediaObjects/41586_2020_2134_MOESM3_ESM.xlsx"),
    ("Maier_2020_MOESM4.xlsx",
     "https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-020-2134-y/MediaObjects/41586_2020_2134_MOESM4_ESM.xlsx"),
    # IOBR curated signature_collection.rda (GitHub open source, for cross-verification against primary sources!)
    ("IOBR_signature_collection.rda",
     "https://raw.githubusercontent.com/IOBR/IOBR/master/data/signature_collection.rda"),
    ("IOBR_sig_group.rda",
     "https://raw.githubusercontent.com/IOBR/IOBR/master/data/sig_group.rda"),
    # Salcher 2022 LUCA official GitHub (check master branch for TRN / TAN signatures)
    ("Salcher_LUCA_master_tree.json",
     "https://api.github.com/repos/icbi-lab/luca/git/trees/master?recursive=1"),
]

for fname, url in DIRECT:
    fetch_bin(url, SUPP / fname, fname)

# 2. Extract inline tables & explicit signature gene lists from verified PMC XMLs!
print("\n=== EXTRACTING INLINE TEXT / TABLES FROM VERIFIED PMC XMLs ===")

# A. Danaher 2017 Table 1 & Table 2 (verbatim XML)
dan_xml = ET.parse(OA / "verified_Danaher_2017_JITC_PMC5319024.xml").getroot()
for tw in dan_xml.findall(".//table-wrap"):
    lbl = "".join((tw.find("label").itertext() if tw.find("label") is not None else []))
    cap = "".join((tw.find("caption").itertext() if tw.find("caption") is not None else [])).strip().replace("\n", " ")[:120]
    print(f"\n[Danaher 2017 {lbl}] {cap}")
    for tr in tw.findall(".//tr"):
        cells = ["".join(td.itertext()).strip().replace("\n", " ") for td in tr.findall("./*")]
        if any(cells):
            print("  |", " | ".join(cells))

# B. Zhang 2022 NETs JITC (PMC9189842) - find the 19-gene & 69-gene NETs mentions in full text!
z_txt = "".join(ET.parse(OA / "Zhang_2022_NETs_JITC_PMC9189842.xml").getroot().itertext())
print("\n[Zhang 2022 NETs JITC PMC9189842] searching for 19-gene / 69-gene / MPO / ELANE / PADI4:")
for m in re.finditer(r"(19|69)[^.\n]{0,400}(?:gene|NET|signature|score|MPO|ELANE|PADI4)[^.\n]{0,400}\.", z_txt, re.I):
    s = re.sub(r"\s+", " ", m.group(0))
    if len(s) > 40:
        print("  ", s[:350])
# Also search for formula / risk score equation in Zhang 2022
for m in re.finditer(r"NETs?\s*score\s*=\s*[^.\n]{20,600}", z_txt, re.I):
    print("  [FORMULA]", re.sub(r"\s+", " ", m.group(0))[:500])

# C. Salcher 2022 Cancer Cell (PMC9767679) - search for 38-gene TRN / TAN-1..4 signature genes in text!
s_txt = "".join(ET.parse(OA / "Salcher_2022_CancerCell_PMC9767679.xml").getroot().itertext())
print("\n[Salcher 2022 Cancer Cell PMC9767679] searching for TRN / TAN-1..4 / 38:")
for m in re.finditer(r"(?:TRN|TAN-[1-4]|38[- ]gene|18 TAN)[^.\n]{0,450}\.", s_txt):
    s = re.sub(r"\s+", " ", m.group(0))
    if any(k in s for k in ["gene", "signature", "IL1RN", "HLA-", "CCL3", "CXCR", "FCGR3B", "OLR1", "VEGFA", "RPL"]):
        print("  ", s[:320])

# D. Bolli 2026 Cancer Cell (PMC13179570) - search for CCL3 / aged neutrophil signature in text!
b_txt = "".join(ET.parse(OA / "verified_Bolli_2026_CancerCell_PMC13179570.xml").getroot().itertext())
print("\n[Bolli 2026 Cancer Cell PMC13179570] searching for signature genes:")
for m in re.finditer(r"(?:signature|gene set|module)[^.\n]{0,350}(?:CCL3|neutrophil|aged)[^.\n]{0,350}\.", b_txt, re.I):
    s = re.sub(r"\s+", " ", m.group(0))
    print("  ", s[:320])
