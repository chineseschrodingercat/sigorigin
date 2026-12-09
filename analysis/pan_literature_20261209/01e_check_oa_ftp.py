"""1. Check which downloaded supp files are real ZIP/XLSX vs HTML.
2. Parse inline tables from all newly verified XMLs (Danaher, Senbabaoglu, Chakravarthy, Bill, Bolli, Shen, Zhang_NETs, Jiang_TIDE, Salcher).
3. Query official NCBI PMC OA service (oa.fcgi) for direct FTP tar.gz URLs (contains real supplementary xlsx/csv!).
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import urllib.request, zipfile, json, time

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
SUPP = OA / "suppl_tables"

# Check magic bytes of downloaded supp files
print("=== CHECKING SUPP FILE MAGIC BYTES ===")
for f in sorted(SUPP.glob("*.xlsx")):
    head = f.read_bytes()[:4]
    is_zip = (head == b"PK\x03\x04")
    if not is_zip:
        f.unlink()  # remove non-xlsx HTML/error stub
print("Remaining valid xlsx in suppl_tables:", [f.name for f in SUPP.glob("*.xlsx")])

# Inspect newly verified XMLs + Zhang_NETs
XLINK = "{http://www.w3.org/1999/xlink}href"
VERIFIED_XMLS = [
    ("Danaher_2017", "PMC5319024", OA / "verified_Danaher_2017_JITC_PMC5319024.xml"),
    ("Senbabaoglu_2016", "PMC5114739", OA / "verified_Senbabaoglu_2016_GenomeBiol_PMC5114739.xml"),
    ("Chakravarthy_2018", "PMC6224529", OA / "verified_Chakravarthy_2018_NatCommun_PMC6224529.xml"),
    ("Bill_2023", "PMC10755760", OA / "verified_Bill_2023_Science_PMC10755760.xml"),
    ("Bolli_2026", "PMC13179570", OA / "verified_Bolli_2026_CancerCell_PMC13179570.xml"),
    ("Shen_2022_NETs", "PMC9345896", OA / "verified_Shen_2022_NETs_NatCommun_PMC9345896.xml"),
    ("Jiang_2018_TIDE", "PMC6487502", OA / "verified_Jiang_2018_TIDE_NatMed_PMC6487502.xml"),
    ("Zhang_2022_NETs", "PMC9189842", OA / "Zhang_2022_NETs_JITC_PMC9189842.xml"),
    ("Salcher_2022", "PMC9767679", OA / "Salcher_2022_CancerCell_PMC9767679.xml"),
    ("Gungabeesoon_2023", "PMC10132778", OA / "Gungabeesoon_2023_Cell_PMC10132778.xml"),
    ("Chu_2023", "PMC11421770", OA / "Chu_2023_NatMed_Tcell_PMC11421770.xml"),
    ("Elyada_2019", "PMC6727976", OA / "Elyada_2019_CancerDiscov_PMC6727976.xml"),
    ("SadeFeldman_2018", "PMC6641984", OA / "SadeFeldman_2018_Cell_CD8_PMC6641984.xml"),
    ("Maier_2020", "PMC7787191", OA / "Maier_2020_Nature_mregDC_PMC7787191.xml"),
    ("JerbyArnon_2018", "PMC6410377", OA / "JerbyArnon_2018_Cell_PMC6410377.xml"),
    ("Thorsson_2018", "PMC5982584", OA / "Thorsson_2018_Immunity_PMC5982584.xml"),
]

print("\n=== VERIFIED XML TITLES, INLINE TABLES & PMC OA FTP CHECK ===")
oa_ftp_urls = {}
for tag, pmcid, xp in VERIFIED_XMLS:
    if not xp.exists(): continue
    root = ET.parse(xp).getroot()
    t = "".join(root.find(".//article-title").itertext()).strip()[:85] if root.find(".//article-title") is not None else "?"
    tabs = root.findall(".//table-wrap")
    supps = root.findall(".//supplementary-material")
    # Query official PMC OA service
    oa_url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi?id={pmcid}"
    ftp_link = ""
    try:
        oax = ET.fromstring(urllib.request.urlopen(oa_url, timeout=15).read())
        for lk in oax.findall(".//link"):
            if lk.attrib.get("format") == "tgz":
                ftp_link = lk.attrib.get("href", "").replace("ftp://", "https://")
    except Exception:
        pass
    oa_ftp_urls[tag] = (pmcid, ftp_link)
    print(f"  {tag:18s} ({pmcid}) | tabs={len(tabs)} supps={len(supps)} | OA_TGZ={'YES' if ftp_link else 'no '} | {t}")
    # Also check Springer/BMC/Nature static direct links inside XML
    for s in supps:
        for m in [s] + s.findall(".//media"):
            h = m.attrib.get(XLINK, "")
            if h and ("static-content" in h or h.endswith((".xlsx", ".xls", ".csv", ".txt", ".docx"))):
                cap = "".join((s.find("caption").itertext() if s.find("caption") is not None else [])).strip().replace("\n", " ")[:75]
                if tag in ("Danaher_2017", "Senbabaoglu_2016", "Chakravarthy_2018", "Bolli_2026", "Shen_2022_NETs", "Zhang_2022_NETs", "Bill_2023"):
                    print(f"      SUPP: {h} | {cap}")
    time.sleep(0.15)

(OA / "oa_ftp_urls.json").write_text(json.dumps(oa_ftp_urls, indent=2), encoding="utf-8")

# Check IOBR_data_list.json
iobr = json.loads((OA / "IOBR_data_list.json").read_text(encoding="utf-8"))
print("\n=== IOBR GitHub /data files ===")
print([x["name"] for x in iobr])
