"""Resolve exact PMCIDs via NCBI esearch by DOI (zero guesswork!), fetch exact OA XMLs, and download key primary supplementary Excel tables from PMC."""
from pathlib import Path
import urllib.request, urllib.parse, json, time, hashlib, xml.etree.ElementTree as ET
import pandas as pd

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
SUPP = OA / "suppl_tables"
SUPP.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Academic Research; mailto:minhao.liu@ttu.edu)"}

# 1. Resolve exact PMCIDs by verified DOI via NCBI idconv / esearch
DOI_LIST = [
    ("Danaher_2017_JITC", "10.1186/s40425-017-0215-8"),
    ("Senbabaoglu_2016_GenomeBiol", "10.1186/s13059-016-1092-z"),
    ("Chakravarthy_2018_NatCommun", "10.1038/s41467-018-06654-8"),
    ("Cabrita_2020_Nature_TLS", "10.1038/s41586-019-1914-8"),
    ("Meylan_2022_Immunity_TLS", "10.1016/j.immuni.2022.02.001"),
    ("Bill_2023_Science", "10.1126/science.ade2292"),
    ("Bindea_2013_Immunity", "10.1016/j.immuni.2013.10.003"),
    ("Wu_2024_Cell_Neutrophil", "10.1016/j.cell.2024.02.005"),
    ("Zheng_2021_Science_Tcell", "10.1126/science.abe6474"),
    ("Cheng_2021_Cell_Myeloid", "10.1016/j.cell.2021.01.010"),
    ("Kieffer_2020_CancerDiscov", "10.1158/2159-8290.CD-19-1384"),
    ("Marteau_2026_CancerCell", "10.1016/j.ccell.2025.12.003"),
    ("Bolli_2026_CancerCell", "10.1016/j.ccell.2026.01.006"),
    ("Shen_2022_NETs_NatCommun", "10.1038/s41467-022-32227-x"),
    ("Shen_2022_NETs_alt", "10.1038/s41467-022-34315-4"),
    ("Zeng_2021_IOBR", "10.3389/fimmu.2021.687975"),
    ("Jiang_2018_TIDE_NatMed", "10.1038/s41591-018-0136-1"),
]

resolved = []
for label, doi in DOI_LIST:
    url = f"https://www.ncbi.nlm.nih.gov/pmc/utils/idconv/v1.0/?ids={urllib.parse.quote(doi)}&format=json&tool=antigravity_oa&email=minhao.liu@ttu.edu"
    try:
        j = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=20).read().decode())
        rec = j.get("records", [{}])[0]
        pmcid = rec.get("pmcid", "")
        pmid = rec.get("pmid", "")
        print(f"  {label:30s} DOI={doi:32s} -> PMCID={pmcid or 'NONE':12s} PMID={pmid}", flush=True)
        resolved.append(dict(label=label, doi=doi, pmcid=pmcid, pmid=pmid))
        if pmcid:
            dest = OA / f"verified_{label}_{pmcid}.xml"
            if not dest.exists():
                xurl = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}"
                xdata = urllib.request.urlopen(urllib.request.Request(xurl, headers=HEADERS), timeout=30).read()
                dest.write_bytes(xdata)
                print(f"    -> fetched XML ({len(xdata):,} B)", flush=True)
                time.sleep(0.35)
    except Exception as e:
        print(f"  [ERR] {label}: {e}", flush=True)
    time.sleep(0.25)

pd.DataFrame(resolved).to_csv(OA / "VERIFIED_DOI_PMCID.tsv", sep="\t", index=False)

# 2. Download primary supplementary spreadsheets from verified PMC OA articles!
# NCBI PMC serves OA supplementary files at https://pmc.ncbi.nlm.nih.gov/articles/instance/<num>/bin/<href>
# or https://www.ncbi.nlm.nih.gov/pmc/articles/<PMCID>/bin/<href>
SUPP_TARGETS = [
    ("Salcher_2022_TableS5.xlsx", "PMC9767679", "mmc3.xlsx"),
    ("Chu_2023_NatMed_TablesS1_16.xlsx", "PMC11421770", "NIHMS2010124-supplement-Suppl_Tables_1-16.xlsx"),
    ("Elyada_2019_TableS13_fibro.xlsx", "PMC6727976", "NIHMS1531188-supplement-7.xlsx"),
    ("Elyada_2019_TableS8_myeloid.xlsx", "PMC6727976", "NIHMS1531188-supplement-5.xlsx"),
    ("Elyada_2019_TableS10_TNK.xlsx", "PMC6727976", "NIHMS1531188-supplement-6.xlsx"),
    ("SadeFeldman_2018_TableS2_CD8_2clust.xlsx", "PMC6641984", "NIHMS1510803-supplement-11.xlsx"),
    ("SadeFeldman_2018_TableS4_CD8_6clust.xlsx", "PMC6641984", "NIHMS1510803-supplement-13.xlsx"),
]
# Also scan already-verified XMLs for Gungabeesoon, Puram, JerbyArnon, Maier, Rooney, Mak, Zhang_2022_NETs!
XLINK = "{http://www.w3.org/1999/xlink}href"
for xml_name, tag in [
    ("Gungabeesoon_2023_Cell_PMC10132778.xml", "Gungabeesoon_2023"),
    ("Puram_2017_Cell_pEMT_PMC5878932.xml", "Puram_2017"),
    ("JerbyArnon_2018_Cell_PMC6410377.xml", "JerbyArnon_2018"),
    ("Maier_2020_Nature_mregDC_PMC7787191.xml", "Maier_2020"),
    ("Mak_2016_CCR_panEMT_PMC4752909.xml", "Mak_2016"),
    ("Zhang_2022_NETs_JITC_PMC9189842.xml", "Zhang_2022_NETs"),
]:
    xp = OA / xml_name
    if xp.exists() and xp.stat().st_size > 10000:
        root = ET.parse(xp).getroot()
        pmcid = xml_name.split("_")[-1].replace(".xml", "")
        title = "".join(root.find(".//article-title").itertext()).strip()[:80]
        print(f"\n[CHECK {tag} {pmcid}] {title}", flush=True)
        for s in root.findall(".//supplementary-material") + root.findall(".//media"):
            href = s.attrib.get(XLINK, "")
            for m in s.findall(".//media"):
                if m.attrib.get(XLINK): href = m.attrib.get(XLINK)
            if href and any(href.lower().endswith(ext) for ext in [".xlsx", ".xls", ".csv", ".tsv", ".txt", ".docx", ".pdf"]):
                cap = "".join((s.find("caption").itertext() if s.find("caption") is not None else [])).strip().replace("\n", " ")[:110]
                print(f"   href={href} | {cap}", flush=True)
                if href.lower().endswith((".xlsx", ".xls", ".csv", ".tsv", ".txt")):
                    SUPP_TARGETS.append((f"{tag}_{href}", pmcid, href))

# Deduplicate and download from PMC bin
seen = set()
dl_rows = []
for out_name, pmcid, href in SUPP_TARGETS:
    if (pmcid, href) in seen: continue
    seen.add((pmcid, href))
    dest = SUPP / out_name
    if dest.exists() and dest.stat().st_size > 500:
        print(f"[SKIP SUPP] {out_name} ({dest.stat().st_size:,} B)", flush=True)
        continue
    ok = False
    for tmpl in [
        f"https://pmc.ncbi.nlm.nih.gov/articles/instance/{pmcid.replace('PMC','')}/bin/{href}",
        f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/bin/{href}",
    ]:
        try:
            req = urllib.request.Request(tmpl, headers=HEADERS)
            data = urllib.request.urlopen(req, timeout=45).read()
            if len(data) > 500 and not data[:50].lstrip().startswith(b"<!DOCTYPE html"):
                dest.write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()
                print(f"[OK SUPP] {out_name}: {len(data):,} B from {tmpl}", flush=True)
                dl_rows.append(dict(file=out_name, pmcid=pmcid, href=href, url=tmpl, bytes=len(data), sha256=sha))
                ok = True
                break
        except Exception as e:
            pass
    if not ok:
        print(f"[FAIL SUPP] {out_name} ({pmcid}/{href})", flush=True)
    time.sleep(0.3)

if dl_rows:
    pd.DataFrame(dl_rows).to_csv(SUPP / "SUPP_MANIFEST.tsv", sep="\t", index=False)
