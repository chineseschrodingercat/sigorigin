"""Fetch OA landmark paper full-text XMLs via fast NCBI E-utilities (db=pmc) + official OA GitHubs + supplementary files.
Strictly isolated inside data/pan_literature_20261209/oa_sources/.
"""
from pathlib import Path
import hashlib, json, time, urllib.request, re
import pandas as pd

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
OA.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (Academic Research; mailto:minhao.liu@ttu.edu)"}

def fetch(url, dest, label, did, timeout=25):
    if dest.exists() and dest.stat().st_size > 200:
        data = dest.read_bytes()
        print(f"[SKIP] {label}: {len(data):,} B", flush=True)
        return dict(label=label, doi_or_id=did, url=url, status=200, bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), file=dest.name, error="")
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        dest.write_bytes(data)
        print(f"[OK]   {label}: {len(data):,} B -> {dest.name}", flush=True)
        return dict(label=label, doi_or_id=did, url=url, status=200, bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest(), file=dest.name, error="")
    except Exception as e:
        print(f"[FAIL] {label}: {e}", flush=True)
        return dict(label=label, doi_or_id=did, url=url, status=-1, bytes=0,
                    sha256="", file="", error=str(e))

# 1. Inspect Gavish 2023 3CA repo tree for MP gene lists
tree = json.loads((OA / "Gavish_2023_3CA_tree.json").read_text(encoding="utf-8"))
print("3CA files matching MP/meta/gene/csv/tsv/xlsx/gmt/txt:", flush=True)
for item in tree.get("tree", []):
    p = item["path"]
    if any(k in p.lower() for k in ["mp", "meta", "sig", "gene", "table", "gmt", "csv", "tsv", "xlsx", "rdata"]):
        print("  ", p, flush=True)

# 2. Fetch PMC XMLs via NCBI eutils (fast, reliable, OA full text)
PMC_PAPERS = [
    ("Gungabeesoon_2023_Cell", "PMC10132778"),
    ("Salcher_2022_CancerCell", "PMC9767679"),
    ("Zhang_2022_NETs_JITC", "PMC9189842"),
    ("Danaher_2017_JITC", "PMC5319851"),
    ("Senbabaoglu_2016_GenomeBiol", "PMC5113942"),
    ("Elyada_2019_CancerDiscov", "PMC6727976"),
    ("Chakravarthy_2018_NatCommun", "PMC6226490"),
    ("Chu_2023_NatMed_Tcell", "PMC11421770"),
    ("Meylan_2022_Immunity_TLS", "PMC9015316"),
    ("Cheng_2021_Cell_Myeloid", "PMC7868516"),
    ("Puram_2017_Cell_pEMT", "PMC5878932"),
    ("SadeFeldman_2018_Cell_CD8", "PMC6641984"),
    ("Kieffer_2020_CancerDiscov_CAF", "PMC7610821"),
    ("Cabrita_2020_Nature_TLS", "PMC7212082"),
    ("JerbyArnon_2018_Cell", "PMC6410377"),
    ("Maier_2020_Nature_mregDC", "PMC7787191"),
    ("Rooney_2015_Cell_CYT", "PMC4856474"),
    ("Thorsson_2018_Immunity", "PMC5982584"),
    ("Shen_2022_NETs_NatCommun", "PMC9276773"),
    ("Wu_2024_Cell_Neutrophil", "PMC10955169"),
    ("Bill_2023_Science_CXCL9_SPP1", "PMC10666927"),
    ("Mak_2016_CCR_panEMT", "PMC4752909"),
    ("Zheng_2021_Science_Tcell", "PMC8935334"),
    ("Bindea_2013_Immunity", "PMC3855403"),
]

rows = []
for label, pmcid in PMC_PAPERS:
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}"
    rows.append(fetch(url, OA / f"{label}_{pmcid}.xml", label, pmcid))
    time.sleep(0.35)

# Also fetch direct OA GitHub / supplementary tables known from flagship resources:
DIRECT_URLS = [
    # Nature Communications 2018 Chakravarthy Supplementary Data (check via PMC XML too)
    # IOBR open-source reference table (only for cross-checking primary refs; we verify against primary XML/suppl!)
    ("IOBR_sig_metadata", "10.3389/fimmu.2021.687975",
     "https://api.github.com/repos/IOBR/IOBR/contents/data",
     "IOBR_data_list.json"),
    # TIDE / Danaher / Salcher / Wu GitHubs check:
    ("Salcher_LUCA_github", "10.1016/j.ccell.2022.10.008",
     "https://api.github.com/repos/icbi-lab/luca/git/trees/main?recursive=1",
     "Salcher_LUCA_github_tree.json"),
]
for label, did, url, fname in DIRECT_URLS:
    rows.append(fetch(url, OA / fname, label, did))
    time.sleep(0.2)

pd.DataFrame(rows).to_csv(OA / "MANIFEST_NCBI_FETCH.tsv", sep="\t", index=False)
print("Done:", sum(r["status"] == 200 for r in rows), "/", len(rows), flush=True)
