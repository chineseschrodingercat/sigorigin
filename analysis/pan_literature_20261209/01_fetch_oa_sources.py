"""Fetch primary OA / Green-OA signature sources into data/pan_literature_20261209/oa_sources/
Strictly read-only with respect to official project folders. Logs URL, DOI/PMCID, SHA-256.
"""
from pathlib import Path
import hashlib
import json
import urllib.request
import urllib.error
import time
import pandas as pd

BASE = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209")
OA = BASE / "oa_sources"
OA.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Academic Research OA Fetcher; mailto:minhao.liu@ttu.edu)"}

def fetch(url: str, dest: Path, label: str, doi_or_id: str, timeout: int = 45):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            status = getattr(resp, "status", 200)
            final_url = resp.geturl()
        dest.write_bytes(data)
        sha = hashlib.sha256(data).hexdigest()
        print(f"[OK] {label}: {len(data):,} bytes -> {dest.name}")
        return dict(label=label, doi_or_id=doi_or_id, url=url, final_url=final_url,
                    status=status, bytes=len(data), sha256=sha, file=dest.name, error="")
    except Exception as e:
        print(f"[FAIL] {label}: {e} ({url})")
        return dict(label=label, doi_or_id=doi_or_id, url=url, final_url="",
                    status=-1, bytes=0, sha256="", file="", error=str(e))

# 1. Direct GitHub OA primary signature files & Europe PMC OA full-text XMLs
TARGETS = [
    # Bagaev et al. Cancer Cell 2021 (BostonGene MFP 29 Fges signatures)
    ("Bagaev_2021_MFP_gmt", "10.1016/j.ccell.2021.04.014",
     "https://raw.githubusercontent.com/BostonGene/MFP/master/signatures/gene_signatures.gmt",
     "Bagaev_2021_MFP_gene_signatures.gmt"),
    # Gavish et al. Nature 2023 (3CA Pan-cancer Meta-Programs — check tiroshlab/3ca repo tree via GitHub API)
    ("Gavish_2023_3CA_tree", "10.1038/s41586-023-06130-4",
     "https://api.github.com/repos/tiroshlab/3ca/git/trees/main?recursive=1",
     "Gavish_2023_3CA_tree.json"),
    # Europe PMC Full-Text XMLs for Open Access landmark papers (gives exact tables, supplementary filenames, & gene lists)
    ("Gungabeesoon_2023_Cell_XML", "PMC10132778",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10132778/fullTextXML",
     "Gungabeesoon_2023_PMC10132778.xml"),
    ("Salcher_2022_CancerCell_XML", "PMC9767679",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9767679/fullTextXML",
     "Salcher_2022_PMC9767679.xml"),
    ("Zhang_2022_NETs_JITC_XML", "PMC9189842",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9189842/fullTextXML",
     "Zhang_2022_NETs_PMC9189842.xml"),
    ("Danaher_2017_JITC_XML", "PMC5319851",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5319851/fullTextXML",
     "Danaher_2017_PMC5319851.xml"),
    ("Senbabaoglu_2016_GenomeBiol_XML", "PMC5113942",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5113942/fullTextXML",
     "Senbabaoglu_2016_PMC5113942.xml"),
    ("Elyada_2019_CancerDiscov_XML", "PMC6727976",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6727976/fullTextXML",
     "Elyada_2019_PMC6727976.xml"),
    ("Chakravarthy_2018_NatCommun_XML", "PMC6226490",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6226490/fullTextXML",
     "Chakravarthy_2018_PMC6226490.xml"),
    ("Chu_2023_NatMed_Tcell_XML", "PMC11421770",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11421770/fullTextXML",
     "Chu_2023_PMC11421770.xml"),
    ("Meylan_2022_Immunity_TLS_XML", "PMC9015316",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9015316/fullTextXML",
     "Meylan_2022_PMC9015316.xml"),
    ("Cheng_2021_Cell_Myeloid_XML", "PMC7868516",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7868516/fullTextXML",
     "Cheng_2021_PMC7868516.xml"),
    ("Puram_2017_Cell_pEMT_XML", "PMC5878932",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5878932/fullTextXML",
     "Puram_2017_PMC5878932.xml"),
    ("SadeFeldman_2018_Cell_CD8_XML", "PMC6641984",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6641984/fullTextXML",
     "SadeFeldman_2018_PMC6641984.xml"),
    ("Kieffer_2020_CancerDiscov_CAF_XML", "PMC7610821",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7610821/fullTextXML",
     "Kieffer_2020_PMC7610821.xml"),
    ("Wu_2024_Cell_Neutrophil_XML", "PMC10955169",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC10955169/fullTextXML",
     "Wu_2024_PMC10955169.xml"),
    ("Cabrita_2020_Nature_TLS_XML", "PMC7212082",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7212082/fullTextXML",
     "Cabrita_2020_PMC7212082.xml"),
    ("JerbyArnon_2018_Cell_XML", "PMC6410377",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6410377/fullTextXML",
     "JerbyArnon_2018_PMC6410377.xml"),
    ("Maier_2020_Nature_mregDC_XML", "PMC7787191",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7787191/fullTextXML",
     "Maier_2020_PMC7787191.xml"),
    ("Rooney_2015_Cell_CYT_XML", "PMC4856474",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4856474/fullTextXML",
     "Rooney_2015_PMC4856474.xml"),
    ("Thorsson_2018_Immunity_XML", "PMC5982584",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5982584/fullTextXML",
     "Thorsson_2018_PMC5982584.xml"),
    ("Marteau_2026_CancerCell_XML", "PMC12801975",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12801975/fullTextXML",
     "Marteau_2026_PMC12801975.xml"),
    ("Shen_2022_NETs_NatCommun_XML", "PMC9276773",
     "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9276773/fullTextXML",
     "Shen_2022_PMC9276773.xml"),
]

rows = []
for label, did, url, fname in TARGETS:
    rows.append(fetch(url, OA / fname, label, did))
    time.sleep(0.3)

df = pd.DataFrame(rows)
df.to_csv(OA / "MANIFEST_INITIAL_FETCH.tsv", sep="\t", index=False)
print("\nSummary:", (df["status"] == 200).sum(), "/", len(df), "succeeded")
