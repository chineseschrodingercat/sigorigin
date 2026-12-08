"""Save and fingerprint public clinical inputs; held-out trials are not scored."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import requests


ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"inputs"
DATAHUB="https://api.github.com/repos/cBioPortal/datahub/commits/master"
MCP="https://api.github.com/repos/ebecht/MCPcounter/commits/master"
GEO="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040"
JAVELIN_URL="https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-020-1044-8/MediaObjects/41591_2020_1044_MOESM3_ESM.xlsx"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(url):
    response=requests.get(url,timeout=45)
    response.raise_for_status()
    return response


def acquire(record):
    path=ROOT/record["local"]
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        temp=path.with_suffix(path.suffix+".partial")
        with requests.get(record["url"],stream=True,timeout=(15,100)) as response:
            response.raise_for_status()
            with temp.open("wb") as fh:
                for chunk in response.iter_content(1024*1024):
                    fh.write(chunk)
        temp.replace(path)
    digest=sha(path)
    if record.get("expected_sha256"):
        assert digest==record["expected_sha256"], path.name
    return {**record,"size_bytes":path.stat().st_size,"sha256":digest}


def main():
    INPUT.mkdir(parents=True,exist_ok=True)
    lock=INPUT/"repository_revisions.json"
    if not lock.exists():
        lock.write_text(json.dumps({"datahub":load(DATAHUB).json()["sha"],"mcp":load(MCP).json()["sha"]},indent=2)+"\n",encoding="utf8")
    versions=json.loads(lock.read_text("utf8"))
    study="public/rcc_iatlas_immotion150_2018"
    records=[]
    for name in ["data_mrna_seq_tpm.txt","data_clinical_patient.txt","data_clinical_sample.txt"]:
        path=f"{study}/{name}"
        orig=f"https://raw.githubusercontent.com/cBioPortal/datahub/{versions['datahub']}/{path}"
        ptr=load(orig).text
        match=re.search(r"oid sha256:([a-f0-9]{64})",ptr)
        assert match, name
        records.append({"dataset":"IMmotion150","local":"inputs/IMmotion150/"+name,"pointer":orig,"expected_sha256":match.group(1),
                        "url":f"https://media.githubusercontent.com/media/cBioPortal/datahub/{versions['datahub']}/{path}"})
    records += [
        {"dataset":"MSigDB","local":"inputs/h.all.v2025.1.Hs.symbols.gmt","url":"https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2025.1.Hs/h.all.v2025.1.Hs.symbols.gmt"},
        {"dataset":"MCPcounter","local":"inputs/MCPcounter_genes.txt","url":f"https://raw.githubusercontent.com/ebecht/MCPcounter/{versions['mcp']}/Signatures/genes.txt"},
        {"dataset":"JAVELIN Renal 101 (metadata only, previously downloaded)","local":"../../lanes/capture/JAVELIN_tables.xlsx","url":JAVELIN_URL},
    ]
    fn="GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz"
    records.append({"dataset":"I-SPY2 (withheld)","local":"inputs/ISPY2/"+fn,"url":GEO+"/suppl/"+fn})
    for platform in ["GPL20078","GPL30493"]:
        name=f"GSE194040-{platform}_series_matrix.txt.gz"
        records.append({"dataset":"I-SPY2 (withheld)","local":"inputs/ISPY2/"+name,"url":GEO+"/matrix/"+name})
    with ThreadPoolExecutor(max_workers=5) as pool:
        manifest=list(pool.map(acquire,records))
    (INPUT/"download_manifest.json").write_text(json.dumps({"checked_utc":datetime.now(timezone.utc).isoformat(),"files":manifest},indent=2)+"\n",encoding="utf8")
    for record in manifest: print(record["dataset"],record["size_bytes"],record["local"])


if __name__=="__main__":
    main()
