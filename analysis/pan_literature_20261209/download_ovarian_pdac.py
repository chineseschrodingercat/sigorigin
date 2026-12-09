import urllib.request, hashlib
from pathlib import Path

BASE = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sc_downloads")
BASE.mkdir(parents=True, exist_ok=True)

def dl(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP] {dest.name} ({dest.stat().st_size:,} B)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Academic Research)"})
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            n += len(chunk)
    print(f"[DONE] {dest.name}: {n:,} B sha256={h.hexdigest()[:16]}")

# 1. Ovarian HGSOC (GSE165897, Zhang/Lahtinen Nat Commun 2022)
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165897/suppl/GSE165897_UMIcounts_HGSOC.tsv.gz",
   BASE / "GSE165897_UMIcounts_HGSOC.tsv.gz")
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165897/suppl/GSE165897_cellInfo_HGSOC.tsv.gz",
   BASE / "GSE165897_cellInfo_HGSOC.tsv.gz")

# 2. PDAC (GSE155698, Steele et al. Nature Cancer 2020) - download GSE155698_RAW.tar (919 MB -> contains all 16 PDAC tumors + 3 AdjNorm + 16 PBMCs!)
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE155nnn/GSE155698/suppl/GSE155698_RAW.tar",
   BASE / "GSE155698_RAW.tar")
