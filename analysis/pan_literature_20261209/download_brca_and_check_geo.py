import urllib.request, hashlib, os
from pathlib import Path

BASE = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sc_downloads")
BASE.mkdir(parents=True, exist_ok=True)

def dl(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[SKIP exists] {dest.name} ({dest.stat().st_size:,} bytes)")
        return
    print(f"[DL] {url} -> {dest.name}")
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
    print(f"[DONE] {dest.name}: {n:,} bytes sha256={h.hexdigest()[:16]}...")

# 1. GSE176078 Breast Cancer (Wu et al., Nature Genetics 2021): scRNA-seq (26 tumors) + matched bulk!
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz",
   BASE / "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz")
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz",
   BASE / "GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz")

# 2. Check GSE165897 (HGSOC Ovarian) full suppl directory and GSE155698 (PDAC) filelist
for name, url in [
    ("GSE165897_dir.html", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE165nnn/GSE165897/suppl/"),
    ("GSE155698_filelist.txt", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE155nnn/GSE155698/suppl/filelist.txt"),
    ("GSE183904_filelist.txt", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE183nnn/GSE183904/suppl/filelist.txt"),
]:
    dl(url, BASE / name)
