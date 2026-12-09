"""Download primary-source TCGA PanCanAtlas RNA-seq, ABSOLUTE DNA purity,
and TCGA-CDR clinical/survival tables into temp/tcga_deconv_tcga_deconv/."""
import hashlib
import urllib.request
from pathlib import Path
import time

OUT = Path(r"e:\public_oncology_ideas_20261121\temp\tcga_deconv_tcga_deconv")
OUT.mkdir(parents=True, exist_ok=True)

def download_file(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 10000:
        print(f"[CACHE] {dst.name} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)
        return True
    t0 = time.time()
    print(f"[GET]   {url} -> {dst.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
            total = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                total += len(chunk)
                if total % (50 << 20) < (1 << 20):
                    print(f"        ... {total/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)
        print(f"[DONE]  {dst.name}: {dst.stat().st_size/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
        return True
    except Exception as e:
        print(f"[FAIL]  {dst.name}: {e}", flush=True)
        if dst.exists():
            dst.unlink()
        return False

# 1. TCGA-CDR Survival & cancer type metadata (official Cell 2018 Liu et al. PanCanAtlas)
download_file(
    "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp",
    OUT / "TCGA_CDR_survival.tsv",
)

# 2. TCGA PanCanAtlas ABSOLUTE DNA purity (official GDC PanCanAtlas supplemental file; fallback Xena)
ok_pur = download_file(
    "https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5",
    OUT / "TCGA_ABSOLUTE_purity.tsv",
)
if not ok_pur:
    download_file(
        "https://pancanatlas.xenahubs.net/download/TCGA_mastercalls.abs_tables_JSedit.fixed.txt",
        OUT / "TCGA_ABSOLUTE_purity.tsv",
    )

# 3. TCGA PanCanAtlas Immune Landscape (Thorsson et al., Immunity 2018 — leukocyte fraction, CIBERSORT, etc.!)
download_file(
    "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81",
    OUT / "TCGA_Thorsson_immune_subtypes.tsv",
)

# 4. TCGA PanCanAtlas Batch-Corrected RNA-seq (EB++AdjustPANCAN, ~11,060 samples x 20,531 genes)
download_file(
    "https://pancanatlas.xenahubs.net/download/EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz",
    OUT / "TCGA_EBPlusPlus_RNASeqV2.xena.gz",
)

# Print SHA256 + first lines of metadata tables
for p in sorted(OUT.glob("TCGA_*")):
    if p.stat().st_size < 50_000_000:
        h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            hdr = f.readline().strip()[:160]
        print(f"FILE {p.name:38s} | {p.stat().st_size/1e6:6.2f} MB | sha={h} | hdr={hdr}", flush=True)
    else:
        print(f"FILE {p.name:38s} | {p.stat().st_size/1e6:6.2f} MB (gz expr matrix)", flush=True)
