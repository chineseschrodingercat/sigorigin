"""Sandbox Exp 3 (Prep): Export full 20,501-gene linear TPM chunks of all 8,620 TCGA primary solid tumors
for official EPIC 1.1.7 and quantiseqr 1.22.0 execution in R."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"e:\public_oncology_ideas_20261121")
TEMP = ROOT / "temp" / "tcga_deconv_tcga_deconv"
OUT  = ROOT / "temp" / "sota_baselines_20261210" / "tcga_chunks"
OUT.mkdir(parents=True, exist_ok=True)

cz = np.load(TEMP / "tcga_eb_8620_cache.npz", allow_pickle=True)
expr_mat = cz["expr_mat"]  # (20501, 8620) float32 log2(RSEM + 1)
genes = [str(g) for g in cz["genes"]]
samples = [str(s) for s in cz["samples"]]
n_g, n_s = expr_mat.shape

# Export in 9 chunks of ~1,000 samples (exact full-20,501-gene linear TPM per tumor!)
chunk_size = 1000
n_chunks = (n_s + chunk_size - 1) // chunk_size
for ci in range(n_chunks):
    s0 = ci * chunk_size
    s1 = min((ci + 1) * chunk_size, n_s)
    sub_lin = np.maximum(np.power(2.0, expr_mat[:, s0:s1].astype(np.float64)) - 1.0, 0.0)
    cs = np.maximum(sub_lin.sum(axis=0, keepdims=True), 1e-9)
    sub_tpm = (1e6 * sub_lin / cs).astype(np.float32)
    df = pd.DataFrame(sub_tpm, index=genes, columns=samples[s0:s1])
    df.index.name = "gene"
    p = OUT / f"tcga_tpm_chunk{ci}.tsv"
    df.to_csv(p, sep="\t", float_format="%.4f")
    print(f"[CHUNK {ci}/{n_chunks-1}] {df.shape} -> {p.name} ({p.stat().st_size/1e6:.1f} MB)", flush=True)
print("Exp 3 TCGA TPM export complete!")
