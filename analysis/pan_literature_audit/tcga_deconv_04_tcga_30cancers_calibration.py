"""Generate final unified TCGA 30-cancer calibration table (NNLS + Median-Ratio vs DNA ABSOLUTE purity & 450K DNAmeth Leukocyte Fraction)
and promote all lightweight Route 2 result TSVs & scripts into data/pan_literature_audit/results/ and source code/pan_literature_audit/.
"""
import shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
TEMP = ROOT / "temp" / "tcga_deconv_tcga_deconv"
RES  = ROOT / "data" / "pan_literature_audit" / "results"
SRC  = ROOT / "source code" / "pan_literature_audit"

sys.path.insert(0, str(ROOT / "source code" / "public_release" / "tools" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas

# 1. Load cached TCGA EB++ matrix (20,501 x 8,620) & metadata
cz = np.load(TEMP / "tcga_eb_8620_cache.npz", allow_pickle=True)
expr_mat = cz["expr_mat"]
gene_idx = pd.Index(cz["genes"].astype(str))
samples  = [str(x) for x in cz["samples"]]
n_g, n_s = expr_mat.shape

pur = pd.read_csv(TEMP / "TCGA_ABSOLUTE_purity.tsv", sep="\t")
pur = pur[pur["call status"] == "called"].dropna(subset=["purity"]).copy()
pur["sample15"] = pur["array"].astype(str).str.slice(0, 15)
pur = pur.drop_duplicates("sample15")[["sample15", "purity"]]

cdr = pd.read_csv(TEMP / "TCGA_CDR_survival.tsv", sep="\t", low_memory=False)
cdr["sample15"] = cdr["sample"].astype(str).str.slice(0, 15)
cdr = cdr.drop_duplicates("sample15")[["sample15", "cancer type abbreviation"]].rename(columns={"cancer type abbreviation": "cancer"})

lk = pd.read_csv(TEMP / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["ct_lk", "barcode", "leuk_frac"])
lk["sample15"] = lk["barcode"].astype(str).str.slice(0, 15)
lk["leuk_frac"] = pd.to_numeric(lk["leuk_frac"], errors="coerce")
lk = lk[lk["sample15"].str.endswith("-01") & lk["leuk_frac"].notna()].groupby("sample15")["leuk_frac"].median().reset_index()

meta = pd.DataFrame({"sample15": samples}).merge(cdr, on="sample15", how="left").merge(pur, on="sample15", how="left").merge(lk, on="sample15", how="left")
SEEN_9 = {"BLCA", "BRCA", "COAD", "READ", "HNSC", "KIRC", "LUAD", "LUSC", "OV", "PAAD", "SKCM"}
NON_EPI = {"GBM", "LGG", "SARC", "SKCM", "TGCT", "PCPG", "MESO", "UVM"}
meta["group"] = np.where(meta["cancer"].isin(NON_EPI), "Non_epithelial_solid", "Epithelial_carcinoma")
meta["seen_in_9sc"] = meta["cancer"].isin(SEEN_9)

# 2. Compute BOTH ModeA NNLS and ModeC Median-Ratio across all 8,620 tumors
atlas = ReferenceAtlas()
six = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
lin_idx = [atlas.lineages.index(l) for l in six]
ref_cpm = np.zeros((6, len(atlas.genes)))
ref_R   = np.zeros((6, len(atlas.genes)))
for li, (ln, lo) in enumerate(zip(six, lin_idx)):
    ci = [i for i, c in enumerate(atlas.cancers) if (ln != "Neutrophil" or c in atlas.gran_cancers)]
    ref_cpm[li] = np.nanmedian(atlas.cancer_cpm[ci, lo, :], axis=0)
    ref_R[li]   = np.nanmedian(atlas.cancer_R[ci, lo, :], axis=0)

common = atlas.genes.intersection(gene_idx)
ri = atlas.genes.get_indexer(common)
ti = gene_idx.get_indexer(common)
R_sub  = np.nan_to_num(ref_cpm[:, ri], nan=0.0)
RR_sub = np.nan_to_num(ref_R[:, ri], nan=0.0)
R_cpm  = 1e6 * R_sub / np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)

lin_common = np.maximum(np.power(2.0, expr_mat[ti, :].astype(np.float64)) - 1.0, 0.0)
col_sums = np.maximum(lin_common.sum(axis=0, keepdims=True), 1e-9)
B_cpm = 1e6 * lin_common / col_sums

# NNLS
mset = set()
for li in range(6):
    cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 20.0))[0]
    mset.update(cand[np.argsort(-RR_sub[li, cand])[:40]].tolist())
mix = np.array(sorted(mset), dtype=int)
A = R_cpm[:, mix].T
rs = np.maximum(A.max(axis=1, keepdims=True), 1.0)
An = A / rs
Bn = B_cpm[mix, :] / rs
f_nnls = np.zeros((n_s, 6))
for j in range(n_s):
    w, _ = nnls(An, Bn[:, j])
    if w.sum() > 0: f_nnls[j] = w / w.sum()

# Median-Ratio
f_medr = np.zeros((n_s, 6))
for li in range(6):
    cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
    score = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
    top_i = cand[np.argsort(-score)[:25]]
    f_medr[:, li] = np.median(B_cpm[top_i, :] / np.maximum(R_cpm[li, top_i][:, None], 1e-9), axis=0)
f_medr = f_medr / np.maximum(f_medr.sum(axis=1, keepdims=True), 1e-9)
del lin_common, B_cpm

imm_nn = f_nnls[:, 0] + f_nnls[:, 1] + f_nnls[:, 3] + f_nnls[:, 4]
imm_mr = f_medr[:, 0] + f_medr[:, 1] + f_medr[:, 3] + f_medr[:, 4]

rows = []
for ct, g in meta.groupby("cancer"):
    idx = g.index.values
    vl = g["leuk_frac"].notna().values
    rows.append(dict(
        cancer=ct,
        group=g["group"].iloc[0],
        seen_in_9sc=bool(g["seen_in_9sc"].iloc[0]),
        n_tumors=len(idx),
        n_leuk=int(vl.sum()),
        med_dna_purity=float(g["purity"].median()),
        med_dna_meth_leuk=float(g["leuk_frac"].median()) if vl.sum() > 0 else np.nan,
        nnls_med_epi=float(np.median(f_nnls[idx, 2])),
        nnls_med_stroma=float(np.median(f_nnls[idx, 5])),
        nnls_med_imm=float(np.median(imm_nn[idx])),
        nnls_rho_epi_vs_dna_pur=float(spearmanr(f_nnls[idx, 2], g["purity"]).statistic),
        nnls_rho_imm_vs_meth_leuk=float(spearmanr(imm_nn[idx[vl]], g.loc[g["leuk_frac"].notna(), "leuk_frac"]).statistic) if vl.sum() >= 15 else np.nan,
        medr_med_epi=float(np.median(f_medr[idx, 2])),
        medr_med_stroma=float(np.median(f_medr[idx, 5])),
        medr_med_myel=float(np.median(f_medr[idx, 1])),
        medr_med_TNK=float(np.median(f_medr[idx, 3])),
        medr_med_B=float(np.median(f_medr[idx, 4])),
        medr_med_neut=float(np.median(f_medr[idx, 0])),
        medr_med_imm=float(np.median(imm_mr[idx])),
        medr_rho_epi_vs_dna_pur=float(spearmanr(f_medr[idx, 2], g["purity"]).statistic),
        medr_rho_imm_vs_meth_leuk=float(spearmanr(imm_mr[idx[vl]], g.loc[g["leuk_frac"].notna(), "leuk_frac"]).statistic) if vl.sum() >= 15 else np.nan,
    ))
cal_df = pd.DataFrame(rows).sort_values(["group", "seen_in_9sc", "cancer"], ascending=[True, False, True])
cal_df.to_csv(TEMP / "tcga_30cancers_composition_calibration.tsv", sep="\t", index=False)

# 3. Promote lightweight verified result TSVs to official data/pan_literature_audit/results/
tsv_list = [
    "tcga_141sigs_dual_dna_audit.tsv",
    "tcga_30cancers_composition_calibration.tsv",
    "tcga_pruning_deep_diagnostics.tsv",
    "granulocyte_tumors_deconv_ceiling.tsv",
    "brca24_physical_bulk_deconv_ceiling.tsv",
]
for fn in tsv_list:
    shutil.copy2(TEMP / fn, RES / fn)
    print(f"  [DATA] Promoted {fn} ({(RES/fn).stat().st_size:,} bytes)")

# 4. Promote reproducible Route 2 analysis scripts to source code/pan_literature_audit/
script_map = {
    "01_download_tcga_pancan.py": "tcga_deconv_01_download_tcga_pancan.py",
    "04_tcga_deep_diagnostics.py": "tcga_deconv_02_tcga_dual_dna_and_pruning_audit.py",
    "03_deconvolution_rescue_ceiling.py": "tcga_deconv_03_deconvolution_rescue_ceiling.py",
    "05_finalize_tcga_deconv_tables.py": "tcga_deconv_04_tcga_30cancers_calibration.py",
}
for src_n, dst_n in script_map.items():
    p_in = TEMP / src_n
    if p_in.exists():
        shutil.copy2(p_in, SRC / dst_n)
        print(f"  [CODE] Promoted {dst_n}")

# Print exact summary stats for manuscript verification
epi = cal_df[cal_df["group"] == "Epithelial_carcinoma"]
unseen = epi[~epi["seen_in_9sc"]]
nonepi = cal_df[cal_df["group"] == "Non_epithelial_solid"]
print("\n=== VERIFIED 30-CANCER TCGA SUMMARY ===")
print(f"  Total primary solid tumors: {cal_df['n_tumors'].sum()} (30 cancers); DNAmeth leuk matched: {cal_df['n_leuk'].sum()}")
print(f"  Epithelial carcinomas (22 cancers, n={epi['n_tumors'].sum()}, leuk n={epi['n_leuk'].sum()}):")
print(f"    Unseen epithelial carcinomas (13 cancers, n={unseen['n_tumors'].sum()}, leuk n={unseen['n_leuk'].sum()})")
print(f"    NNLS     med rho(epi, DNA pur): 22epi={epi['nnls_rho_epi_vs_dna_pur'].median():+.3f} | 13un={unseen['nnls_rho_epi_vs_dna_pur'].median():+.3f}")
print(f"    NNLS     med rho(imm, DNAmeth): 22epi={epi['nnls_rho_imm_vs_meth_leuk'].median():+.3f} | 13un={unseen['nnls_rho_imm_vs_meth_leuk'].median():+.3f}")
print(f"    MedRatio med rho(epi, DNA pur): 22epi={epi['medr_rho_epi_vs_dna_pur'].median():+.3f} | 13un={unseen['medr_rho_epi_vs_dna_pur'].median():+.3f}")
print(f"    MedRatio med rho(imm, DNAmeth): 22epi={epi['medr_rho_imm_vs_meth_leuk'].median():+.3f} | 13un={unseen['medr_rho_imm_vs_meth_leuk'].median():+.3f}")
print(f"  Non-epithelial negative controls (8 cancers, n={nonepi['n_tumors'].sum()}):")
print(nonepi[["cancer","n_tumors","medr_med_epi","medr_med_stroma","medr_med_imm","medr_rho_imm_vs_meth_leuk"]].to_string(index=False))
print(f"[DONE] in {time.time()-t0:.1f}s")
