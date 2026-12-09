"""Deep diagnostics on Experiment A (TCGA 8,620 physical bulk + TRUE DNA-methylation Leukocyte Fraction + DNA ABSOLUTE purity)
and Experiment B (Deconvolution Rescue Ceiling), strictly inside temp/tcga_deconv_tcga_deconv/.
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr, mannwhitneyu, wilcoxon

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
PAN_RES = ROOT / "data" / "pan_literature_audit" / "results"
OUT = ROOT / "temp" / "tcga_deconv_tcga_deconv"

sys.path.insert(0, str(ROOT / "source code" / "public_release" / "tools" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

# 1. Load cached TCGA EB++ matrix (20,501 x 8,620)
cz = np.load(OUT / "tcga_eb_8620_cache.npz", allow_pickle=True)
expr_mat = cz["expr_mat"]  # (20501, 8620) log2(RSEM + 1)
gene_idx = pd.Index(cz["genes"].astype(str))
keep_samples = [str(x) for x in cz["samples"]]
n_g, n_s = expr_mat.shape
print(f"[CACHE] Loaded {n_g} genes x {n_s} tumors in {time.time()-t0:.1f}s")

# 2. Load ABSOLUTE purity + CDR clinical + TRUE DNA-methylation leukocyte fraction + CIBERSORT LM22
pur = pd.read_csv(OUT / "TCGA_ABSOLUTE_purity.tsv", sep="\t")
pur["sample15"] = pur["array"].astype(str).str[:15]
pur = pur[pur["sample15"].str.endswith("-01") & pur["purity"].notna()].groupby("sample15")["purity"].median().reset_index()

cdr = pd.read_csv(OUT / "TCGA_CDR_survival.tsv", sep="\t", low_memory=False)
cdr["sample15"] = cdr["sample"].astype(str).str.slice(0, 15)
cdr_sub = cdr[["sample15", "cancer type abbreviation", "OS", "OS.time", "PFI", "PFI.time"]].drop_duplicates("sample15")
cdr_sub = cdr_sub.rename(columns={"cancer type abbreviation": "cancer"})

# True Thorsson DNA-methylation Leukocyte Fraction (headerless 3-col TSV: cancer, barcode, leuk_frac)
lk = pd.read_csv(OUT / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["ct_lk", "barcode", "leuk_frac"])
lk["sample15"] = lk["barcode"].astype(str).str[:15]
lk["leuk_frac"] = pd.to_numeric(lk["leuk_frac"], errors="coerce")
lk = lk[lk["sample15"].str.endswith("-01") & lk["leuk_frac"].notna()].groupby("sample15")["leuk_frac"].median().reset_index()

meta = pd.DataFrame({"sample15": keep_samples})
meta = meta.merge(pur, on="sample15", how="left").merge(cdr_sub, on="sample15", how="left").merge(lk, on="sample15", how="left")

# Note cancer biology classification
SEEN_9 = {"BLCA", "BRCA", "COAD", "READ", "HNSC", "KIRC", "LUAD", "LUSC", "OV", "PAAD", "SKCM"}
NON_EPI = {"GBM", "LGG", "SARC", "SKCM", "TGCT", "PCPG", "MESO", "UVM"}
# Also note ACC (adrenocortical) and UCS (carcinosarcoma) — report BOTH full 22 epithelial & strict 20 non-neuroendocrine/non-sarcomatous carcinomas!
meta["group"] = np.where(meta["cancer"].isin(NON_EPI), "Non_epithelial_solid", "Epithelial_carcinoma")
meta["seen_in_9sc"] = meta["cancer"].isin(SEEN_9)
print(f"[META] Matched purity={meta['purity'].notna().sum()}, TRUE DNAmeth leuk_frac={meta['leuk_frac'].notna().sum()} across {meta['cancer'].nunique()} cancers")

# 3. Diagnose NNLS scale & compare current sigorigin NNLS vs DNAmeth Leukocyte Fraction!
atlas = ReferenceAtlas()
six_lins = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
lin_idx = [atlas.lineages.index(l) for l in six_lins]
ref_cpm = np.zeros((6, len(atlas.genes)))
ref_R = np.zeros((6, len(atlas.genes)))
for li, (ln, lo) in enumerate(zip(six_lins, lin_idx)):
    ci = [i for i, c in enumerate(atlas.cancers) if (ln != "Neutrophil" or c in atlas.gran_cancers)]
    ref_cpm[li] = np.nanmedian(atlas.cancer_cpm[ci, lo, :], axis=0)
    ref_R[li] = np.nanmedian(atlas.cancer_R[ci, lo, :], axis=0)

common = atlas.genes.intersection(gene_idx)
ri = atlas.genes.get_indexer(common)
ti = gene_idx.get_indexer(common)
R_sub = np.nan_to_num(ref_cpm[:, ri], nan=0.0)
RR_sub = np.nan_to_num(ref_R[:, ri], nan=0.0)
R_cpm = 1e6 * R_sub / np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)

# Load previous NNLS output from tcga_nnls_vs_dna_purity_by_cancer? No, recompute cleanly in 2s!
marker_set = set()
per_lin_markers = {}
for li, ln in enumerate(six_lins):
    cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 20.0))[0]
    top_i = cand[np.argsort(-RR_sub[li, cand])[:40]]
    per_lin_markers[ln] = top_i
    marker_set.update(top_i.tolist())
m_ix = np.array(sorted(marker_set), dtype=int)

lin_common = np.maximum(np.power(2.0, expr_mat[ti, :].astype(np.float64)) - 1.0, 0.0)
col_sums = np.maximum(lin_common.sum(axis=0, keepdims=True), 1e-9)
B_cpm_m = 1e6 * lin_common[m_ix, :] / col_sums

# Check why T_NK was near zero!
brca_mask = (meta["cancer"].values == "BRCA")
print("\n=== DIAGNOSTIC 1: WHY WAS fhat_TNK NEAR ZERO IN TCGA NNLS? (BRCA n=1021) ===")
B_cpm_brca_med = np.median(1e6 * lin_common[:, brca_mask] / col_sums[:, brca_mask], axis=1)
for li, ln in enumerate(six_lins):
    top = per_lin_markers[ln]
    top10 = top[:10]
    r_vals = R_cpm[li, top]
    b_vals = B_cpm_brca_med[top]
    ratios = b_vals / np.maximum(r_vals, 1e-9)
    n_zero_tcga = (b_vals < 1.0).sum()
    print(f"  {ln:11s}: n_m={len(top):2d} | zero_in_TCGA(<1cpm)={n_zero_tcga:2d} | med(B/R)={np.median(ratios):.4f} | p75(B/R)={np.percentile(ratios,75):.4f} | top6={list(common[top[:6]])}")

# Compare two NNLS modes on TCGA:
# Mode A: existing exact `sigorigin` row-scaled NNLS (linear CPM)
A = R_cpm[:, m_ix].T
row_scale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
A_norm = A / row_scale
B_norm_m = B_cpm_m / row_scale
f_lin = np.zeros((n_s, 6))
for j in range(n_s):
    w, _ = nnls(A_norm, B_norm_m[:, j])
    if w.sum() > 0: f_lin[j] = w / w.sum()

# Mode B: Cross-platform robust NNLS using canonical high-expression markers (R>=5, R_cpm>=50, TCGA median>1 cpm)
# AND check log-aware or trimmed-marker NNLS
m_set_clean = set()
for li, ln in enumerate(six_lins):
    cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
    # sort by R_cpm * log(R) so truly expressed canonical markers (CD3D, CD3E, CD8A, MS4A1, COL1A1, EPCAM) are picked, not rare TCR V-genes!
    score = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
    top_i = cand[np.argsort(-score)[:30]]
    m_set_clean.update(top_i.tolist())
mc_ix = np.array(sorted(m_set_clean), dtype=int)
Ac = R_cpm[:, mc_ix].T
rsc = np.maximum(Ac.max(axis=1, keepdims=True), 1.0)
Ac_norm = Ac / rsc
Bc_norm = (1e6 * lin_common[mc_ix, :] / col_sums) / rsc
f_clean = np.zeros((n_s, 6))
for j in range(n_s):
    w, _ = nnls(Ac_norm, Bc_norm[:, j])
    if w.sum() > 0: f_clean[j] = w / w.sum()
# Mode C: Simple zero-parameter Median-Ratio mRNA-mass estimator (never boundary-zeroes rare lineages!)
B_cpm_full = 1e6 * lin_common / col_sums
f_medr = np.zeros((n_s, 6))
for li, ln in enumerate(six_lins):
    cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
    score = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
    top_i = cand[np.argsort(-score)[:25]]
    # per-tumor median of B_cpm[g] / R_cpm[li, g] across lineage-specific markers
    ratios = B_cpm_full[top_i, :] / np.maximum(R_cpm[li, top_i][:, None], 1e-9)
    f_medr[:, li] = np.median(ratios, axis=0)
f_medr = f_medr / np.maximum(f_medr.sum(axis=1, keepdims=True), 1e-9)
del lin_common, B_cpm_full

for tag, fh in [("ModeA_orig_sigorigin_NNLS", f_lin), ("ModeB_expr_weighted_markers", f_clean), ("ModeC_median_ratio_mRNA_mass", f_medr)]:
    epi_m = (meta["group"] == "Epithelial_carcinoma").values
    imm_hat = fh[:, 0] + fh[:, 1] + fh[:, 3] + fh[:, 4]
    valid_l = meta["leuk_frac"].notna().values & epi_m
    r_ep_pool = spearmanr(fh[epi_m, 2], meta.loc[epi_m, "purity"]).statistic
    r_lk_pool = spearmanr(imm_hat[valid_l], meta.loc[valid_l, "leuk_frac"]).statistic
    r_ep_c, r_ep_u, r_lk_c, r_lk_u = [], [], [], []
    for ct, g in meta[meta["group"] == "Epithelial_carcinoma"].groupby("cancer"):
        idx = g.index.values
        if len(idx) < 20: continue
        r_ep_c.append(spearmanr(fh[idx, 2], g["purity"]).statistic)
        if not g["seen_in_9sc"].iloc[0]:
            r_ep_u.append(spearmanr(fh[idx, 2], g["purity"]).statistic)
        vl = g["leuk_frac"].notna().values
        if vl.sum() >= 20:
            r_lk_c.append(spearmanr(imm_hat[idx[vl]], g.loc[g["leuk_frac"].notna(), "leuk_frac"]).statistic)
            if not g["seen_in_9sc"].iloc[0]:
                r_lk_u.append(spearmanr(imm_hat[idx[vl]], g.loc[g["leuk_frac"].notna(), "leuk_frac"]).statistic)
    print(f"\n  [{tag}]:")
    print(f"    Med fhat (epi tumors): epi={np.median(fh[epi_m,2]):.3f}, stroma={np.median(fh[epi_m,5]):.3f}, myel={np.median(fh[epi_m,1]):.3f}, TNK={np.median(fh[epi_m,3]):.4f}, B={np.median(fh[epi_m,4]):.4f}, neut={np.median(fh[epi_m,0]):.4f}")
    print(f"    vs DNA ABSOLUTE purity: pooled={r_ep_pool:+.3f} | med 22 epi={np.median(r_ep_c):+.3f} | med 13 unseen={np.median(r_ep_u):+.3f}")
    print(f"    vs DNAmeth LEUKOCYTE FRAC (n={valid_l.sum()}): pooled={r_lk_pool:+.3f} | med 22 epi={np.median(r_lk_c):+.3f} | med 13 unseen={np.median(r_lk_u):+.3f}")

# 4. Score all 141 signatures + 36 pruned cores on TCGA using BOTH midrank percentile AND within-cancer gene z-score!
mem = pd.read_csv(PAN_RES / "oa_compendium_membership.tsv", sep="\t")
pan_df = pd.read_csv(PAN_RES / "master_141sigs_multimodal_audit.tsv", sep="\t")
pr_sum = pd.read_csv(PAN_RES / "loco_loco_pruning_summary.tsv", sep="\t")
pr_st  = pd.read_csv(PAN_RES / "extended_pruning_state_preservation.tsv", sep="\t")
all_sigs = {s: {"genes": g["gene"].astype(str).tolist()} for s, g in mem.groupby("signature")}
pruned_genes = {}
for _, r in pr_st.iterrows():
    s = r["signature"]
    row_sp = pr_sum[pr_sum["signature"] == s]
    if len(row_sp) > 0 and pd.notna(row_sp["consensus_kept_genes"].iloc[0]):
        pruned_genes[s] = [g.strip() for g in str(row_sp["consensus_kept_genes"].iloc[0]).split(";") if g.strip()]
print("\n[MASTER COLS]", list(pan_df.columns))

def resolve_tcga(glist):
    ix, seen = [], set()
    for g in glist:
        cand = g if g in gene_idx else HGNC_ALIAS_MAP.get(g, g)
        if cand in gene_idx:
            pos = int(gene_idx.get_loc(cand))
            if pos not in seen:
                seen.add(pos); ix.append(pos)
    return np.array(ix, dtype=int)

# Precompute midrank matrix (fast: ~8s)
t_rk = time.time()
pct_mat = np.empty((n_g, n_s), dtype=np.float32)
for j in range(n_s):
    pct_mat[:, j] = rankdata(expr_mat[:, j], method="average") / float(n_g)
print(f"\n[RANK] Midrank matrix computed in {time.time()-t_rk:.1f}s")

epi_cancers = sorted(meta.loc[meta["group"] == "Epithelial_carcinoma", "cancer"].unique())
unseen_epi_cancers = [c for c in epi_cancers if c not in SEEN_9]
c_idx = {ct: np.flatnonzero(meta["cancer"].values == ct) for ct in epi_cancers}
pur_v = meta["purity"].values
lk_v = meta["leuk_frac"].values

# Also score canonical anchors in TCGA for target-lineage specificity check
anchor_sigs = {
    "T_NK": "Bagaev_T_cells",
    "myeloid": "Bagaev_Macrophages",
    "stroma": "Bagaev_CAF",
    "B": "Bagaev_B_cells",
    "Neutrophil": "Danaher_Neutrophils" if "Danaher_Neutrophils" in all_sigs else "Neutrophil abundance",
    "epithelial": "Bagaev_Proliferation_rate",
}
anchor_scores_pct = {}
for ln, sname in anchor_sigs.items():
    if sname in all_sigs:
        gix = resolve_tcga(all_sigs[sname]["genes"])
        anchor_scores_pct[ln] = pct_mat[gix, :].mean(axis=0)
# Pure epithelial anchor: EPCAM, KRT8, KRT18, KRT19, CDH1, CLDN4, CLDN7, TACSTD2
epi_canon_ix = resolve_tcga(["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4", "CLDN7", "TACSTD2", "ERBB3", "ELF3"])
anchor_scores_pct["epi_canon"] = pct_mat[epi_canon_ix, :].mean(axis=0)

# Score all 141 signatures against BOTH DNA ABSOLUTE purity AND TRUE DNA-methylation Leukocyte Fraction!
rows_141 = []
for _, r in pan_df.iterrows():
    sname = r["signature"]
    if sname not in all_sigs: continue
    gix = resolve_tcga(all_sigs[sname]["genes"])
    if len(gix) < 3: continue
    sc_pct = pct_mat[gix, :].mean(axis=0)
    # Within-cancer gene z-score sensitivity check too!
    rp_all, rp_un, rl_all, rl_un, rz_pur, rz_lk = [], [], [], [], [], []
    for ct in epi_cancers:
        idx = c_idx[ct]
        rp = spearmanr(sc_pct[idx], pur_v[idx]).statistic
        rp_all.append(rp)
        if ct in unseen_epi_cancers: rp_un.append(rp)
        # z-score inside cancer
        sub = expr_mat[gix][:, idx]
        mu = sub.mean(axis=1, keepdims=True)
        sd = np.maximum(sub.std(axis=1, keepdims=True), 1e-6)
        sc_z = ((sub - mu) / sd).mean(axis=0)
        rz_pur.append(spearmanr(sc_z, pur_v[idx]).statistic)
        vl = np.isfinite(lk_v[idx])
        if vl.sum() >= 20:
            rl = spearmanr(sc_pct[idx[vl]], lk_v[idx[vl]]).statistic
            rl_all.append(rl)
            if ct in unseen_epi_cancers: rl_un.append(rl)
            rz_lk.append(spearmanr(sc_z[vl], lk_v[idx[vl]]).statistic)
    rows_141.append(dict(
        signature=sname, named_parent=r["named_parent"],
        design_category=r["design_type"],
        sc_pct_parent_leads=r["pct_parent_leads"],
        sc_pct_epi_leads=r["pct_epi_leads"],
        sc_med_parent_share=r["med_mol_share"],
        depmap_epi_log2=r.get("depmap_epi_med_mean_log2", np.nan),
        tcga22_rho_pur=np.nanmedian(rp_all),
        tcga12_unseen_rho_pur=np.nanmedian(rp_un),
        tcga22_rho_pur_zscore=np.nanmedian(rz_pur),
        tcga22_rho_meth_leuk=np.nanmedian(rl_all),
        tcga12_unseen_rho_meth_leuk=np.nanmedian(rl_un),
        tcga22_rho_meth_leuk_zscore=np.nanmedian(rz_lk),
    ))
df141 = pd.DataFrame(rows_141)
df141.to_csv(OUT / "tcga_141sigs_dual_dna_audit.tsv", sep="\t", index=False)

non_epi = df141[df141["named_parent"] != "epithelial"]
imm_only = df141[df141["named_parent"].isin(["T_NK", "myeloid", "B", "Neutrophil"])]

print("\n=== DIAGNOSTIC 2: 100% ORTHOGONAL DUAL NON-RNA VALIDATION ON TCGA (22 CARCINOMAS & 12 UNSEEN) ===")
for metric_name, col_sc, col_tcga, sub in [
    ("Non-epi (n=132): sc_epi_leads vs TCGA22 DNA purity (midrank)", "sc_pct_epi_leads", "tcga22_rho_pur", non_epi),
    ("Non-epi (n=132): sc_epi_leads vs TCGA12 UNSEEN DNA purity", "sc_pct_epi_leads", "tcga12_unseen_rho_pur", non_epi),
    ("Non-epi (n=132): sc_epi_leads vs TCGA22 DNA purity (z-score!)", "sc_pct_epi_leads", "tcga22_rho_pur_zscore", non_epi),
    ("Immune (n=100):  sc_epi_leads vs TCGA22 DNAmeth LEUKOCYTE FRAC", "sc_pct_epi_leads", "tcga22_rho_meth_leuk", imm_only),
    ("Immune (n=100):  sc_epi_leads vs TCGA12 UNSEEN DNAmeth LEUKOCYTE", "sc_pct_epi_leads", "tcga12_unseen_rho_meth_leuk", imm_only),
    ("Immune (n=100):  sc_epi_leads vs TCGA22 DNAmeth LEUKOCYTE (z-score)", "sc_pct_epi_leads", "tcga22_rho_meth_leuk_zscore", imm_only),
    ("Immune (n=100):  sc_parent_share vs TCGA22 DNAmeth LEUKOCYTE", "sc_med_parent_share", "tcga22_rho_meth_leuk", imm_only),
    ("Non-epi (n=132): sc_epi_leads vs TCGA22 DNAmeth LEUKOCYTE", "sc_pct_epi_leads", "tcga22_rho_meth_leuk", non_epi),
]:
    r = spearmanr(sub[col_sc], sub[col_tcga], nan_policy="omit")
    print(f"  {metric_name:66s}: rho = {r.statistic:+.3f} (P = {r.pvalue:.2e})")

# Design category comparison on DNAmeth Leukocyte Fraction for immune signatures!
im_lin = imm_only[imm_only["design_category"] == "Lineage_identity"]
im_shr = imm_only[imm_only["design_category"] == "Within_lineage_shared_pathway"]
p_mw_lk = mannwhitneyu(im_lin["tcga22_rho_meth_leuk"], im_shr["tcga22_rho_meth_leuk"]).pvalue
p_mw_lk_u = mannwhitneyu(im_lin["tcga12_unseen_rho_meth_leuk"], im_shr["tcga12_unseen_rho_meth_leuk"]).pvalue
p_mw_z = mannwhitneyu(im_lin["tcga22_rho_meth_leuk_zscore"], im_shr["tcga22_rho_meth_leuk_zscore"]).pvalue
print(f"\n  Immune Lineage_identity (n={len(im_lin)}) vs Within_lineage_shared_pathway (n={len(im_shr)}) on DNAmeth LEUKOCYTE FRAC:")
print(f"    22 carcinomas (midrank): {im_lin['tcga22_rho_meth_leuk'].median():+.3f} vs {im_shr['tcga22_rho_meth_leuk'].median():+.3f} (MW P={p_mw_lk:.2e})")
print(f"    12 UNSEEN     (midrank): {im_lin['tcga12_unseen_rho_meth_leuk'].median():+.3f} vs {im_shr['tcga12_unseen_rho_meth_leuk'].median():+.3f} (MW P={p_mw_lk_u:.2e})")
print(f"    22 carcinomas (z-score): {im_lin['tcga22_rho_meth_leuk_zscore'].median():+.3f} vs {im_shr['tcga22_rho_meth_leuk_zscore'].median():+.3f} (MW P={p_mw_z:.2e})")

print("\n  Spotlight signatures on TCGA 22 carcinomas (DNA ABSOLUTE purity | DNAmeth Leukocyte Fraction):")
spots = [
    "Bagaev_T_cells", "Bagaev_Macrophages", "Bagaev_CAF", "Bagaev_Neutrophil", "Fibroblast S03",
    "NeutIFN-15", "NeuMap_hPreNeu_cycle", "Fibroblast S05", "Fibroblast S06",
    "3CA_Fib_MP6_CellCycle", "Chu2023_CD8_Tstr_HSP", "3CA_CD8_MP10_HSP", "3CA_Mac_MP7_StressHSP",
    "3CA_Cancer_MP12_EMTI", "Bagaev_EMT",
]
for sp in spots:
    sub = df141[df141["signature"] == sp]
    if len(sub):
        r = sub.iloc[0]
        print(f"    {sp:28s} ({r['named_parent']:10s}): scEpi={100*r['sc_pct_epi_leads']:5.1f}% | DNA_Pur={r['tcga22_rho_pur']:+.3f} (13un={r['tcga12_unseen_rho_pur']:+.3f}, z={r['tcga22_rho_pur_zscore']:+.3f}) | DNAmeth_Leuk={r['tcga22_rho_meth_leuk']:+.3f} (13un={r['tcga12_unseen_rho_meth_leuk']:+.3f}, z={r['tcga22_rho_meth_leuk_zscore']:+.3f})")

# 5. Stratified Pruning Validation on TCGA (DNA purity, DNAmeth Leukocyte Fraction, AND Epithelial-anchor vs Parent-anchor gap!)
print("\n=== DIAGNOSTIC 3: PRUNING VALIDATION ON REAL PHYSICAL BULK TCGA (n=7,179 EPITHELIAL TUMORS) ===")
pr_rows = []
for _, r in pr_st.iterrows():
    s = r["signature"]
    if s not in pruned_genes or s not in all_sigs: continue
    parent = r["named_parent"]
    if parent == "epithelial": continue
    orig_ix = resolve_tcga(all_sigs[s]["genes"])
    prun_ix = resolve_tcga(pruned_genes[s])
    if len(orig_ix) < 3 or len(prun_ix) < 3: continue
    if set(orig_ix.tolist()) == set(prun_ix.tolist()):
        continue  # skip unchanged already-pure anchors!
    sc_o = pct_mat[orig_ix, :].mean(axis=0)
    sc_p = pct_mat[prun_ix, :].mean(axis=0)
    # Within-cancer medians across 22 epithelial carcinomas
    o_pur, p_pur, o_lk, p_lk, o_epiA, p_epiA, o_parA, p_parA = [], [], [], [], [], [], [], []
    o_pur_z, p_pur_z, o_lk_z, p_lk_z = [], [], [], []
    for ct in epi_cancers:
        idx = c_idx[ct]
        o_pur.append(spearmanr(sc_o[idx], pur_v[idx]).statistic)
        p_pur.append(spearmanr(sc_p[idx], pur_v[idx]).statistic)
        o_epiA.append(spearmanr(sc_o[idx], anchor_scores_pct["epi_canon"][idx]).statistic)
        p_epiA.append(spearmanr(sc_p[idx], anchor_scores_pct["epi_canon"][idx]).statistic)
        if parent in anchor_scores_pct:
            o_parA.append(spearmanr(sc_o[idx], anchor_scores_pct[parent][idx]).statistic)
            p_parA.append(spearmanr(sc_p[idx], anchor_scores_pct[parent][idx]).statistic)
        # z-score
        sub_o = expr_mat[orig_ix][:, idx]
        sub_p = expr_mat[prun_ix][:, idx]
        zo = ((sub_o - sub_o.mean(1, keepdims=True)) / np.maximum(sub_o.std(1, keepdims=True), 1e-6)).mean(0)
        zp = ((sub_p - sub_p.mean(1, keepdims=True)) / np.maximum(sub_p.std(1, keepdims=True), 1e-6)).mean(0)
        o_pur_z.append(spearmanr(zo, pur_v[idx]).statistic)
        p_pur_z.append(spearmanr(zp, pur_v[idx]).statistic)
        vl = np.isfinite(lk_v[idx])
        if vl.sum() >= 20:
            o_lk.append(spearmanr(sc_o[idx[vl]], lk_v[idx[vl]]).statistic)
            p_lk.append(spearmanr(sc_p[idx[vl]], lk_v[idx[vl]]).statistic)
            o_lk_z.append(spearmanr(zo[vl], lk_v[idx[vl]]).statistic)
            p_lk_z.append(spearmanr(zp[vl], lk_v[idx[vl]]).statistic)
    pan_row = pan_df[pan_df["signature"] == s].iloc[0]
    pr_rows.append(dict(
        signature=s, parent=parent, subtype=r["rescue_subtype"],
        sc_epi_leads=pan_row["pct_epi_leads"],
        n_orig=len(orig_ix), n_prun=len(prun_ix),
        o_pur=np.nanmedian(o_pur), p_pur=np.nanmedian(p_pur), d_pur=np.nanmedian(p_pur) - np.nanmedian(o_pur),
        o_pur_z=np.nanmedian(o_pur_z), p_pur_z=np.nanmedian(p_pur_z), d_pur_z=np.nanmedian(p_pur_z) - np.nanmedian(o_pur_z),
        o_lk=np.nanmedian(o_lk), p_lk=np.nanmedian(p_lk), d_lk=np.nanmedian(p_lk) - np.nanmedian(o_lk),
        o_lk_z=np.nanmedian(o_lk_z), p_lk_z=np.nanmedian(p_lk_z), d_lk_z=np.nanmedian(p_lk_z) - np.nanmedian(o_lk_z),
        o_epiA=np.nanmedian(o_epiA), p_epiA=np.nanmedian(p_epiA), d_epiA=np.nanmedian(p_epiA) - np.nanmedian(o_epiA),
        o_parA=np.nanmedian(o_parA), p_parA=np.nanmedian(p_parA), d_parA=np.nanmedian(p_parA) - np.nanmedian(o_parA),
    ))
pr_df = pd.DataFrame(pr_rows)
pr_df.to_csv(OUT / "tcga_pruning_deep_diagnostics.tsv", sep="\t", index=False)

for label, sub in [
    ("All actually-pruned non-epi cores", pr_df),
    ("State_preserving_rescue (n=14)", pr_df[pr_df["subtype"] == "State_preserving_rescue"]),
    ("Epithelial-contaminated failures (sc_epi_leads >= 0.25)", pr_df[pr_df["sc_epi_leads"] >= 0.25]),
    ("Immune State_preserving_rescue (T/Myel/B/Neut)", pr_df[(pr_df["subtype"] == "State_preserving_rescue") & (pr_df["parent"].isin(["T_NK","myeloid","B","Neutrophil"]))]),
    ("Immune Epi-contaminated (sc_epi_leads >= 0.25)", pr_df[(pr_df["sc_epi_leads"] >= 0.25) & (pr_df["parent"].isin(["T_NK","myeloid","B","Neutrophil"]))]),
]:
    if len(sub) < 3: continue
    p_dp = wilcoxon(sub["p_pur"], sub["o_pur"]).pvalue
    p_dpz = wilcoxon(sub["p_pur_z"], sub["o_pur_z"]).pvalue
    p_dl = wilcoxon(sub["p_lk"], sub["o_lk"]).pvalue
    p_dlz = wilcoxon(sub["p_lk_z"], sub["o_lk_z"]).pvalue
    p_de = wilcoxon(sub["p_epiA"], sub["o_epiA"]).pvalue
    p_da = wilcoxon(sub["p_parA"], sub["o_parA"]).pvalue
    print(f"\n  [{label}] (n={len(sub)}):")
    print(f"    DNA Purity (midrank):  {sub['o_pur'].median():+.3f} -> {sub['p_pur'].median():+.3f} (med d={sub['d_pur'].median():+.3f}, W P={p_dp:.3g})")
    print(f"    DNA Purity (z-score):  {sub['o_pur_z'].median():+.3f} -> {sub['p_pur_z'].median():+.3f} (med d={sub['d_pur_z'].median():+.3f}, W P={p_dpz:.3g})")
    print(f"    DNAmeth Leuk (midrk):  {sub['o_lk'].median():+.3f} -> {sub['p_lk'].median():+.3f} (med d={sub['d_lk'].median():+.3f}, W P={p_dl:.3g})")
    print(f"    DNAmeth Leuk (z-sc):   {sub['o_lk_z'].median():+.3f} -> {sub['p_lk_z'].median():+.3f} (med d={sub['d_lk_z'].median():+.3f}, W P={p_dlz:.3g})")
    print(f"    Epi-canon anchor rho:  {sub['o_epiA'].median():+.3f} -> {sub['p_epiA'].median():+.3f} (med d={sub['d_epiA'].median():+.3f}, W P={p_de:.3g})")
    print(f"    Parent-anchor rho:     {sub['o_parA'].median():+.3f} -> {sub['p_parA'].median():+.3f} (med d={sub['d_parA'].median():+.3f}, W P={p_da:.3g})")

print("\n  Top epithelial-contaminated pruned cores:")
sub_ec = pr_df[pr_df["sc_epi_leads"] >= 0.25].sort_values("d_pur")
for _, r in sub_ec.iterrows():
    print(f"    {r['signature']:28s} ({r['parent']:10s}, {r['subtype'][:12]:12s}, scEpi={100*r['sc_epi_leads']:4.0f}%): Pur {r['o_pur']:+.3f}->{r['p_pur']:+.3f} (z:{r['o_pur_z']:+.3f}->{r['p_pur_z']:+.3f}) | Leuk {r['o_lk']:+.3f}->{r['p_lk']:+.3f} (z:{r['o_lk_z']:+.3f}->{r['p_lk_z']:+.3f}) | ParAnc {r['o_parA']:+.3f}->{r['p_parA']:+.3f}")

# 6. Also summarize Experiment B TSVs cleanly!
print("\n=== DIAGNOSTIC 4: EXPERIMENT B (DECONVOLUTION RESCUE CEILING) SUMMARY ===")
for fname in ["granulocyte_tumors_deconv_ceiling.tsv", "brca24_physical_bulk_deconv_ceiling.tsv"]:
    bdf = pd.read_csv(OUT / fname, sep="\t")
    print(f"\n  File: {fname} (rows={len(bdf)}, cols={list(bdf.columns)})")
    if "tier" in bdf.columns:
        for tier in ["GREEN", "AMBER", "RED"]:
            t = bdf[bdf["tier"] == tier]
            if len(t) == 0: continue
            cols_show = [c for c in ["rho_direct_par_given_epi", "rho_bayes_par_given_epi", "rho_sub_par_given_epi", "rho_oracle_par_given_epi", "rho_direct_epi", "rho_bayes_epi"] if c in t.columns]
            vals = " | ".join(f"{c}={t[c].median():+.3f}" for c in cols_show)
            print(f"    {tier:6s} (n={len(t):3d}): {vals}")
print(f"\n[DONE] Total elapsed {time.time()-t0:.1f}s")
