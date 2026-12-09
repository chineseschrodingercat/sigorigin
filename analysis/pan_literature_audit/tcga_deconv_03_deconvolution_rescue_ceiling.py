"""Experiment B (Temp Sandbox): Outcome-Blind Bulk Deconvolution Rescue Ceiling
Benchmark across:
  1. 24 Real Matched Physical Bulk + scRNA-seq Primary Breast Tumors (GSE176078, strictly
     Breast-excluded 8-cancer reference — ZERO breast single cells in training!)
  2. 16 Matched Blood + Tumor Granulocyte-Inclusive Mixtures (11 CRC + 5 NSCLC, strictly
     leave-one-cancer-out reference) across all 140 signatures (including Neutrophil & NETs!).

Compares 4 strategies strictly outcome-blind:
  (A) Direct Bulk Scoring (midrank / log2 CPM)
  (B) LOCO Fidelity-Guided Pruning (held-out cancer excluded)
  (C) Outcome-Blind BayesPrism-Style Posterior Gene Allocation (using zero-scRNA NNLS f_hat
      AND oracle exact f_c upper bound!)
  (D) Outcome-Blind Subtractive Linear-Residual High-Res Deconvolution (CIBERSORTx HiRes / TCA style)

Evaluates TWO gold-standard ground truths in matched single-cell RNA-seq:
  1. Recovery of TRUE isolated parent-lineage intrinsic state across patients (rho vs true sc parent score)
  2. Residual malignant epithelial confounding (rho vs true sc epithelial intrinsic score)
"""
import importlib.util
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr, mannwhitneyu, wilcoxon

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "tcga_deconv_tcga_deconv"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "source code" / "public_release" / "tools" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

LINEAGES = oa_mod.LINEAGES  # Neutrophil, myeloid, epithelial, T_NK, B, stroma, other
SIX_LINS = LINEAGES[:6]
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

atlas  = ReferenceAtlas()
mem    = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
master = pd.read_csv(RES / "master_141sigs_multimodal_audit.tsv", sep="\t")
sig_genes = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}


def build_heldout_ref(exclude_cancer: str, common_genes: pd.Index):
    """Build strictly held-out 6-lineage CPM reference + row-scaled NNLS marker matrix."""
    tr_ci = [i for i, c in enumerate(atlas.cancers) if c != exclude_cancer]
    ref_cpm = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    ref_R   = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    for li, lname in enumerate(SIX_LINS):
        ci_sub = [i for i in tr_ci if (lname != "Neutrophil" or atlas.cancers[i] in GRAN_CANCERS)]
        ref_cpm[li] = np.nanmedian(atlas.cancer_cpm[ci_sub, li, :], axis=0)
        ref_R[li]   = np.nanmedian(atlas.cancer_R[ci_sub, li, :], axis=0)
    r_ix = atlas.genes.get_indexer(common_genes)
    R_sub  = np.nan_to_num(ref_cpm[:, r_ix], nan=0.0)
    RR_sub = np.nan_to_num(ref_R[:, r_ix], nan=0.0)
    # Normalize reference rows to 1e6 CPM over common_genes
    R_cpm = 1e6 * R_sub / np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)
    marker_set = set()
    for li in range(6):
        cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 20.0))[0]
        top_i = cand[np.argsort(-RR_sub[li, cand])[:40]]
        marker_set.update(top_i.tolist())
    m_ix = np.array(sorted(marker_set), dtype=int)
    A = R_cpm[:, m_ix].T
    rscale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
    return R_cpm, RR_sub, m_ix, A / rscale, rscale


def deconvolve_cohort(bulk_cpm: np.ndarray, ref_cpm: np.ndarray, f_hat: np.ndarray, par_idx: int):
    """
    bulk_cpm : (N, G) linear CPM of bulk tumors
    ref_cpm  : (6, G) training-only 6-lineage reference CPM
    f_hat    : (N, 6) estimated lineage RNA fractions per tumor
    Returns:
      E_bayes : (N, G) BayesPrism-style posterior expected per-cell expression of parent par_idx
      E_sub   : (N, G) Subtractive linear-residual high-res expression of parent par_idx (TCA/HiRes style)
    """
    N, G = bulk_cpm.shape
    # 1. BayesPrism-style multiplicative posterior per-cell expectation:
    #    E_{i,g,c} = Y_{i,g} * mu_{c,g} / sum_k (f_{i,k} * mu_{k,g})
    denom = f_hat @ ref_cpm + 1e-6  # (N, G)
    E_bayes = bulk_cpm * (ref_cpm[par_idx][None, :] / denom)

    # 2. Subtractive linear-residual HiRes/TCA deconvolution (fit ridge-regularized cohort mean profile mu_hat on bulk):
    #    Solve min_M || F M - Y ||_F^2 + lam || M - ref_cpm ||_F^2  (Empirical Bayes ridge shrinkage toward ref_cpm!)
    lam = 0.05 * N
    FtF = f_hat.T @ f_hat + lam * np.eye(6)
    rhs = f_hat.T @ bulk_cpm + lam * ref_cpm
    mu_eb = np.maximum(np.linalg.solve(FtF, rhs), 0.0)  # (6, G)
    # Subtract estimated non-parent bulk contribution, divide by parent fraction (floored at 0.02 to avoid division blowup)
    other_idx = [k for k in range(6) if k != par_idx]
    bg_other = f_hat[:, other_idx] @ mu_eb[other_idx, :]
    f_par_safe = np.maximum(f_hat[:, par_idx:par_idx + 1], 0.02)
    E_sub = np.maximum(bulk_cpm - bg_other, 0.0) / f_par_safe
    return E_bayes, E_sub


def partial_spearman(x, y, z):
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 8:
        return np.nan
    rx, ry, rz = rankdata(x[mask]), rankdata(y[mask]), rankdata(z[mask])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    if np.std(rz) < 1e-12:
        return float(np.corrcoef(rx, ry)[0, 1])
    bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(bx) < 1e-12 or np.std(by) < 1e-12:
        return np.nan
    return float(np.corrcoef(bx, by)[0, 1])


def score_log2_mean(mat_cpm: np.ndarray, ix: np.ndarray) -> np.ndarray:
    return np.log2(1.0 + np.maximum(mat_cpm[:, ix], 0.0)).mean(axis=1)


# =====================================================================
# PART 1: REAL PHYSICAL BULK RNA-SEQ BRCA24 (GSE176078, n = 24)
# =====================================================================
print("=== PART 1: REAL PHYSICAL BULK BRCA24 (GSE176078, n = 24, Breast-excluded ref) ===", flush=True)
bulk_df = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
if not bulk_df.index.is_unique:
    bulk_df = bulk_df.groupby(bulk_df.index).sum()
d_sc = np.load(PAN / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
sc_genes = pd.Index(d_sc["genes"].astype(str))
sc_pats  = [str(k[1]) for k in d_sc["keys"]]
sc_arr   = d_sc["counts"]  # (26, 7, G_sc)

common_pats = sorted(set(bulk_df.columns).intersection(sc_pats))
common_genes = pd.Index(sorted(set(bulk_df.index.astype(str)).intersection(sc_genes).intersection(atlas.genes)))
s_ix = sc_genes.get_indexer(common_genes)
pat_to_si = {p: i for i, p in enumerate(sc_pats)}

bulk_raw = np.nan_to_num(bulk_df.loc[common_genes, common_pats].to_numpy(dtype=np.float64).T, nan=0.0)  # (24, G)
bulk_cpm = 1e6 * bulk_raw / np.maximum(bulk_raw.sum(axis=1, keepdims=True), 1.0)
sc_mat   = np.stack([sc_arr[pat_to_si[p]][:, s_ix] for p in common_pats], axis=0).astype(np.float64)  # (24, 7, G)
tot_umi  = sc_mat.sum(axis=2)  # (24, 7)
true_f6  = tot_umi[:, :6] / np.maximum(tot_umi[:, :6].sum(axis=1, keepdims=True), 1.0)
sc_lin_cpm = np.zeros((24, 6, len(common_genes)), dtype=np.float64)
for li in range(6):
    sc_lin_cpm[:, li, :] = 1e6 * sc_mat[:, li, :] / np.maximum(tot_umi[:, li:li + 1], 1.0)

ref_cpm_br, ref_R_br, m_ix_br, A_norm_br, rscale_br = build_heldout_ref("Breast", common_genes)

# Estimate zero-scRNA NNLS f_hat for each of the 24 real physical bulk breast tumors!
fhat_br = np.zeros((24, 6), dtype=np.float64)
for i in range(24):
    w, _ = nnls(A_norm_br, bulk_cpm[i, m_ix_br] / rscale_br[:, 0])
    if w.sum() > 0:
        fhat_br[i] = w / w.sum()

print("  BRCA24 patient-level zero-scRNA NNLS f_hat vs true scRNA f_c correlation:")
for li, ln in enumerate(SIX_LINS):
    if true_f6[:, li].sum() > 0:
        r_f = spearmanr(fhat_br[:, li], true_f6[:, li]).statistic
        print(f"    {ln:10s}: med f_hat={fhat_br[:, li].mean()*100:5.1f}% vs true={true_f6[:, li].mean()*100:5.1f}% | patient rho={r_f:+.3f}")

# Precompute deconvolved matrices for all 4 non-epithelial non-neutrophil lineages present in BRCA24
deconv_br_nnls = {}
deconv_br_orac = {}
for par in ["T_NK", "B", "myeloid", "stroma"]:
    pi = SIX_LINS.index(par)
    deconv_br_nnls[par] = deconvolve_cohort(bulk_cpm, ref_cpm_br, fhat_br, pi)
    deconv_br_orac[par] = deconvolve_cohort(bulk_cpm, ref_cpm_br, true_f6, pi)

# Score all non-epithelial non-neutrophil signatures in BRCA24
rows_br = []
epi_idx = SIX_LINS.index("epithelial")
for _, mrow in master.iterrows():
    sig = mrow["signature"]
    par = mrow["named_parent"]
    if par not in ("T_NK", "B", "myeloid", "stroma"):
        continue
    pi = SIX_LINS.index(par)
    ix = np.array(sorted({int(common_genes.get_loc(g if g in common_genes else HGNC_ALIAS_MAP.get(g, g)))
                          for g in sig_genes[sig]
                          if (g if g in common_genes else HGNC_ALIAS_MAP.get(g, g)) in common_genes}), dtype=int)
    if len(ix) < 2:
        continue
    valid = (tot_umi[:, pi] > 0) & (tot_umi[:, epi_idx] > 0)
    if valid.sum() < 12:
        continue
    # True scRNA parent molecular share in BRCA24
    mol_par = sc_mat[valid, pi, :][:, ix].sum(axis=1)
    mol_tot = sc_mat[valid, :, :][:, :, ix].sum(axis=(1, 2))
    med_sc_mol = float(np.nanmedian(mol_par / np.maximum(mol_tot, 1.0)))
    tl_brca = "GREEN" if med_sc_mol >= 0.50 else ("AMBER" if med_sc_mol >= 0.20 else "RED")

    # Gold-standard TRUE isolated parent-lineage intrinsic score & TRUE epithelial score in matched scRNA
    y_true_par = score_log2_mean(sc_lin_cpm[valid, pi, :], ix)
    y_true_epi = score_log2_mean(sc_lin_cpm[valid, epi_idx, :], ix)

    # 4 Bulk estimators (all strictly Breast-excluded!)
    s_direct = score_log2_mean(bulk_cpm[valid], ix)
    Eb_nn, Es_nn = deconv_br_nnls[par]
    Eb_or, Es_or = deconv_br_orac[par]
    s_bayes_nn = score_log2_mean(Eb_nn[valid], ix)
    s_sub_nn   = score_log2_mean(Es_nn[valid], ix)
    s_bayes_or = score_log2_mean(Eb_or[valid], ix)
    s_sub_or   = score_log2_mean(Es_or[valid], ix)

    # Breast-excluded pruned core (genes with ref_R_br[pi] >= 3.0)
    kept_ix = ix[ref_R_br[pi, ix] >= 3.0]
    s_pruned = score_log2_mean(bulk_cpm[valid], kept_ix) if len(kept_ix) >= 5 else None

    rows_br.append(dict(
        signature=sig, named_parent=par, design_type=mrow["design_type"],
        n_genes=len(ix), n_kept_pruned=len(kept_ix), brca_sc_mol_share=med_sc_mol, tl_brca=tl_brca,
        rho_direct_par=float(spearmanr(s_direct, y_true_par).statistic),
        rho_bayes_nn_par=float(spearmanr(s_bayes_nn, y_true_par).statistic),
        rho_sub_nn_par=float(spearmanr(s_sub_nn, y_true_par).statistic),
        rho_bayes_or_par=float(spearmanr(s_bayes_or, y_true_par).statistic),
        rho_sub_or_par=float(spearmanr(s_sub_or, y_true_par).statistic),
        rho_pruned_par=float(spearmanr(s_pruned, y_true_par).statistic) if s_pruned is not None else np.nan,
        rho_direct_epi=float(spearmanr(s_direct, y_true_epi).statistic),
        rho_bayes_nn_epi=float(spearmanr(s_bayes_nn, y_true_epi).statistic),
        rho_sub_nn_epi=float(spearmanr(s_sub_nn, y_true_epi).statistic),
        rho_pruned_epi=float(spearmanr(s_pruned, y_true_epi).statistic) if s_pruned is not None else np.nan,
        prho_direct_par_ctrl_epi=partial_spearman(s_direct, y_true_par, y_true_epi),
        prho_bayes_nn_par_ctrl_epi=partial_spearman(s_bayes_nn, y_true_par, y_true_epi),
        prho_sub_nn_par_ctrl_epi=partial_spearman(s_sub_nn, y_true_par, y_true_epi),
        prho_sub_or_par_ctrl_epi=partial_spearman(s_sub_or, y_true_par, y_true_epi),
        # Also evaluate recovery of parent TOTAL contribution (abundance * intrinsic = log2 CPM of parent pool)
        rho_direct_tot_par=float(spearmanr(s_direct, np.log2(1.0 + np.maximum(sc_mat[valid, pi, :][:, ix].sum(axis=1) / np.maximum(tot_umi[valid].sum(axis=1), 1.0) * 1e6, 0.0))).statistic),
        rho_bayes_nn_tot_par=float(spearmanr(np.log2(1.0 + np.maximum((Eb_nn[valid][:, ix] * fhat_br[valid, pi:pi+1]).mean(axis=1), 0.0)), np.log2(1.0 + np.maximum(sc_mat[valid, pi, :][:, ix].sum(axis=1) / np.maximum(tot_umi[valid].sum(axis=1), 1.0) * 1e6, 0.0))).statistic),
        rho_direct_f=float(spearmanr(s_direct, true_f6[valid, pi]).statistic),
        rho_pruned_f=float(spearmanr(s_pruned, true_f6[valid, pi]).statistic) if s_pruned is not None else np.nan,
    ))

df_br = pd.DataFrame(rows_br)
df_br.to_csv(OUT / "brca24_physical_bulk_deconv_ceiling.tsv", sep="\t", index=False)

print(f"\n  BRCA24 Real Physical Bulk Deconvolution Ceiling (n={len(df_br)} non-epi TME signatures):")
print(f"    Eq.(1) mol share vs BayesPost recovery: rho = {spearmanr(df_br['brca_sc_mol_share'], df_br['rho_bayes_nn_par']).statistic:+.3f} (P={spearmanr(df_br['brca_sc_mol_share'], df_br['rho_bayes_nn_par']).pvalue:.2e})")
print(f"    Eq.(1) mol share vs SubHiRes recovery:  rho = {spearmanr(df_br['brca_sc_mol_share'], df_br['rho_sub_nn_par']).statistic:+.3f} (P={spearmanr(df_br['brca_sc_mol_share'], df_br['rho_sub_nn_par']).pvalue:.2e})")
print(f"    Eq.(1) mol share vs Oracle-f BayesPost: rho = {spearmanr(df_br['brca_sc_mol_share'], df_br['rho_bayes_or_par']).statistic:+.3f}")
for tl in ["GREEN", "AMBER", "RED"]:
    g = df_br[df_br["tl_brca"] == tl]
    print(f"    [{tl:5s} n={len(g):2d}] Raw par rho: Dir={g['rho_direct_par'].median():+.3f} Bayes={g['rho_bayes_nn_par'].median():+.3f} Sub={g['rho_sub_nn_par'].median():+.3f} | PARTIAL par|epi: Dir={g['prho_direct_par_ctrl_epi'].median():+.3f} Bayes={g['prho_bayes_nn_par_ctrl_epi'].median():+.3f} Sub={g['prho_sub_nn_par_ctrl_epi'].median():+.3f} SubOr={g['prho_sub_or_par_ctrl_epi'].median():+.3f} | Epi={g['rho_direct_epi'].median():+.3f}->{g['rho_bayes_nn_epi'].median():+.3f} | f_c={g['rho_direct_f'].median():+.3f}")

# Specifically check Unrescuable RED vs Rescuable RED vs GREEN!
red_unresc = df_br[(df_br["tl_brca"] == "RED") & (df_br["n_kept_pruned"] < 5)]
print(f"\n    [UNRESCUABLE RED, n={len(red_unresc)}]: PARTIAL par|epi: Dir={red_unresc['prho_direct_par_ctrl_epi'].median():+.3f} | Bayes={red_unresc['prho_bayes_nn_par_ctrl_epi'].median():+.3f} | Sub={red_unresc['prho_sub_nn_par_ctrl_epi'].median():+.3f} | Sub(Oracle)={red_unresc['prho_sub_or_par_ctrl_epi'].median():+.3f} || Epi confound: Dir={red_unresc['rho_direct_epi'].median():+.3f}, Bayes={red_unresc['rho_bayes_nn_epi'].median():+.3f}")
print("    Key BRCA24 physical bulk spotlights (Direct vs BayesPost vs SubHiRes):")
for s in ["Bagaev_T_cells", "Bagaev_Macrophages", "Fibroblast S03", "Fibroblast S05", "3CA_Fib_MP6_CellCycle", "Chu2023_CD8_Tstr_HSP", "Chu2023_CD8_Tisg_IFN", "Monocyte/macrophage S05"]:
    r = df_br[df_br["signature"] == s]
    if len(r) == 0: continue
    r = r.iloc[0]
    print(f"      {s:25s} [{r['tl_brca']:5s} mol={r['brca_sc_mol_share']*100:4.1f}%]: par|epi Dir={r['prho_direct_par_ctrl_epi']:+.2f} Bayes={r['prho_bayes_nn_par_ctrl_epi']:+.2f} Sub={r['prho_sub_nn_par_ctrl_epi']:+.2f} | epi Dir={r['rho_direct_epi']:+.2f} Bayes={r['rho_bayes_nn_epi']:+.2f} Sub={r['rho_sub_nn_epi']:+.2f}")

# =====================================================================
# PART 2: GRANULOCYTE-INCLUSIVE CRC + NSCLC PAIRED TUMOR DECONV CEILING
# =====================================================================
print("\n=== PART 2: GRANULOCYTE-INCLUSIVE TUMORS (CRC n=11 + Salcher NSCLC n=17, LOCO ref) ===", flush=True)
all_samples = oa_mod.load_all_cohorts()
gran_rows = []
for co_name, cancer_name in [("CRC", "CRC"), ("NSCLC_Salcher", "NSCLC")]:
    samps = [(pat, gi, mat) for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items())
             if co == co_name and tis == "tumor"]
    gi = samps[0][1]
    cg = pd.Index(sorted(set(gi).intersection(atlas.genes)))
    g_pos = gi.get_indexer(cg)
    N = len(samps)
    sc_m = np.stack([s[2][:, g_pos].astype(np.float64) for s in samps], axis=0)  # (N, 7, G)
    tot_u = sc_m.sum(axis=2)  # (N, 7)
    bulk_raw_c = sc_m.sum(axis=1)  # (N, G)
    bulk_cpm_c = 1e6 * bulk_raw_c / np.maximum(bulk_raw_c.sum(axis=1, keepdims=True), 1.0)
    true_f6_c = tot_u[:, :6] / np.maximum(tot_u[:, :6].sum(axis=1, keepdims=True), 1.0)
    sc_lin_c = np.zeros((N, 6, len(cg)), dtype=np.float64)
    for li in range(6):
        sc_lin_c[:, li, :] = 1e6 * sc_m[:, li, :] / np.maximum(tot_u[:, li:li + 1], 1.0)

    ref_cpm_c, ref_R_c, m_ix_c, A_norm_c, rscale_c = build_heldout_ref(cancer_name, cg)
    fhat_c = np.zeros((N, 6), dtype=np.float64)
    for i in range(N):
        w, _ = nnls(A_norm_c, bulk_cpm_c[i, m_ix_c] / rscale_c[:, 0])
        if w.sum() > 0:
            fhat_c[i] = w / w.sum()

    dec_nn = {par: deconvolve_cohort(bulk_cpm_c, ref_cpm_c, fhat_c, SIX_LINS.index(par)) for par in SIX_LINS}
    dec_or = {par: deconvolve_cohort(bulk_cpm_c, ref_cpm_c, true_f6_c, SIX_LINS.index(par)) for par in SIX_LINS}

    for _, mrow in master.iterrows():
        sig = mrow["signature"]
        par = mrow["named_parent"]
        if par not in SIX_LINS or par == "epithelial":
            continue
        pi = SIX_LINS.index(par)
        ix = np.array(sorted({int(cg.get_loc(g if g in cg else HGNC_ALIAS_MAP.get(g, g)))
                              for g in sig_genes[sig]
                              if (g if g in cg else HGNC_ALIAS_MAP.get(g, g)) in cg}), dtype=int)
        if len(ix) < 2: continue
        valid = (tot_u[:, pi] > 0) & (tot_u[:, epi_idx] > 0)
        if valid.sum() < 8: continue
        mol_par = sc_m[valid, pi, :][:, ix].sum(axis=1)
        mol_tot = sc_m[valid, :, :][:, :, ix].sum(axis=(1, 2))
        med_mol = float(np.nanmedian(mol_par / np.maximum(mol_tot, 1.0)))
        tl = "GREEN" if med_mol >= 0.50 else ("AMBER" if med_mol >= 0.20 else "RED")
        y_par = score_log2_mean(sc_lin_c[valid, pi, :], ix)
        y_epi = score_log2_mean(sc_lin_c[valid, epi_idx, :], ix)
        s_dir = score_log2_mean(bulk_cpm_c[valid], ix)
        Eb_nn, Es_nn = dec_nn[par]
        Eb_or, Es_or = dec_or[par]
        s_bn, s_sn = score_log2_mean(Eb_nn[valid], ix), score_log2_mean(Es_nn[valid], ix)
        s_bo, s_so = score_log2_mean(Eb_or[valid], ix), score_log2_mean(Es_or[valid], ix)
        gran_rows.append(dict(
            cohort=co_name, signature=sig, named_parent=par, design_type=mrow["design_type"],
            med_mol_share=med_mol, tl=tl,
            rho_direct=float(spearmanr(s_dir, y_par).statistic),
            rho_bayes_nn=float(spearmanr(s_bn, y_par).statistic),
            rho_sub_nn=float(spearmanr(s_sn, y_par).statistic),
            rho_bayes_or=float(spearmanr(s_bo, y_par).statistic),
            rho_sub_or=float(spearmanr(s_so, y_par).statistic),
            prho_direct=partial_spearman(s_dir, y_par, y_epi),
            prho_bayes_nn=partial_spearman(s_bn, y_par, y_epi),
            prho_sub_nn=partial_spearman(s_sn, y_par, y_epi),
            prho_sub_or=partial_spearman(s_so, y_par, y_epi),
            rho_epi_direct=float(spearmanr(s_dir, y_epi).statistic),
            rho_epi_bayes_nn=float(spearmanr(s_bn, y_epi).statistic),
            rho_epi_sub_nn=float(spearmanr(s_sn, y_epi).statistic),
        ))

df_gr = pd.DataFrame(gran_rows)
df_gr.to_csv(OUT / "granulocyte_tumors_deconv_ceiling.tsv", sep="\t", index=False)

print(f"  Granulocyte-inclusive CRC + Salcher NSCLC (n={len(df_gr)} cohort-signature pairs, LOCO ref):")
print(f"    Eq.(1) mol share vs BayesPost(NNLS) intrinsic recovery: rho = {spearmanr(df_gr['med_mol_share'], df_gr['rho_bayes_nn']).statistic:+.3f} (P={spearmanr(df_gr['med_mol_share'], df_gr['rho_bayes_nn']).pvalue:.2e})")
print(f"    Eq.(1) mol share vs SubHiRes(NNLS) intrinsic recovery:  rho = {spearmanr(df_gr['med_mol_share'], df_gr['rho_sub_nn']).statistic:+.3f} (P={spearmanr(df_gr['med_mol_share'], df_gr['rho_sub_nn']).pvalue:.2e})")
for tl in ["GREEN", "AMBER", "RED"]:
    g = df_gr[df_gr["tl"] == tl]
    print(f"    [{tl:5s} n={len(g):3d}] Raw par: Dir={g['rho_direct'].median():+.3f} Bayes={g['rho_bayes_nn'].median():+.3f} Sub={g['rho_sub_nn'].median():+.3f} SubOr={g['rho_sub_or'].median():+.3f} | PARTIAL par|epi: Dir={g['prho_direct'].median():+.3f} Bayes={g['prho_bayes_nn'].median():+.3f} Sub={g['prho_sub_nn'].median():+.3f} SubOr={g['prho_sub_or'].median():+.3f} | Epi: Dir={g['rho_epi_direct'].median():+.3f}->{g['rho_epi_bayes_nn'].median():+.3f}")
# Neutrophil spotlight!
neut_gr = df_gr[df_gr["named_parent"] == "Neutrophil"]
print("\n  Neutrophil signature deconvolution ceiling (CRC + Salcher NSCLC):")
for s in ["Bagaev_Neutrophil_signature", "Neutrophil abundance", "Danaher_Neutrophils", "NeutIFN-15", "NeuMap_hIFN_top20", "NeuMap_hPreNeu_cycle_top20"]:
    g = neut_gr[neut_gr["signature"] == s]
    if len(g) == 0: continue
    print(f"    {s:28s}: mol={g['med_mol_share'].mean()*100:4.1f}% | Direct={g['rho_direct'].mean():+.3f} | BayesPost(NNLS)={g['rho_bayes_nn'].mean():+.3f} | SubHiRes(NNLS)={g['rho_sub_nn'].mean():+.3f} | SubHiRes(Oracle)={g['rho_sub_or'].mean():+.3f}")

print(f"\n[DONE] Deconvolution rescue ceiling benchmark completed in {time.time()-t0:.1f}s!", flush=True)
