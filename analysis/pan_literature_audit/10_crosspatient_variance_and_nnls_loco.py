"""Step 1 Editorial-Upgrade Computational Verification Suite:
  1. Kill-Shot 1: State-Preservation vs Lineage-Abundance Collapse Audit across all 36 pruned cores
     (and 24 rescued cores) strictly inside parent-lineage single-cell pseudobulks + clinical ICB AUC
     across IMvigor210 (n=298) and all 9 pretreatment clinical cohorts (n=819).
  2. Kill-Shot 2: Cross-Patient GSVA / Standardized-Z Variance Attribution Bridge across 8 scRNA cancers
     (n=134 primary tumors) and 24 matched physical bulk-scRNA breast tumors (GSE176078), proving how
     Eq. (1) within-sample molecular share tracks cross-patient parent variance share & ablation impact.
  3. Kill-Shot 3: Zero-scRNA Bulk-Deconvolved f_hat LOCO Benchmark (NNLS against strictly 8-cancer
     training reference) + real physical bulk BRCA24 f_hat deconvolution + exact GREEN sensitivity/PPV.
  4. Technical Audits:
     - Exact linear-TPM outlier diagnosis of NB-GSVA sign flips in Fig. 3a (Bagaev_T_cells & TLS/B-cell).
     - Epithelial/stromal-augmented NNLS neutrophil simulation control in IMvigor210 (resolving LM22
       zero-fit inversion from 0.004!).
     - PDAC_Steele & Bladder 'other' cell-class breakdown (Unassigned vs ambient-keratin Conflicting).
"""
import importlib.util
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
CODE = ROOT / "source code"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)

spec_oa = importlib.util.spec_from_file_location("oa_audit", CODE / "pan_literature_audit" / "03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

LINEAGES = oa_mod.LINEAGES
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

all_samples = oa_mod.load_all_cohorts()
mem_df = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
cat_df = pd.read_csv(RES / "oa_compendium_catalog.tsv", sep="\t")
sp_df  = pd.read_csv(RES / "loco_loco_pruning_summary.tsv", sep="\t")
fold_df = pd.read_csv(RES / "loco_loco_pruning_by_fold.tsv", sep="\t")
loco_df = pd.read_csv(RES / "loco_loco_traffic_light_9cancers.tsv", sep="\t")
master_df = pd.read_csv(RES / "master_141sigs_multimodal_audit.tsv", sep="\t")

sig_genes_map = {s: g["gene"].astype(str).tolist() for s, g in mem_df.groupby("signature")}

# Canonical pan-lineage abundance anchors (all high-specificity identity anchors)
ANCHOR_MAP = {
    "T_NK": "Bagaev_T_cells",
    "myeloid": "Bagaev_Macrophages",
    "stroma": "Bagaev_CAF",
    "B": "Bagaev_B_cells",
    "Neutrophil": "Bagaev_Neutrophil_signature",
}


def log2_cpm(vec, tot):
    if tot <= 0:
        return np.zeros_like(vec, dtype=np.float64)
    return np.log2(1.0 + (vec / tot) * 1e6)


def zscore_matrix(X):
    """Cross-patient z-score (samples x genes)."""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (X - mu) / sd


def partial_spearman(x, y, z):
    """Rank-based partial Spearman correlation between x and y controlling for z."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 8:
        return np.nan
    rx, ry, rz = rankdata(x[mask]), rankdata(y[mask]), rankdata(z[mask])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    if np.std(rz) < 1e-12:
        return float(spearmanr(rx, ry).statistic)
    rxy = np.corrcoef(rx, ry)[0, 1]
    rxz = np.corrcoef(rx, rz)[0, 1]
    ryz = np.corrcoef(ry, rz)[0, 1]
    denom = np.sqrt(max(1e-12, (1.0 - rxz**2) * (1.0 - ryz**2)))
    return float((rxy - rxz * ryz) / denom)


# =====================================================================
# 1. KILL-SHOT 1: STATE-PRESERVATION vs LINEAGE-ABUNDANCE COLLAPSE
# =====================================================================
print("\n=== 1. KILL-SHOT 1: PRUNING STATE-PRESERVATION vs LINEAGE-ABUNDANCE COLLAPSE ===", flush=True)

# Organize primary tumor matrices by cancer
tum_by_cancer = {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items()):
    if tis != "tumor":
        continue
    tum_by_cancer.setdefault(cancer, []).append((co, pat, gi, mat, tot_umi))

# Load IMvigor210 (n=298) via crc9.full_imvigor()
imv_pheno, imv_tpm, _ = crc9.full_imvigor()
imv_ev = imv_pheno.source_response.isin(["CR", "PR", "SD", "PD"])
imv_expr = imv_tpm.loc[:, imv_ev]
imv_log = np.log2(1.0 + imv_expr.to_numpy(dtype=np.float64)).T  # (298, n_genes)
imv_genes = pd.Index(imv_expr.index.astype(str))
imv_z = zscore_matrix(imv_log)
imv_y = imv_pheno.loc[imv_ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()

# Identify all 68 failing signatures & 36 pruned cores (and the 24 rescued cores)
failing_68 = sp_df[(sp_df["orig_pct_leads"] < 0.50) & (sp_df["n_genes_orig"] >= 6)].copy()
pruned_36 = failing_68[failing_68["status"] == "RESCUABLE"].copy()

bundle = np.load(RES / "sigorigin_pancancer_ref_bundle.npz", allow_pickle=True)
b_genes = pd.Index(bundle["genes"].astype(str))
b_cancers = list(bundle["cancers"].astype(str))
b_cpm = bundle["cancer_cpm"]      # (9, 7, G)
b_R   = bundle["cancer_R"]        # (9, 7, G)
b_medf = bundle["cancer_med_f"]   # (9, 7)

def get_heldout_pruned_genes(sig_genes, par, held_out_cancer, r_min=3.0):
    li = LINEAGES.index(par)
    tr_c = [j for j, c in enumerate(b_cancers) if c != held_out_cancer and (par != "Neutrophil" or c in GRAN_CANCERS)]
    ix = b_genes.get_indexer(sig_genes)
    kept = []
    for g, p in zip(sig_genes, ix):
        if p < 0: continue
        vals = b_R[tr_c, li, p]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if len(vals) > 0 and float(np.median(vals)) >= r_min:
            kept.append(g)
    return kept

state_rows = []
for _, row in pruned_36.iterrows():
    sig = row["signature"]
    par = row["named_parent"]
    p_idx = LINEAGES.index(par)
    orig_genes = sig_genes_map[sig]
    pruned_genes = [g for g in str(row["consensus_kept_genes"]).split(";") if g]
    dropped_genes = [g for g in orig_genes if g not in set(pruned_genes)]
    anchor_sig = ANCHOR_MAP.get(par)
    anchor_genes = sig_genes_map[anchor_sig] if anchor_sig else []

    # Strictly within-parent single-cell evaluation across all cancers with >=5 tumors having >=500 parent UMIs
    rho_op_list, rho_pd_list, rho_pa_list, prho_op_ctrl_a_list = [], [], [], []
    eval_cancers = sorted(GRAN_CANCERS) if par == "Neutrophil" else sorted(tum_by_cancer.keys())
    for canc in eval_cancers:
        recs = tum_by_cancer[canc]
        # Build parent-only log2-CPM scores per tumor (within-cancer cohort!)
        s_orig, s_prun, s_drop, s_anch = [], [], [], []
        for co, pat, gi, mat, tot_umi in recs:
            if tot_umi[p_idx] < 500:
                continue
            # Use within-parent midrank percentile (scale-invariant, zero depth/mean confounding!)
            ranks_p = rankdata(mat[p_idx], method="average") / len(gi)
            def mean_g(gl):
                ix = np.unique(gi.get_indexer(gl)); ix = ix[ix >= 0]
                return float(ranks_p[ix].mean()) if len(ix) >= 2 else np.nan
            s_orig.append(mean_g(orig_genes))
            s_prun.append(mean_g(pruned_genes))
            s_drop.append(mean_g(dropped_genes))
            s_anch.append(mean_g(anchor_genes))
        if len(s_orig) < 5:
            continue
        so, sp_, sd_, sa = np.array(s_orig), np.array(s_prun), np.array(s_drop), np.array(s_anch)
        m1 = np.isfinite(so) & np.isfinite(sp_)
        if m1.sum() >= 5 and np.std(so[m1]) > 1e-12 and np.std(sp_[m1]) > 1e-12:
            rho_op_list.append(float(spearmanr(so[m1], sp_[m1]).statistic))
        m2 = np.isfinite(sp_) & np.isfinite(sd_)
        if m2.sum() >= 5 and np.std(sp_[m2]) > 1e-12 and np.std(sd_[m2]) > 1e-12:
            rho_pd_list.append(float(spearmanr(sp_[m2], sd_[m2]).statistic))
        m3 = np.isfinite(sp_) & np.isfinite(sa)
        if m3.sum() >= 5 and np.std(sp_[m3]) > 1e-12 and np.std(sa[m3]) > 1e-12:
            rho_pa_list.append(float(spearmanr(sp_[m3], sa[m3]).statistic))
        pr_val = partial_spearman(so, sp_, sa)
        if np.isfinite(pr_val):
            prho_op_ctrl_a_list.append(pr_val)

    # IMvigor210 (strictly Bladder-held-out pruned genes!)
    bl_pruned = get_heldout_pruned_genes(orig_genes, par, "Bladder", r_min=3.0)
    if len(bl_pruned) < 5:
        bl_pruned = pruned_genes
    bl_dropped = [g for g in orig_genes if g not in set(bl_pruned)]

    def imv_score(gl):
        ix = np.unique(imv_genes.get_indexer(gl)); ix = ix[ix >= 0]
        return imv_z[:, ix].mean(axis=1) if len(ix) >= 2 else np.full(len(imv_y), np.nan)

    sc_orig_imv = imv_score(orig_genes)
    sc_prun_imv = imv_score(bl_pruned)
    sc_drop_imv = imv_score(bl_dropped)
    sc_anch_imv = imv_score(anchor_genes)

    auc_orig_imv = float(roc_auc_score(imv_y, sc_orig_imv)) if np.all(np.isfinite(sc_orig_imv)) else np.nan
    auc_prun_imv = float(roc_auc_score(imv_y, sc_prun_imv)) if np.all(np.isfinite(sc_prun_imv)) else np.nan
    rho_imv_pa = float(spearmanr(sc_prun_imv, sc_anch_imv).statistic) if (np.all(np.isfinite(sc_prun_imv)) and np.all(np.isfinite(sc_anch_imv))) else np.nan
    rho_imv_pd = float(spearmanr(sc_prun_imv, sc_drop_imv).statistic) if (np.all(np.isfinite(sc_prun_imv)) and np.all(np.isfinite(sc_drop_imv))) else np.nan

    med_rho_op = float(np.nanmedian(rho_op_list)) if rho_op_list else np.nan
    med_rho_pd = float(np.nanmedian(rho_pd_list)) if rho_pd_list else np.nan
    med_rho_pa = float(np.nanmedian(rho_pa_list)) if rho_pa_list else np.nan
    med_prho   = float(np.nanmedian(prho_op_ctrl_a_list)) if prho_op_ctrl_a_list else np.nan

    is_rescued_mol20 = bool(row["pruned_med_mol"] >= 0.20)
    was_actually_pruned = bool((len(pruned_genes) < len(orig_genes)) and (row["pruned_pct_leads"] - row["orig_pct_leads"] > 0.01))
    # Honest 3-way taxonomy among the 24 mol>=20% cores:
    #  1) Already_pure_identity: >=85% genes kept & <=1 pp gain (e.g. Neutrophil abundance 15->15g, Danaher 7->7g)
    #  2) State_preserving_screen_pass: genuinely pruned core stays coherent with dropped state genes INSIDE parent
    #     (within_parent_rho_pruned_vs_dropped >= 0.30 AND partial_rho controlling for anchor >= 0.50;
    #     note that canonical pathway-gene retention must still be verified manually per signature)
    #  3) Lineage_abundance_collapse: genuinely pruned core improves lineage purity (mol>=20%), but decouples
    #     from dropped state genes inside parent (rho_pd < 0.30) or fails anchor-adjusted partial correlation (< 0.50)
    if not is_rescued_mol20:
        sub_class = "Still_RED_rare_lineage"
    elif not was_actually_pruned:
        sub_class = "Already_pure_rare_anchor"
    elif (np.isfinite(med_rho_pd) and med_rho_pd >= 0.30) and (np.isfinite(med_prho) and med_prho >= 0.50):
        sub_class = "State_preserving_rescue"
    else:
        sub_class = "Lineage_abundance_collapse"

    state_rows.append(dict(
        signature=sig, named_parent=par, design_type=row["design_type"],
        n_orig=len(orig_genes), n_pruned=len(pruned_genes), frac_kept=len(pruned_genes)/max(1, len(orig_genes)),
        delta_pct_leads=row["pruned_pct_leads"] - row["orig_pct_leads"],
        orig_pct_leads=row["orig_pct_leads"], pruned_pct_leads=row["pruned_pct_leads"],
        pruned_med_mol=row["pruned_med_mol"], is_rescued_mol20=is_rescued_mol20,
        within_parent_rho_orig_vs_pruned=med_rho_op,
        within_parent_rho_pruned_vs_dropped=med_rho_pd,
        within_parent_rho_pruned_vs_anchor=med_rho_pa,
        within_parent_partial_rho_ctrl_anchor=med_prho,
        imv_rho_pruned_vs_anchor=rho_imv_pa,
        imv_rho_pruned_vs_dropped=rho_imv_pd,
        imv_auc_orig=auc_orig_imv, imv_auc_pruned=auc_prun_imv,
        imv_delta_auc=auc_prun_imv - auc_orig_imv if (np.isfinite(auc_orig_imv) and np.isfinite(auc_prun_imv)) else np.nan,
        rescue_subtype=sub_class,
    ))

st_df = pd.DataFrame(state_rows)
st_df.to_csv(RES / "extended_pruning_state_preservation.tsv", sep="\t", index=False)

res24 = st_df[st_df["is_rescued_mol20"]].copy()
print("24 Rescued Signatures honest breakdown:")
print(res24["rescue_subtype"].value_counts().to_string())
print("\nDetailed 24 rescued table:")
cols_show = ["signature", "design_type", "n_orig", "n_pruned", "delta_pct_leads", "within_parent_rho_orig_vs_pruned", "within_parent_rho_pruned_vs_dropped", "within_parent_partial_rho_ctrl_anchor", "imv_rho_pruned_vs_anchor", "imv_auc_orig", "imv_auc_pruned", "rescue_subtype"]
print(res24[cols_show].sort_values(["rescue_subtype", "within_parent_rho_pruned_vs_dropped"], ascending=[True, False]).to_string(index=False))

# Check design_type vs rescue_subtype!!
print("\nCross-tab design_type x rescue_subtype (among 24 rescued):")
print(pd.crosstab(res24["design_type"], res24["rescue_subtype"]))


# =====================================================================
# 2. KILL-SHOT 2: CROSS-PATIENT GSVA / Z-SCORE VARIANCE ATTRIBUTION BRIDGE
# =====================================================================
print("\n=== 2. KILL-SHOT 2: CROSS-PATIENT Z-SCORE / GSVA VARIANCE ATTRIBUTION BRIDGE ===", flush=True)

# Evaluate across all 8 cancers with >= 8 tumors (CRC 11, NSCLC Salcher 17, PDAC 16, HNSCC 23, Breast 26, Melanoma 22, Ovarian 11, Bladder 8 = 134 tumors)
COHORT_N8 = ["CRC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill", "BRCA_Wu", "Melanoma", "HGSOC_Ovarian", "Bladder"]
samples_by_co = {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items()):
    if tis == "tumor" and co in COHORT_N8:
        samples_by_co.setdefault(co, []).append((pat, gi, mat, tot_umi, cancer))

# Precompute whole-tumor, lineage-only, and lineage-ablated log2-CPM matrices per cohort (samples x genes)
co_cache = {}
for co, recs in samples_by_co.items():
    # Intersect gene index cleanly across all patients in this cohort (handles 10x v2/v3 differences in PDAC)
    gi = recs[0][1]
    for r_rec in recs[1:]:
        gi = gi.intersection(r_rec[1])
    n_p, n_g = len(recs), len(gi)
    whole_lc = np.zeros((n_p, n_g), dtype=np.float64)
    lin_lc   = np.zeros((7, n_p, n_g), dtype=np.float64)
    abl_lc   = np.zeros((7, n_p, n_g), dtype=np.float64)
    lin_frac = np.zeros((7, n_p), dtype=np.float64)
    tot_cpm_mat = np.zeros((n_p, n_g), dtype=np.float64)
    part_cpm_mat = np.zeros((7, n_p, n_g), dtype=np.float64)
    for pi, (pat, g_i, mat, tot_umi, canc) in enumerate(recs):
        pos_co = g_i.get_indexer(gi)
        mat_s = mat[:, pos_co]
        t_all = tot_umi.sum()
        c_all = mat_s.sum(axis=0)
        whole_lc[pi] = log2_cpm(c_all, t_all)
        tot_cpm_mat[pi] = (c_all / max(t_all, 1.0)) * 1e6
        # Whole-lineage ablation (removing parent reads from both numerator and denominator, renormalizing to CPM)
        for li in range(7):
            lin_lc[li, pi] = log2_cpm(mat_s[li], tot_umi[li]) if tot_umi[li] > 0 else 0.0
            abl_lc[li, pi] = log2_cpm(c_all - mat_s[li], t_all - tot_umi[li]) if (t_all - tot_umi[li]) > 0 else 0.0
            lin_frac[li, pi] = tot_umi[li] / max(t_all, 1.0)
            part_cpm_mat[li, pi] = (mat_s[li] / max(t_all, 1.0)) * 1e6
    co_cache[co] = (gi, zscore_matrix(whole_lc), [zscore_matrix(lin_lc[l]) for l in range(7)],
                    [zscore_matrix(abl_lc[l]) for l in range(7)], tot_cpm_mat, part_cpm_mat, lin_frac, recs[0][4])

# Also load BRCA24 physical bulk
brca_bulk = pd.read_csv(RES / "brca24_matched_bulk_vs_sc.tsv", sep="\t").set_index("signature")

pat_df = pd.read_csv(RES / "pan_literature_9cancers_patients.tsv.gz", sep="\t")
pat_tum = pat_df[(pat_df["tissue"] == "tumor") & (pat_df["cohort"].isin(COHORT_N8))]
mol_by_sig_co = pat_tum.groupby(["signature", "cohort"]).agg(
    med_mol=("parent_mol_share", "median"),
    pct_leads=("parent_leads", "mean"),
    med_f=("parent_rna_fraction", "median"),
).reset_index()

xp_rows = []
for _, crow in cat_df.iterrows():
    sig = crow["signature"]
    if sig == "IFN-gamma-6":
        continue
    par = crow["named_parent"]
    p_idx = LINEAGES.index(par)
    gl = sig_genes_map[sig]
    use_cos = [c for c in COHORT_N8 if c in {"CRC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill"}] if par == "Neutrophil" else COHORT_N8

    r_par_list, r_abl_list, var_sh_list, r_f_list, mol_list, leads_list = [], [], [], [], [], []
    for co in use_cos:
        gi, zw, zl_all, za_all, tot_cpm, part_cpm, lf, canc = co_cache[co]
        ix = np.unique(gi.get_indexer(gl)); ix = ix[ix >= 0]
        if len(ix) < 2:
            continue
        # Only if parent has positive RNA in >= 5 tumors
        pos_m = lf[p_idx] > 0
        if pos_m.sum() < 5:
            continue
        sw = zw[:, ix].mean(axis=1)
        sp = zl_all[p_idx][:, ix].mean(axis=1)
        sa = za_all[p_idx][:, ix].mean(axis=1)
        # Cross-patient correlation with parent-only z-score & parent-ablated z-score
        if np.std(sw[pos_m]) > 1e-12 and np.std(sp[pos_m]) > 1e-12:
            r_par_list.append(float(spearmanr(sw[pos_m], sp[pos_m]).statistic))
        if np.std(sw) > 1e-12 and np.std(sa) > 1e-12:
            r_abl_list.append(float(spearmanr(sw, sa).statistic))
        if np.std(sw) > 1e-12 and np.std(lf[p_idx]) > 1e-12:
            r_f_list.append(float(spearmanr(sw, lf[p_idx]).statistic))
        # Exact additive cross-patient variance share on normalized target CPM sum:
        # S_tot = mean_g(cpm_g / sd_tot_g), S_par = mean_g(part_cpm_par_g / sd_tot_g)
        tc_sub = tot_cpm[:, ix]
        pc_sub = part_cpm[p_idx][:, ix]
        sds = tc_sub.std(axis=0, ddof=1)
        ok_g = sds > 1e-12
        if ok_g.any():
            stot = (tc_sub[:, ok_g] / sds[ok_g]).mean(axis=1)
            spar = (pc_sub[:, ok_g] / sds[ok_g]).mean(axis=1)
            vtot = np.var(stot, ddof=1)
            if vtot > 1e-12:
                vsh = float(np.cov(stot, spar, ddof=1)[0, 1] / vtot)
                var_sh_list.append(vsh)
        m_hit = mol_by_sig_co[(mol_by_sig_co["signature"] == sig) & (mol_by_sig_co["cohort"] == co)]
        if len(m_hit) > 0:
            mol_list.append(float(m_hit["med_mol"].iloc[0]))
            leads_list.append(float(m_hit["pct_leads"].iloc[0]))

    if r_abl_list:
        xp_rows.append(dict(
            signature=sig, named_parent=par, design_type=crow["design_type"],
            med_eq1_mol_share=float(np.nanmedian(mol_list)) if mol_list else np.nan,
            med_shapley_leads=float(np.nanmedian(leads_list)) if leads_list else np.nan,
            med_crosspat_var_share=float(np.nanmedian(var_sh_list)) if var_sh_list else np.nan,
            med_crosspat_ablation_drop=float(1.0 - np.nanmedian(r_abl_list)),
            med_crosspat_rho_whole_vs_ablated=float(np.nanmedian(r_abl_list)),
            med_crosspat_rho_whole_vs_parent_only=float(np.nanmedian(r_par_list)) if r_par_list else np.nan,
            med_crosspat_rho_whole_vs_parent_f=float(np.nanmedian(r_f_list)) if r_f_list else np.nan,
        ))

xp_df = pd.DataFrame(xp_rows)
xp_df.to_csv(RES / "extended_crosspatient_gsva_bridge.tsv", sep="\t", index=False)

r_mol_var = spearmanr(xp_df["med_eq1_mol_share"], xp_df["med_crosspat_var_share"], nan_policy="omit")
r_mol_abl = spearmanr(xp_df["med_eq1_mol_share"], xp_df["med_crosspat_ablation_drop"], nan_policy="omit")
r_mol_f   = spearmanr(xp_df["med_eq1_mol_share"], xp_df["med_crosspat_rho_whole_vs_parent_f"], nan_policy="omit")
print(f"Across n={len(xp_df)} signatures (8 scRNA cancers, n=134 tumors):")
print(f"  Eq.(1) mol share vs Exact Cross-Patient Variance Share:    rho = {r_mol_var.statistic:.3f} (P = {r_mol_var.pvalue:.2e})")
print(f"  Eq.(1) mol share vs Cross-Patient Z-score Ablation Drop:   rho = {r_mol_abl.statistic:.3f} (P = {r_mol_abl.pvalue:.2e})")
print(f"  Eq.(1) mol share vs Cross-Patient Z-score vs f_c tracking: rho = {r_mol_f.statistic:.3f} (P = {r_mol_f.pvalue:.2e})")
for dt, g in xp_df.groupby("design_type"):
    print(f"  {dt:32s} (n={len(g):2d}): med_var_share={g['med_crosspat_var_share'].median()*100:5.1f}% | med_abl_drop={g['med_crosspat_ablation_drop'].median():.3f} | med_rho_f={g['med_crosspat_rho_whole_vs_parent_f'].median():+.3f}")


# =====================================================================
# 3. KILL-SHOT 3: ZERO-scRNA BULK-DECONVOLVED f_hat LOCO BENCHMARK
# =====================================================================
print("\n=== 3. KILL-SHOT 3: ZERO-scRNA BULK-DECONVOLVED f_hat LOCO BENCHMARK ===", flush=True)

# Reuse already-loaded bundle arrays above!

# Select strictly training-derived high-specificity reference markers per fold (top 35 genes per lineage with R >= 5x)
# and deconvolve the held-out cancer's BULK/PSEUDOBULK tumor RNA purely by NNLS (ZERO held-out single cells!)
bulk_fhat_by_cancer = {}
for ci, held_c in enumerate(b_cancers):
    tr_idx = [j for j in range(len(b_cancers)) if j != ci]
    # Training-only 6-lineage CPM reference (Neutrophil, myeloid, epithelial, T_NK, B, stroma — excluding 'other')
    ref_cpm_tr = np.median(b_cpm[tr_idx, :6, :], axis=0)  # (6, G)
    ref_R_tr   = np.median(b_R[tr_idx, :6, :], axis=0)    # (6, G)
    # Use granulocyte-inclusive training cancers for Neutrophil profile
    gran_tr = [j for j in tr_idx if b_cancers[j] in GRAN_CANCERS]
    if gran_tr:
        ref_cpm_tr[0] = np.median(b_cpm[gran_tr, 0, :], axis=0)
        ref_R_tr[0]   = np.median(b_R[gran_tr, 0, :], axis=0)
    # Pick top 40 lineage-enriched genes per lineage strictly from training cancers
    marker_ix = set()
    for li in range(6):
        cand = np.where((ref_R_tr[li] >= 5.0) & (ref_cpm_tr[li] >= 20.0))[0]
        if len(cand) > 0:
            top = cand[np.argsort(-ref_R_tr[li, cand])[:40]]
            marker_ix.update(top.tolist())
    m_ix = np.array(sorted(marker_ix), dtype=int)
    # Normalize each marker row by reference max so high-abundance genes (like KRT/IG) don't dominate NNLS!
    A = ref_cpm_tr[:, m_ix].T  # (n_m, 6)
    row_scale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
    A_norm = A / row_scale

    # Now deconvolve each held-out tumor's PURE WHOLE-TUMOR BULK CPM (sum of all cells, NO cell labels!)
    f_ests = []
    for co, pat, gi, mat, tot_umi in tum_by_cancer[held_c]:
        c_all = mat.sum(axis=0)
        t_all = tot_umi.sum()
        if t_all <= 0:
            continue
        bulk_cpm_full = np.zeros(len(b_genes), dtype=np.float64)
        pos = b_genes.get_indexer(gi)
        vm = pos >= 0
        bulk_cpm_full[pos[vm]] = (c_all[vm] / t_all) * 1e6
        y_norm = bulk_cpm_full[m_ix] / row_scale[:, 0]
        w, _ = nnls(A_norm, y_norm)
        if w.sum() > 0:
            w = w / w.sum()
        f_ests.append(w)
    med_fhat = np.median(np.vstack(f_ests), axis=0)  # (6,)
    bulk_fhat_by_cancer[held_c] = med_fhat
    err_s = " | ".join(f"{LINEAGES[l][:4]}:{med_fhat[l]*100:4.1f}%(true {b_medf[ci,l]*100:4.1f}%)" for l in range(6))
    print(f"  {held_c:9s} bulk NNLS f_hat: {err_s}")

# Also test on REAL PHYSICAL BULK RNA-seq of BRCA24 (GSE176078) using strictly Breast-excluded training reference!
brca_raw_path = PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz"
if brca_raw_path.exists():
    br_df = pd.read_csv(brca_raw_path, sep="\t", index_col=0)
    br_genes = pd.Index(br_df.index.astype(str))
    br_mat = np.nan_to_num(br_df.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)  # genes x 24 samples
    br_cpm = (br_mat / np.maximum(br_mat.sum(axis=0, keepdims=True), 1.0)) * 1e6
    ci_br = b_cancers.index("Breast")
    tr_idx = [j for j in range(len(b_cancers)) if j != ci_br]
    ref_cpm_tr = np.median(b_cpm[tr_idx, :6, :], axis=0)
    ref_R_tr   = np.median(b_R[tr_idx, :6, :], axis=0)
    gran_tr = [j for j in tr_idx if b_cancers[j] in GRAN_CANCERS]
    ref_cpm_tr[0] = np.median(b_cpm[gran_tr, 0, :], axis=0)
    ref_R_tr[0]   = np.median(b_R[gran_tr, 0, :], axis=0)
    m_ix = set()
    for li in range(6):
        cand = np.where((ref_R_tr[li] >= 5.0) & (ref_cpm_tr[li] >= 20.0))[0]
        if len(cand) > 0:
            top = cand[np.argsort(-ref_R_tr[li, cand])[:40]]
            m_ix.update(top.tolist())
    m_ix = np.array(sorted(m_ix), dtype=int)
    m_names = b_genes[m_ix]
    br_pos = br_genes.get_indexer(m_names)
    ok = br_pos >= 0
    A = ref_cpm_tr[:, m_ix[ok]].T
    rscale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
    A_norm = A / rscale
    br_fhats = []
    for si in range(br_cpm.shape[1]):
        yn = br_cpm[br_pos[ok], si] / rscale[:, 0]
        w, _ = nnls(A_norm, yn)
        if w.sum() > 0: w = w / w.sum()
        br_fhats.append(w)
    br_phys_fhat = np.median(np.vstack(br_fhats), axis=0)
    print("  REAL PHYSICAL BULK BRCA24 f_hat:", " | ".join(f"{LINEAGES[l][:4]}:{br_phys_fhat[l]*100:4.1f}%(sc {b_medf[ci_br,l]*100:4.1f}%)" for l in range(6)))

# Plug bulk-deconvolved f_hat into Eq. (1) across ALL 1,260 LOCO pairs!
loco_aug = loco_df.copy()
f_bulk_vals = []
for _, r in loco_aug.iterrows():
    li = LINEAGES.index(r["named_parent"])
    f_bulk_vals.append(float(bulk_fhat_by_cancer[r["held_out_cancer"]][li]) if li < 6 else 0.0)
loco_aug["f_bulk_nnls_hat"] = f_bulk_vals
fb = loco_aug["f_bulk_nnls_hat"].values
Rtr = loco_aug["R_train_8cancers"].values
om_b = np.where((fb > 0) & (Rtr > 0), (fb * Rtr) / np.maximum(1.0 - fb, 1e-6), 0.0)
loco_aug["share_hat_bulk_nnls"] = om_b / (1.0 + om_b)
loco_aug["tl_bulk_nnls"] = np.where(loco_aug["share_hat_bulk_nnls"] >= 0.50, "GREEN",
                            np.where(loco_aug["share_hat_bulk_nnls"] >= 0.20, "AMBER", "RED"))

y_t = loco_aug["true_faithful_ge50"].values
auc_exact = roc_auc_score(y_t, loco_aug["share_hat_eq2"].values)
auc_bulk  = roc_auc_score(y_t, loco_aug["share_hat_bulk_nnls"].values)
auc_univ  = roc_auc_score(y_t, loco_aug["tr_bal_leads"].values)
pr_bulk   = average_precision_score(y_t, loco_aug["share_hat_bulk_nnls"].values)

# Also on REAL PHYSICAL BULK BRCA24! Match labels strictly to the exact 24 patients present in physical bulk RNA-seq
br_sub = loco_aug[loco_aug["held_out_cancer"] == "Breast"].copy()
brca24_ids = set(br_df.columns.astype(str))
pat_br24 = pat_df[(pat_df["tissue"] == "tumor") & (pat_df["cancer"] == "Breast") & (pat_df["patient"].astype(str).isin(brca24_ids))]
br24_lbl = (pat_br24.groupby("signature")["parent_leads"].mean() >= 0.50).astype(int)
br_sub["true_faithful_ge50_matched24"] = br_sub["signature"].map(br24_lbl)
f_br_p = [float(br_phys_fhat[LINEAGES.index(p)]) if LINEAGES.index(p) < 6 else 0.0 for p in br_sub["named_parent"]]
om_bp = np.where((np.array(f_br_p) > 0) & (br_sub["R_train_8cancers"].values > 0),
                 (np.array(f_br_p) * br_sub["R_train_8cancers"].values) / np.maximum(1.0 - np.array(f_br_p), 1e-6), 0.0)
br_ok = br_sub["true_faithful_ge50_matched24"].notna().values
auc_br_phys = roc_auc_score(br_sub.loc[br_ok, "true_faithful_ge50_matched24"].astype(int).values, (om_bp / (1.0 + om_bp))[br_ok])

print(f"\n=== 1,260 LOCO-CV SUMMARY (3 TIERS) ===")
print(f"  1. Exact scRNA f_c upper bound:          ROC-AUC = {auc_exact:.3f}")
print(f"  2. Zero-scRNA Bulk-NNLS f_hat (8-canc):  ROC-AUC = {auc_bulk:.3f} (PR-AUC = {pr_bulk:.3f})")
print(f"     -> Real physical bulk BRCA24 f_hat:   ROC-AUC = {auc_br_phys:.3f} (vs exact scRNA 0.944)")
print(f"  3. Zero-prior universal 8-cancer rule:   ROC-AUC = {auc_univ:.3f}")

# Report exact GREEN sensitivity, specificity, PPV, NPV for both exact f_c and bulk-NNLS f_hat!
for name_k, col_k in [("Exact scRNA f_c", "tl_eq2"), ("Zero-scRNA Bulk-NNLS f_hat", "tl_bulk_nnls")]:
    pred_g = (loco_aug[col_k] == "GREEN").values
    pred_ga = (loco_aug[col_k].isin(["GREEN", "AMBER"])).values
    pred_r = (loco_aug[col_k] == "RED").values
    sens_g = pred_g[y_t == 1].mean()
    spec_g = (~pred_g)[y_t == 0].mean()
    ppv_g  = y_t[pred_g].mean() if pred_g.any() else np.nan
    npv_r  = (1 - y_t[pred_r]).mean() if pred_r.any() else np.nan
    sens_ga = pred_ga[y_t == 1].mean()
    print(f"  [{name_k}] GREEN: n={pred_g.sum()}, PPV={ppv_g*100:.1f}%, Sens={sens_g*100:.1f}%, Spec={spec_g*100:.1f}% | GREEN+AMBER Sens={sens_ga*100:.1f}% | RED: n={pred_r.sum()}, NonFaithful={npv_r*100:.1f}%")

loco_aug.to_csv(RES / "extended_loco_with_bulk_fhat.tsv", sep="\t", index=False)


# =====================================================================
# 4. TECHNICAL AUDIT: Fig. 3a NB-GSVA LINEAR-TPM OUTLIERS & EPITHELIAL-AWARE NNLS
# =====================================================================
print("\n=== 4. Fig. 3a NB-GSVA LINEAR-TPM OUTLIER DIAGNOSIS ===", flush=True)
imv_lin = imv_expr.to_numpy(dtype=np.float64).T  # (298, G)
for sig in ["Bagaev_T_cells", "TLS / B-cell"]:
    gl = [g for g in sig_genes_map[sig] if g in imv_genes]
    idx = [imv_genes.get_loc(g) for g in gl]
    Xr, Xnr = imv_lin[imv_y == 1][:, idx], imv_lin[imv_y == 0][:, idx]
    ld = Xr.mean(0) - Xnr.mean(0)
    lgd = np.log2(1 + Xr).mean(0) - np.log2(1 + Xnr).mean(0)
    print(f"  {sig} ({len(gl)} genes): linear R>NR = {(ld>0).sum()}/{len(gl)}, log2 R>NR = {(lgd>0).sum()}/{len(gl)}")
    for g, m_r, m_nr, mx_nr, d_lg in zip(gl, Xr.mean(0), Xnr.mean(0), Xnr.max(0), lgd):
        if m_r < m_nr:
            print(f"    FLIP {g:10s}: R_lin={m_r:6.1f} < NR_lin={m_nr:6.1f} (NR_max={mx_nr:7.1f}, NR_med={np.median(Xnr[:, gl.index(g)]):5.1f}) | log2_diff={d_lg:+.3f}")

# Check Epithelial/Stromal-aware NNLS neutrophil estimation in IMvigor210!
print("\n=== 5. EPITHELIAL/STROMAL-AUGMENTED NNLS NEUTROPHIL SIMULATION CHECK (IMvigor210) ===", flush=True)
# Build a 6-lineage tumor reference strictly from non-Bladder cancers (CRC/NSCLC/PDAC/HNSCC/Breast/Melanoma/Ovarian/ccRCC)
ci_bl = b_cancers.index("Bladder")
tr_nb = [j for j in range(len(b_cancers)) if j != ci_bl]
gran_nb = [j for j in tr_nb if b_cancers[j] in GRAN_CANCERS]
ref6 = np.median(b_cpm[tr_nb, :6, :], axis=0)
ref6[0] = np.median(b_cpm[gran_nb, 0, :], axis=0)
# Estimate 6-lineage fractions per IMvigor210 patient by NNLS on top markers
m_ix = set()
ref6_R = np.median(b_R[tr_nb, :6, :], axis=0)
ref6_R[0] = np.median(b_R[gran_nb, 0, :], axis=0)
for li in range(6):
    cand = np.where((ref6_R[li] >= 5.0) & (ref6[li] >= 20.0))[0]
    if len(cand) > 0:
        m_ix.update(cand[np.argsort(-ref6_R[li, cand])[:40]].tolist())
m_ix = np.array(sorted(m_ix), dtype=int)
m_names = b_genes[m_ix]
imv_pos = imv_genes.get_indexer(m_names)
ok = imv_pos >= 0
A = ref6[:, m_ix[ok]].T
rscale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
F6 = np.zeros((len(imv_y), 6), dtype=np.float64)
for pi in range(len(imv_y)):
    w, _ = nnls(A / rscale, imv_lin[pi, imv_pos[ok]] / rscale[:, 0])
    if w.sum() > 0: w /= w.sum()
    F6[pi] = w
print("  IMvigor210 6-lineage NNLS median fractions:", " | ".join(f"{LINEAGES[l]}:{np.median(F6[:,l])*100:.2f}%" for l in range(6)))
print(f"  Neutrophil > 0 in {(F6[:,0]>0).sum()}/{len(imv_y)} tumors (med={np.median(F6[:,0])*100:.2f}%, max={F6[:,0].max()*100:.1f}%)")
# Check NNLS group-mode NeutIFN-15 non-zero targets with 6-lineage tumor basis (including Epithelial + Stroma!)
n15 = sig_genes_map["NeutIFN-15"]
n15_ix = [imv_genes.get_loc(g) for g in n15 if g in imv_genes]
nz_r, nz_nr = 0, 0
for gi_k in n15_ix:
    wr, _ = nnls(F6[imv_y == 1], imv_lin[imv_y == 1, gi_k])
    wn, _ = nnls(F6[imv_y == 0], imv_lin[imv_y == 0, gi_k])
    if wr[0] > 0: nz_r += 1
    if wn[0] > 0: nz_nr += 1
print(f"  6-lineage epithelial-aware NNLS NeutIFN-15 nonzero neutrophil fits: R={nz_r}/15, NR={nz_nr}/15 (vs LM22-only: R=5/15, NR=13/15)")

print(f"\nDONE ALL STEP 1 ANALYSES in {time.time() - t0:.1f}s!", flush=True)
