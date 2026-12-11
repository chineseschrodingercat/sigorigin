"""Sync 4-modality pruning purification (DepMap 889, CRC GeoMx no-CRC, IMvigor210 no-Bladder, BRCA24 no-Breast)
for the updated SingleR pruned cores, attach updated Step 4A prospective sigorigin tiers to the unified
Fig. 4 BayesPrism tables, and assemble updated master_141sigs_multimodal_audit.tsv + oa_compendium_catalog.tsv
(with explicit R1-M5 primary-study vs retrieval-source vs study-curated distinction!)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "rev2_20261211"

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

pf = pd.read_csv(OUT / "rev2_pruning_strict_by_fold.tsv", sep="\t")
ps = pd.read_csv(OUT / "rev2_pruning_strict_summary.tsv", sep="\t")
mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_g = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}
cat_df = pd.read_csv(RES / "oa_compendium_catalog.tsv", sep="\t")

# ---------------------------------------------------------------------
# 1. Enrich oa_compendium_catalog.tsv for R1-M5 (primary publication vs retrieval file vs study-curated)
# ---------------------------------------------------------------------
cat_rev2 = cat_df.copy()
cat_rev2["origin_category"] = np.where(
    cat_rev2["source_paper"].str.startswith("Curated"),
    "Study_curated_canonical_control",
    "External_published_study",
)
def _ret_type(pf_name):
    s = str(pf_name)
    if "IOBR" in s: return "Curated_compendium_IOBR"
    if "Salcher" in s: return "Secondary_atlas_table_Salcher"
    if "source_fidelity_28sigs" in s: return "Manuscript_pilot_membership_table"
    return "Primary_study_supplementary_or_repo"
cat_rev2["retrieval_channel"] = cat_rev2["primary_file"].map(_ret_type)
cat_rev2["primary_study_unit"] = np.where(
    cat_rev2["origin_category"] == "Study_curated_canonical_control",
    "Study_curated_control",
    cat_rev2["source_paper"],
)
cat_rev2.to_csv(OUT / "rev2_oa_compendium_catalog.tsv", sep="\t", index=False)
print(f"[R1-M5] Catalog enriched: {(cat_rev2['origin_category']=='External_published_study').sum()} external sigs across "
      f"{cat_rev2.loc[cat_rev2['origin_category']=='External_published_study','primary_study_unit'].nunique()} published studies + "
      f"{(cat_rev2['origin_category']!='External_published_study').sum()} study-curated canonical controls.", flush=True)

# ---------------------------------------------------------------------
# 2. Rebuild master_141sigs_multimodal_audit.tsv with SingleR PDAC/Bladder + DepMap + GeoMx + TCGA + Cross-patient!
# ---------------------------------------------------------------------
pat_sr = pd.read_csv(OUT / "rev2_pan_literature_9cancers_patients_singler.tsv.gz", sep="\t")
tum_all = pat_sr[pat_sr["tissue"] == "tumor"].copy()
tum_all["epi_leads"] = (tum_all["leading_lineage"] == "epithelial")
elig = ~((tum_all["named_parent"] == "Neutrophil") & (~tum_all["cancer"].isin(GRAN_CANCERS)))
t_el = tum_all[elig].copy()

agg = t_el.groupby("signature").agg(
    total_tumors=("parent_leads", "size"),
    n_cancers=("cancer", "nunique"),
    pct_mol_gt50=("parent_mol_share", lambda s: float((s > 0.5).mean()) * 100.0),
    pct_parent_leads=("parent_leads", lambda s: float(s.mean()) * 100.0),
    pct_epi_leads=("epi_leads", lambda s: float(s.mean()) * 100.0),
    med_f=("parent_rna_fraction", "median"),
    med_R=("parent_rel_density", "median"),
    med_mol_share=("parent_mol_share", "median"),
    med_shapley=("parent_score_share", "median"),
).reset_index()

old_master = pd.read_csv(RES / "master_141sigs_multimodal_audit.tsv", sep="\t")
keep_ext_cols = [c for c in old_master.columns if any(k in c for k in ("depmap", "geomx", "brca24", "imv"))]
geo_sp = pd.read_csv(RES / "geomx_141sigs_spatial_polarity.tsv", sep="\t")
m_new = (cat_rev2.merge(agg, on="signature", how="left")
                 .merge(old_master[["signature"] + keep_ext_cols], on="signature", how="left")
                 .merge(geo_sp[["signature", "diff_med_pct_pos_minus_neg", "n_patients_panck_pos_gt_neg_pct", "wilcox_p_pct"]], on="signature", how="left"))
cp134 = pd.read_csv(OUT / "rev2_crosspatient_8cohorts_n134.tsv", sep="\t")
m_new = m_new.merge(cp134[["signature", "med_crosspat_var_share", "med_target_only_ablation_drop"]], on="signature", how="left")
m_new.to_csv(OUT / "rev2_master_141sigs_multimodal_audit.tsv", sep="\t", index=False)

# Recompute Fig. 1e three-modality correlations on updated SingleR scRNA epithelial leads!
ne_132 = m_new[(m_new["named_parent"] != "epithelial") & (m_new["signature"] != "IFN-gamma-6")].copy()
d_col = "depmap_epi_med_mean_log2"
g_col = "diff_med_pct_pos_minus_neg"
r_sd = spearmanr(ne_132["pct_epi_leads"], ne_132[d_col], nan_policy="omit")
r_sg = spearmanr(ne_132["pct_epi_leads"], ne_132[g_col], nan_policy="omit")
r_dg = spearmanr(ne_132[d_col], ne_132[g_col], nan_policy="omit")
print(f"[Fig. 1e updated 3-modality (n={len(ne_132)})]: scRNA vs DepMap rho={r_sd.statistic:+.3f} (P={r_sd.pvalue:.2e}) | "
      f"scRNA vs GeoMx rho={r_sg.statistic:+.3f} (P={r_sg.pvalue:.2e}) | DepMap vs GeoMx rho={r_dg.statistic:+.3f} (P={r_dg.pvalue:.2e})", flush=True)

# Recompute Fig. 1b defined pairs count & Spearman rho(mol_share, shapley_share) on updated SingleR atlas!
tum140 = tum_all[tum_all["signature"] != "IFN-gamma-6"].copy()
def_m = np.isfinite(tum140["parent_rel_density"]) & (tum140["parent_rna_fraction"] > 0)
v_def = tum140[def_m]
v_plot = v_def[v_def["parent_rel_density"] > 0]
r_ms = spearmanr(v_def["parent_mol_share"], v_def["parent_score_share"])
gt50 = v_def["parent_mol_share"] > 0.5
print(f"[Fig. 1b updated]: scored={len(tum140)}, defined={len(v_def)}, plotted={len(v_plot)} | rho={r_ms.statistic:.4f} | "
      f">50%: {int(v_def.loc[gt50,'parent_leads'].sum())}/{int(gt50.sum())} ({100*v_def.loc[gt50,'parent_leads'].mean():.1f}%) | "
      f"<=50%: {int(v_def.loc[~gt50,'parent_leads'].sum())}/{int((~gt50).sum())} ({100*v_def.loc[~gt50,'parent_leads'].mean():.1f}%)", flush=True)
tum140["is_defined"] = def_m
tum140["is_plotted"] = def_m & (tum140["parent_rel_density"] > 0)
tum140.to_csv(OUT / "rev2_fig1b_points_audit.tsv.gz", sep="\t", index=False, compression="gzip")

# ---------------------------------------------------------------------
# 3. 4-modality pruning purification for updated SingleR pruned cores (Fig. 4b)
# ---------------------------------------------------------------------
resc_22 = ps[ps["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"])].copy()
resc_all = ps[ps["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen", "Still_RED_rare_lineage", "Already_pure_rare_anchor"])].copy()
# Use all rescuable non-epithelial cores with >=1 gene pruned (or strictly the 22 Pass+Fail cores!)
fold_map = {(r["signature"], r["held_out_cancer"]): [g for g in str(r["kept_genes"]).split(";") if g] for _, r in pf.iterrows()}
# Load DepMap, BRCA24, IMvigor210, and CRC GeoMx
dep_expr = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
dep_expr.columns = [c.split(" ")[0] for c in dep_expr.columns]
dep_mod = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/Model.csv")
non_heme = dep_mod[~dep_mod["OncotreeLineage"].isin(["Myeloid", "Lymphoid", "Normal"])]
non_epi_lin = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Skin", "Eye", "Fibroblast"}
epi_ids = [m for m in non_heme[~non_heme["OncotreeLineage"].isin(non_epi_lin)]["ModelID"] if m in dep_expr.index]
dep_sub = dep_expr.loc[epi_ids]; dep_cols = set(dep_sub.columns)

brca_bulk = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
if not brca_bulk.index.is_unique: brca_bulk = brca_bulk.groupby(brca_bulk.index).sum()
brca_sc_npz = np.load(PAN / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
brca_sc_keys = [str(k[1]) for k in brca_sc_npz["keys"]]
brca_sc_cnt = brca_sc_npz["counts"]
m24 = sorted(set(brca_sc_keys).intersection(set(brca_bulk.columns)))
brca_bm = brca_bulk[m24]
brca_pct = np.log2(1.0 + brca_bm.div(brca_bm.sum(axis=0), axis=1) * 1e6).rank(axis=0, pct=True)
brca_kix = {p: i for i, p in enumerate(brca_sc_keys)}
brca_f = np.vstack([brca_sc_cnt[brca_kix[p]].sum(axis=1) / brca_sc_cnt[brca_kix[p]].sum() for p in m24])

imv_raw = pd.read_csv(ROOT / "source code/cibersortx_imvigor210/data/IMvigor210_linear_TPM_298.tsv.gz", sep="\t", index_col=0)
imv_pct = np.log2(1.0 + np.maximum(imv_raw, 0.0)).rank(axis=0, pct=True)
ANCHORS = {
    "stroma": sig_g["Bagaev_CAF"], "T_NK": sig_g["Bagaev_T_cells"],
    "myeloid": sig_g["Bagaev_Macrophages"], "B": sig_g["Bagaev_B_cells"],
    "Neutrophil": sig_g["Bagaev_Neutrophil_signature"],
}
imv_anc = {k: imv_pct.loc[[g for g in ag if g in imv_pct.index]].mean(axis=0).to_numpy() for k, ag in ANCHORS.items()}

# Also check existing GeoMx pruning validation table for overlap (or run quick GeoMx score if needed)
geo_old = pd.read_csv(RES / "loco_geomx_pruning_validation.tsv", sep="\t").set_index("signature") if (RES / "loco_geomx_pruning_validation.tsv").exists() else pd.DataFrame()
bundle = np.load(OUT / "sigorigin_pancancer_ref_bundle_rev2.npz", allow_pickle=True)
b_genes = pd.Index(bundle["genes"].astype(str)); b_cancers = [str(x) for x in bundle["cancers"]]
b_R = bundle["cancer_R"]; b_cpm = bundle["cancer_cpm"]

val_rows = []
for _, r in resc_22.iterrows():
    sig = r["signature"]; par = r["named_parent"]; pi = LINEAGES.index(par)
    if par == "epithelial": continue
    go = sig_g[sig]
    # Full consensus core for DepMap (zero DepMap used in pruning!)
    use_ci = [j for j, c in enumerate(b_cancers) if (par != "Neutrophil" or c in GRAN_CANCERS)]
    mR = np.nanmedian(b_R[use_ci, pi, :], axis=0); fp = np.nanmean(b_cpm[use_ci, pi, :] > 0.5, axis=0)
    gc = [g for g in go if g in b_genes and np.isfinite(mR[b_genes.get_loc(g)]) and fp[b_genes.get_loc(g)] >= 0.5 and mR[b_genes.get_loc(g)] >= 3.0]

    go_d = [g for g in go if g in dep_cols]; gp_d = [g for g in gc if g in dep_cols]
    dep_o = float(dep_sub[go_d].mean(axis=1).median()) if len(go_d) >= 2 else np.nan
    dep_p = float(dep_sub[gp_d].mean(axis=1).median()) if len(gp_d) >= 2 else np.nan

    g_br = fold_map.get((sig, "Breast"), [])
    go_b = [g for g in go if g in brca_pct.index]; gp_b = [g for g in g_br if g in brca_pct.index]
    if len(go_b) >= 2 and len(gp_b) >= 2 and par != "Neutrophil":
        rb_o = float(spearmanr(brca_pct.loc[go_b].mean(axis=0).to_numpy(), brca_f[:, pi]).statistic)
        rb_p = float(spearmanr(brca_pct.loc[gp_b].mean(axis=0).to_numpy(), brca_f[:, pi]).statistic)
    else:
        rb_o = rb_p = np.nan

    g_bl = fold_map.get((sig, "Bladder"), [])
    if not g_bl and par == "Neutrophil": g_bl = gc
    go_i = [g for g in go if g in imv_pct.index]; gp_i = [g for g in g_bl if g in imv_pct.index]
    if len(go_i) >= 2 and len(gp_i) >= 2 and par in imv_anc:
        ri_o = float(spearmanr(imv_pct.loc[go_i].mean(axis=0).to_numpy(), imv_anc[par]).statistic)
        ri_p = float(spearmanr(imv_pct.loc[gp_i].mean(axis=0).to_numpy(), imv_anc[par]).statistic)
    else:
        ri_o = ri_p = np.nan

    geo_o = float(geo_old.loc[sig, "orig_med_diff_pct"]) if sig in geo_old.index and "orig_med_diff_pct" in geo_old.columns else np.nan
    geo_p = float(geo_old.loc[sig, "pruned_med_diff_pct"]) if sig in geo_old.index and "pruned_med_diff_pct" in geo_old.columns else np.nan

    val_rows.append(dict(
        signature=sig, named_parent=par, strict_class=r["strict_class"],
        depmap_orig_log2=dep_o, depmap_pruned_log2=dep_p,
        brca24_bulk_orig_rho=rb_o, brca24_bulk_pruned_rho=rb_p,
        imv_anchor_orig_rho=ri_o, imv_anchor_pruned_rho=ri_p,
        geomx_orig_diff=geo_o, geomx_pruned_diff=geo_p,
    ))
vdf = pd.DataFrame(val_rows)
vdf.to_csv(OUT / "rev2_pruning_multimodal_validation.tsv", sep="\t", index=False)
for lbl, c1, c2 in [("DepMap 889", "depmap_orig_log2", "depmap_pruned_log2"),
                    ("IMvigor210", "imv_anchor_orig_rho", "imv_anchor_pruned_rho"),
                    ("BRCA24", "brca24_bulk_orig_rho", "brca24_bulk_pruned_rho")]:
    s = vdf[[c1, c2]].dropna()
    p = wilcoxon(s[c2], s[c1]).pvalue if len(s) >= 5 else np.nan
    print(f"  [Pruning 4-mod | {lbl:10s} (n={len(s):2d})]: {s[c1].median():+.3f} -> {s[c2].median():+.3f} (Wilcoxon P={p:.2e})", flush=True)

# ---------------------------------------------------------------------
# 4. Attach updated Step 4A prospective sigorigin tiers to unified Fig. 4 BayesPrism tables!
# ---------------------------------------------------------------------
loco_u = pd.read_csv(OUT / "rev2_loco_1260_unified.tsv", sep="\t")
gr_u = pd.read_csv(OUT / "rev2_granulocyte_deconv_unified.tsv", sep="\t")
lmap = loco_u.set_index(["held_out_cancer", "signature"])
gr_u["pred_share_nnls"] = [float(lmap.loc[(c, s), "share_hat_nnls"]) if (c, s) in lmap.index else np.nan for c, s in zip(gr_u["cancer"], gr_u["signature"])]
gr_u["tl_pred_bulk_nnls"] = [str(lmap.loc[(c, s), "tl_nnls"]) if (c, s) in lmap.index else "NA" for c, s in zip(gr_u["cancer"], gr_u["signature"])]
gr_u["pred_share_medr"] = [float(lmap.loc[(c, s), "share_hat_medratio"]) if (c, s) in lmap.index else np.nan for c, s in zip(gr_u["cancer"], gr_u["signature"])]
gr_u["tl_pred_bulk_medr"] = [str(lmap.loc[(c, s), "tl_medratio"]) if (c, s) in lmap.index else "NA" for c, s in zip(gr_u["cancer"], gr_u["signature"])]
gr_u.to_csv(OUT / "rev2_granulocyte_deconv_unified.tsv", sep="\t", index=False)

for col in ["tl_pred_bulk_nnls", "tl_pred_bulk_medr"]:
    gv = gr_u.loc[gr_u[col] == "GREEN", "par_epi_bp_upd"].dropna()
    rv = gr_u.loc[gr_u[col] == "RED", "par_epi_bp_upd"].dropna()
    p = mannwhitneyu(gv, rv).pvalue
    gb = gr_u.loc[gr_u[col] == "GREEN", "bleed_epi_bp_upd"].dropna()
    rb = gr_u.loc[gr_u[col] == "RED", "bleed_epi_bp_upd"].dropna()
    pb = mannwhitneyu(gb, rb).pvalue
    print(f"  [Unified Fig 4 stratified by {col}]: par|epi G(n={len(gv)})={gv.median():+.3f} vs R(n={len(rv)})={rv.median():+.3f} (P={p:.2e}) | bleed G={gb.median():+.3f} vs R={rb.median():+.3f} (P={pb:.2e})", flush=True)

print("ALL STEP 4 SYNC COMPLETE!", flush=True)
