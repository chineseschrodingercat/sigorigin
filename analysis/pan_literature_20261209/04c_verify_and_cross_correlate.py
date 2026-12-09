"""
Comprehensive statistical cross-check & master summary table generator for Upgrade 2.
Verifies exact patient/tumor/cell counts, design-type tests, cross-modality correlations
(9-cancer scRNA vs DepMap vs GeoMx vs BRCA24 matched bulk), and 32-sig group simulation stats.
Writes ONLY inside data/pan_literature_20261209/results/.
"""
import os, glob, hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, kruskal

ROOT = r"e:\public_oncology_ideas_20261121"
BASE = os.path.join(ROOT, "data", "pan_literature_20261209")
RES  = os.path.join(BASE, "results")

cat   = pd.read_csv(os.path.join(RES, "oa_compendium_catalog.tsv"), sep="\t")
summ  = pd.read_csv(os.path.join(RES, "pan_literature_signature_summary.tsv"), sep="\t")
pat   = pd.read_csv(os.path.join(RES, "pan_literature_9cancers_patients.tsv.gz"), sep="\t")
byc   = pd.read_csv(os.path.join(RES, "pan_literature_by_cancer.tsv"), sep="\t")
brca  = pd.read_csv(os.path.join(RES, "brca24_matched_bulk_vs_sc.tsv"), sep="\t")
dep   = pd.read_csv(os.path.join(RES, "depmap_141sigs_epithelial_expression.tsv"), sep="\t")
geomx = pd.read_csv(os.path.join(RES, "geomx_141sigs_spatial_polarity.tsv"), sep="\t")
sim   = pd.read_csv(os.path.join(RES, "expanded_multisig_group_sim_32seeds.tsv"), sep="\t")

GRAN_COHORTS = {"CRC", "NSCLC_Zilionis", "NSCLC_Salcher", "PDAC", "HNSCC"}

# 1. Exact cohort / tumor / specimen inventory
print("=== 1. EXACT 9-CANCER ATLAS INVENTORY ===")
pat["spec_uid"] = pat["cohort"].astype(str) + "::" + pat["patient"].astype(str) + "::" + pat["tissue"].astype(str)
pat["granulocyte_inclusive"] = pat["cohort"].isin(GRAN_COHORTS)
tum = pat[pat["tissue"] == "tumor"].copy()
bld = pat[pat["tissue"] == "blood"].copy()
spec_tum = tum[["cohort", "cancer", "patient", "granulocyte_inclusive", "spec_uid"]].drop_duplicates()
spec_bld = bld[["cohort", "cancer", "patient", "granulocyte_inclusive", "spec_uid"]].drop_duplicates()

print(f"Total unique primary tumors: {len(spec_tum)} across {spec_tum['cancer'].nunique()} cancer types ({spec_tum['cohort'].nunique()} cohorts)")
print(f"Total paired blood specimens: {len(spec_bld)}")
print(f"Total specimens audited: {len(spec_tum) + len(spec_bld)}")
print(f"Granulocyte-inclusive primary tumors: {int(spec_tum['granulocyte_inclusive'].sum())} across {spec_tum[spec_tum['granulocyte_inclusive']]['cancer'].nunique()} cancer types ({spec_tum[spec_tum['granulocyte_inclusive']]['cohort'].nunique()} cohorts)")
print("\nPer-cohort breakdown (primary tumors):")
inv_tbl = spec_tum.groupby(["cancer", "cohort", "granulocyte_inclusive"]).size().reset_index(name="n_tumors")
print(inv_tbl.to_string(index=False))

# Check cell counts from atlas npz files
print("\nCell counts from atlas_pseudobulks/*.npz:")
tot_cells_new = 0
for p in sorted(glob.glob(os.path.join(BASE, "atlas_pseudobulks", "*.npz"))):
    d = np.load(p, allow_pickle=True)
    if "n_cells" in d:
        nc = int(np.sum(d["n_cells"]))
        tot_cells_new += nc
        print(f"  {os.path.basename(p):25s}: {nc:,d} cells across {len(d['patients'])} specimens")
    elif "cell_counts" in d:
        nc = int(np.sum(d["cell_counts"]))
        tot_cells_new += nc
        print(f"  {os.path.basename(p):25s}: {nc:,d} cells across {len(d['patients'])} specimens")
    else:
        print(f"  {os.path.basename(p):25s}: keys={list(d.keys())}")

# 2. Catalog summary
print("\n=== 2. OA COMPENDIUM SUMMARY ===")
print(f"Total signatures: {len(cat)}")
print(f"Distinct source_paper entries: {cat['source_paper'].nunique()}")
print(f"Distinct non-curated DOIs/IDs: {cat['doi_or_id'].nunique()}")
print("By domain_group:")
print(cat["domain_group"].value_counts().to_string())
print("By design_type:")
print(cat["design_type"].value_counts().to_string())

# 3. Pan-literature Eq (2) global stats
print("\n=== 3. GLOBAL PAN-LITERATURE EQ. (2) STATISTICS (145 PRIMARY TUMORS) ===")
valid = tum[tum["signature"] != "IFN-gamma-6"].copy()
print(f"Total tumor-signature pairs (all 141): {len(tum):,d}")
print(f"Named-parent pairs (140 sigs, excl. IFN-gamma-6): {len(valid):,d}")
def_v = valid[(valid["parent_rna_fraction"] > 0) & np.isfinite(valid["parent_rel_density"]) & valid["parent_mol_share"].notna()].copy()
print(f"Defined pairs (f>0 & finite R): {len(def_v):,d}")
rho_ms, p_ms = spearmanr(def_v["parent_mol_share"], def_v["parent_score_share"])
print(f"Spearman rho(parent_mol_share, parent_score_share) = {rho_ms:.4f} (P = {p_ms:.3e})")

gt50 = def_v[def_v["parent_mol_share"] > 0.5]
le50 = def_v[def_v["parent_mol_share"] <= 0.5]
print(f"Parent mol_share > 50%: parent leads Shapley in {int(gt50['parent_leads'].sum())}/{len(gt50)} ({100*gt50['parent_leads'].mean():.2f}%)")
print(f"Parent mol_share <= 50%: parent holds plurality lead in {int(le50['parent_leads'].sum())}/{len(le50)} ({100*le50['parent_leads'].mean():.2f}%)")
np_gt50 = def_v[(def_v["mol_leader"] != def_v["named_parent"]) & (def_v["mol_leader_share"] > 0.5)]
np_maj_leads = (np_gt50["leading_lineage"] == np_gt50["mol_leader"])
print(f"Non-parent mol_share > 50%: that non-parent leads Shapley in {int(np_maj_leads.sum())}/{len(np_gt50)} ({100*np_maj_leads.mean():.2f}%)")

# 4. Within-Lineage-to-Bulk Law statistics (140 named-parent signatures, excluding IFN-gamma-6)
print("\n=== 4. UNIVERSAL WITHIN-LINEAGE-TO-BULK LAW ===")
s140 = summ[summ["signature"] != "IFN-gamma-6"].copy()
for dt, g in s140.groupby("design_type"):
    n_fail25 = int((g["pct_parent_leads"] < 0.25).sum())
    n_pass50 = int((g["pct_parent_leads"] >= 0.50).sum())
    print(f"  {dt:30s}: n={len(g):2d} | med_R={g['med_R'].median():6.2f}x | med_mol={100*g['med_mol_share'].median():5.1f}% | med_shap={100*g['med_shapley_share'].median():5.1f}% | med_leads={100*g['pct_parent_leads'].median():5.1f}% | pass>=50%={n_pass50}/{len(g)} | fail<25%={n_fail25}/{len(g)}")

li = s140[s140["design_type"] == "Lineage_identity"]
sp = s140[s140["design_type"] == "Within_lineage_shared_pathway"]
ec = s140[s140["design_type"] == "EcoTyper_state"]
ot = s140[s140["design_type"] == "Within_lineage_state_other"]
non_id = s140[s140["design_type"].isin(["Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other"])]

u_r, p_r = mannwhitneyu(li["med_R"].dropna(), sp["med_R"].dropna(), alternative="two-sided")
u_l, p_l = mannwhitneyu(li["pct_parent_leads"], sp["pct_parent_leads"], alternative="two-sided")
u_l2, p_l2 = mannwhitneyu(li["pct_parent_leads"], non_id["pct_parent_leads"], alternative="two-sided")
kw_stat, kw_p = kruskal(li["pct_parent_leads"], sp["pct_parent_leads"], ec["pct_parent_leads"], ot["pct_parent_leads"])
print(f"  Mann-Whitney Lineage_identity vs Shared_pathway (med_R):        U={u_r:.1f}, P={p_r:.3e}")
print(f"  Mann-Whitney Lineage_identity vs Shared_pathway (pct_leads):    U={u_l:.1f}, P={p_l:.3e}")
print(f"  Mann-Whitney Lineage_identity vs All Within-Lineage/EcoTyper:   U={u_l2:.1f}, P={p_l2:.3e}")
print(f"  Kruskal-Wallis across 4 design types (pct_leads):               H={kw_stat:.2f}, P={kw_p:.3e}")

# Also evaluate within non-neutrophil signatures (so neutrophil rarity isn't driving the difference!)
s122 = s140[s140["named_parent"] != "Neutrophil"].copy()
li_nn = s122[s122["design_type"] == "Lineage_identity"]
sp_nn = s122[s122["design_type"] == "Within_lineage_shared_pathway"]
_, p_r_nn = mannwhitneyu(li_nn["med_R"].dropna(), sp_nn["med_R"].dropna())
_, p_l_nn = mannwhitneyu(li_nn["pct_parent_leads"], sp_nn["pct_parent_leads"])
print(f"  Sensitivity excl. Neutrophil (n={len(s122)}): Lineage_id (n={len(li_nn)}, med_R={li_nn['med_R'].median():.2f}x, leads={100*li_nn['pct_parent_leads'].median():.1f}%) vs Shared_pathway (n={len(sp_nn)}, med_R={sp_nn['med_R'].median():.2f}x, leads={100*sp_nn['pct_parent_leads'].median():.1f}%), P_R={p_r_nn:.2e}, P_leads={p_l_nn:.2e}")

# 5. Merge Master 141-Signature Multi-Modal Table!
print("\n=== 5. CROSS-MODALITY CONCORDANCE (9-CANCER scRNA vs DEPMAP vs GEOMX vs BRCA24 BULK) ===")
epi_sh = tum.groupby("signature")["sh_epithelial"].median().rename("med_shapley_epi")
str_sh = tum.groupby("signature")["sh_stroma"].median().rename("med_shapley_str")
mye_sh = tum.groupby("signature")["sh_myeloid"].median().rename("med_shapley_myel")
tnk_sh = tum.groupby("signature")["sh_T_NK"].median().rename("med_shapley_tnk")
neu_sh = tum.groupby("signature")["sh_Neutrophil"].median().rename("med_shapley_neut")
b_sh   = tum.groupby("signature")["sh_B"].median().rename("med_shapley_B")

master = summ.merge(
    dep[["signature", "depmap_n_genes", "depmap_epi_med_frac_ge1", "depmap_epi_med_mean_log2", "depmap_epi_med_pct"]],
    on="signature", how="left"
).merge(
    geomx[["signature", "n_genes_covered", "panck_pos_med_pct", "panck_neg_med_pct",
           "diff_med_pct_pos_minus_neg", "diff_med_log2q3_pos_minus_neg",
           "n_patients_panck_pos_gt_neg_pct", "panck_pos_med_loq", "wilcox_p_pct"]],
    on="signature", how="left"
).merge(
    brca[["signature", "brca_sc_par_mol_share", "brca_sc_epi_mol_share", "rho_bulk_vs_scAll",
          "rho_bulk_vs_parent_intrinsic", "rho_bulk_vs_parent_frac", "rho_bulk_vs_epi_intrinsic"]],
    on="signature", how="left"
).merge(
    pd.concat([epi_sh, str_sh, mye_sh, tnk_sh, neu_sh, b_sh], axis=1), on="signature", how="left"
)
master.to_csv(os.path.join(RES, "master_141sigs_multimodal_audit.tsv"), sep="\t", index=False)

ne = master[master["named_parent"] != "epithelial"].copy()
print(f"Non-epithelial signatures: n={len(ne)}")
for xcol, ycol, label in [
    ("pct_epi_leads", "depmap_epi_med_mean_log2", "9-cancer scRNA %Epi-leads vs DepMap 889 epi-line mean log2"),
    ("pct_epi_leads", "depmap_epi_med_frac_ge1", "9-cancer scRNA %Epi-leads vs DepMap 889 epi-line >=1 TPM frac"),
    ("med_shapley_epi", "depmap_epi_med_mean_log2", "9-cancer scRNA med Epi Shapley vs DepMap 889 epi-line mean log2"),
    ("pct_epi_leads", "diff_med_pct_pos_minus_neg", "9-cancer scRNA %Epi-leads vs GeoMx PanCK+ minus PanCK- pct"),
    ("med_shapley_epi", "diff_med_pct_pos_minus_neg", "9-cancer scRNA med Epi Shapley vs GeoMx PanCK+ minus PanCK- pct"),
    ("depmap_epi_med_mean_log2", "diff_med_pct_pos_minus_neg", "DepMap 889 epi-line mean log2 vs GeoMx PanCK+ minus PanCK- pct"),
    ("brca_sc_par_mol_share", "rho_bulk_vs_parent_frac", "BRCA24 scRNA parent mol share vs physical-bulk parent-frac rho"),
]:
    r, p = spearmanr(ne[xcol], ne[ycol], nan_policy="omit")
    print(f"  {label:66s}: rho = {r:+.3f} (P = {p:.2e})")

# Also check epithelial EMT signatures in GeoMx!
print("\nMalignant/Epithelial signatures in intact CRC GeoMx (PanCK+ vs PanCK-):")
epi_sigs = master[master["named_parent"] == "epithelial"][[
    "signature", "pct_parent_leads", "pct_str_leads", "most_freq_leader",
    "diff_med_pct_pos_minus_neg", "diff_med_log2q3_pos_minus_neg", "n_patients_panck_pos_gt_neg_pct"
]]
print(epi_sigs.to_string(index=False))

# Check DepMap & GeoMx design-type difference (non-epithelial only)
ne_li = ne[ne["design_type"] == "Lineage_identity"]
ne_sp = ne[ne["design_type"] == "Within_lineage_shared_pathway"]
_, p_dep = mannwhitneyu(ne_li["depmap_epi_med_mean_log2"], ne_sp["depmap_epi_med_mean_log2"])
_, p_gmx = mannwhitneyu(ne_li["diff_med_pct_pos_minus_neg"], ne_sp["diff_med_pct_pos_minus_neg"])
print(f"\nNon-epithelial Lineage_identity (n={len(ne_li)}) vs Shared_pathway (n={len(ne_sp)}):")
print(f"  DepMap epi-line mean log2: median {ne_li['depmap_epi_med_mean_log2'].median():.2f} vs {ne_sp['depmap_epi_med_mean_log2'].median():.2f} (P = {p_dep:.2e})")
print(f"  DepMap >=1 TPM fraction:   median {100*ne_li['depmap_epi_med_frac_ge1'].median():.1f}% vs {100*ne_sp['depmap_epi_med_frac_ge1'].median():.1f}%")
print(f"  GeoMx PanCK+ minus PanCK-: median {ne_li['diff_med_pct_pos_minus_neg'].median():+.3f} vs {ne_sp['diff_med_pct_pos_minus_neg'].median():+.3f} (P = {p_gmx:.2e})")

# 6. 32-signature IMvigor210 group simulation summary
print("\n=== 6. 32-SIGNATURE IMVIGOR210 GROUP-SIMULATION SUMMARY ===")
print(f"Signatures simulated: {len(sim)} across {sim['domain_group'].nunique()} domains")
r_nb, p_nb = spearmanr(sim["welch_z_gsva"], sim["nb_est_cv_indep"])
r_lg, p_lg = spearmanr(sim["welch_z_logz"], sim["lg_est_se_indep"])
print(f"NB GSVA:      Spearman rho(welch_z, est_cv_sim) = {r_nb:.4f} (P={p_nb:.2e}) | recovery err median={sim['nb_recovery_err'].median():.4f} (IQR {sim['nb_recovery_err'].quantile(0.25):.4f}-{sim['nb_recovery_err'].quantile(0.75):.4f})")
print(f"Log-Gaussian: Spearman rho(welch_z, est_se_sim) = {r_lg:.4f} (P={p_lg:.2e}) | recovery err median={sim['lg_recovery_err'].median():.4f} (max {sim['lg_recovery_err'].max():.4f})")
n_pos_inf_lg = int((sim["lg_est_se_indep"] >= 0.90).sum())
n_neg_inf_lg = int((sim["lg_est_se_indep"] <= 0.10).sum())
n_pos_inf_nb = int((sim["nb_est_cv_indep"] >= 0.85).sum())
n_neg_inf_nb = int((sim["nb_est_cv_indep"] <= 0.15).sum())
print(f"Log-Gaussian extremes: {n_pos_inf_lg} signatures >= 0.90, {n_neg_inf_lg} signatures <= 0.10 (total {n_pos_inf_lg + n_neg_inf_lg}/32 extreme)")
print(f"NB GSVA extremes:      {n_pos_inf_nb} signatures >= 0.85, {n_neg_inf_nb} signatures <= 0.15 (total {n_pos_inf_nb + n_neg_inf_nb}/32 extreme)")

# 7. Check Stress/HSP decoupling in BRCA24 matched physical bulk vs scRNA
print("\n=== 7. STRESS/HSP DISSOCIATION EFFECT IN BRCA24 MATCHED BULK vs scRNA ===")
hsp_sigs = [s for s in master["signature"] if any(k in s for k in ["Tstr", "Stress", "HSP"])]
print(master[master["signature"].isin(hsp_sigs)][[
    "signature", "named_parent", "pct_parent_leads", "depmap_epi_med_mean_log2",
    "diff_med_log2q3_pos_minus_neg", "rho_bulk_vs_scAll", "rho_bulk_vs_parent_intrinsic"
]].to_string(index=False))

# 8. SHA-256 checksums of OA source files
print("\n=== 8. OA SOURCE FILE CHECKSUMS ===")
oa_files = sorted(glob.glob(os.path.join(BASE, "oa_sources", "*.*")) + glob.glob(os.path.join(BASE, "oa_sources", "suppl_tables", "*.*")))
chk_rows = []
for fp in oa_files:
    if os.path.isfile(fp) and not fp.endswith(".xml"):
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        chk_rows.append({"file": os.path.relpath(fp, BASE), "bytes": os.path.getsize(fp), "sha256": h})
chk_df = pd.DataFrame(chk_rows)
chk_df.to_csv(os.path.join(RES, "oa_sources_sha256.tsv"), sep="\t", index=False)
print(f"Recorded SHA-256 checksums for {len(chk_df)} OA source files -> results/oa_sources_sha256.tsv")
