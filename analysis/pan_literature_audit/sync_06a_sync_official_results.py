"""Sync all rev2 verified tables cleanly into data/pan_literature_audit/results/ (ZERO stale dual columns!),
export updated CRC held-out pruned genes for GeoMx R check, and rebuild pan_literature_by_cancer.tsv."""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"e:\public_oncology_ideas_20261121")
PAN  = ROOT / "data" / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "rev2_20261211"

# 1. Export CRC-held-out pruned gene list for updated 22 pruned cores (for 07c_geomx_pruned_val.R!)
pf = pd.read_csv(OUT / "rev2_pruning_strict_by_fold.tsv", sep="\t")
ps = pd.read_csv(OUT / "rev2_pruning_strict_summary.tsv", sep="\t")
mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_g = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}
resc22 = set(ps.loc[ps["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"]), "signature"])

crc_rows = []
for _, r in pf[(pf["held_out_cancer"] == "CRC") & (pf["signature"].isin(resc22))].iterrows():
    sig = r["signature"]; par = r["named_parent"]
    for g in [x for x in str(r["kept_genes"]).split(";") if x]:
        crc_rows.append(dict(signature=sig, named_parent=par, mode="pruned_noCRC", gene=g))
    for g in sig_g[sig]:
        crc_rows.append(dict(signature=sig, named_parent=par, mode="original", gene=g))
pd.DataFrame(crc_rows).to_csv(RES / "loco_crc_heldout_pruned_genes.tsv", sep="\t", index=False)
print(f"Exported CRC held-out pruned genes for {len(resc22)} cores ({len(crc_rows)} rows)", flush=True)

# 2. Rebuild pan_literature_by_cancer.tsv cleanly from SingleR patient table (for Fig. 2a heatmap!)
pat_sr = pd.read_csv(OUT / "rev2_pan_literature_9cancers_patients_singler.tsv.gz", sep="\t")
byc_rows = []
for (sig, par, dom, dt, canc, tis), g in pat_sr.groupby(["signature", "named_parent", "domain_group", "design_type", "cancer", "tissue"]):
    lead_counts = g["leading_lineage"].value_counts()
    modal_lead = str(lead_counts.index[0])
    byc_rows.append(dict(
        signature=sig, named_parent=par, domain_group=dom, design_type=dt,
        cancer=canc, tissue=tis, n_specimens=len(g),
        pct_parent_leads=float(g["parent_leads"].mean()) * 100.0,
        pct_mol_gt50=float((g["parent_mol_share"] > 0.5).mean()) * 100.0,
        med_f=float(g["parent_rna_fraction"].median()),
        med_R=float(g["parent_rel_density"].median()),
        med_mol_share=float(g["parent_mol_share"].median()),
        med_shapley=float(g["parent_score_share"].median()),
        modal_leader=modal_lead,
    ))
byc_df = pd.DataFrame(byc_rows)
byc_df.to_csv(RES / "pan_literature_by_cancer.tsv", sep="\t", index=False)
print(f"Rebuilt pan_literature_by_cancer.tsv: {len(byc_df)} rows", flush=True)

# 3. Clean overwrite of ALL official results tables with single-source-of-truth rev2 files!
sync_map = [
    ("sigorigin_pancancer_ref_bundle_rev2.npz", "sigorigin_pancancer_ref_bundle.npz"),
    ("rev2_oa_compendium_catalog.tsv", "oa_compendium_catalog.tsv"),
    ("rev2_pan_literature_9cancers_patients_singler.tsv.gz", "pan_literature_9cancers_patients.tsv.gz"),
    ("rev2_master_141sigs_multimodal_audit.tsv", "master_141sigs_multimodal_audit.tsv"),
    ("rev2_fig1b_points_audit.tsv.gz", "fig1b_points_audit.tsv.gz"),
    ("rev2_crosspatient_8cohorts_n134.tsv", "extended_crosspatient_gsva_bridge.tsv"),
    ("rev2_crosspatient_9cancers_n145.tsv", "crosspatient_9cancers_n145.tsv"),
    ("rev2_loso_24_published_studies.tsv", "loso_24_published_studies.tsv"),
    ("rev2_r1m1_pdac_bladder_bounds.tsv", "r1m1_pdac_bladder_bounds.tsv"),
    ("rev2_r1m2_controlled_derivation_heldout.tsv", "r1m2_controlled_derivation_heldout.tsv"),
    ("r1m2_derived_paired_signatures.tsv", "r1m2_derived_paired_signatures.tsv"),
    ("rev2_loco_1260_unified.tsv", "loco_with_bulk_fhat_and_medratio.tsv"),
    ("rev2_loco_7cancers_retrained_6train1test.tsv", "loco_7cancers_retrained_6train1test.tsv"),
    ("rev2_loco_sensitivity_matrix.tsv", "loco_sensitivity_matrix.tsv"),
    ("rev2_loco_operating_characteristics.tsv", "loco_operating_characteristics.tsv"),
    ("rev2_l2co_9c_36pairs.tsv", "loco_l2co_pairwise_ranking.tsv"),
    ("rev2_l2co_7c_21pairs.tsv", "loco_l2co_7c_21pairs.tsv"),
    ("rev2_nested_bootstrap_400.tsv", "loco_nested_bootstrap_400.tsv"),
    ("rev2_brca24_matched24_benchmark.tsv", "brca24_matched24_benchmark.tsv"),
    ("rev2_pruning_strict_by_fold.tsv", "pruning_strict_by_fold.tsv"),
    ("rev2_pruning_strict_summary.tsv", "pruning_strict_summary.tsv"),
    ("rev2_pruning_multimodal_validation.tsv", "loco_pruning_multimodal_validation.tsv"),
    ("rev2_r3m4_same_cancer_pruning_clinical.tsv", "r3m4_same_cancer_pruning_clinical.tsv"),
    ("rev2_granulocyte_deconv_unified.tsv", "granulocyte_tumors_deconv_bayesprism.tsv"),
    ("rev2_brca24_deconv_unified.tsv", "brca24_physical_bulk_deconv_bayesprism.tsv"),
    ("rev2_semisynthetic_orthogonal_bleed.tsv", "semisynthetic_orthogonal_bleed.tsv"),
    ("rev2_tcga_141sigs_dual_dna_audit.tsv", "tcga_141sigs_dual_dna_audit.tsv"),
    ("rev2_tcga_30cancers_lenTPM_vs_RSEM.tsv", "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv"),
    ("rev2_tcga_pruning_nonoverlapping.tsv", "tcga_pruning_nonoverlapping.tsv"),
]
for src, dst in sync_map:
    sp = OUT / src
    assert sp.exists(), f"Missing {sp}"
    shutil.copy2(sp, RES / dst)
print(f"Cleanly synced {len(sync_map)} official tables into {RES}", flush=True)

# Also archive the SingleR PDAC & Bladder pseudobulks into atlas_pseudobulks/ (preserving originals with _orig2m suffix!)
atlas_dir = PAN / "atlas_pseudobulks"
if (atlas_dir / "PDAC_Steele.npz").exists() and not (atlas_dir / "PDAC_Steele_orig2m.npz").exists():
    shutil.copy2(atlas_dir / "PDAC_Steele.npz", atlas_dir / "PDAC_Steele_orig2m.npz")
shutil.copy2(OUT / "singler_pseudobulks/PDAC_Steele_SingleR.npz", atlas_dir / "PDAC_Steele_SingleR.npz")
shutil.copy2(OUT / "singler_pseudobulks/Bladder_Tran_SingleR.npz", atlas_dir / "Bladder_Tran_SingleR.npz")
print("Archived SingleR PDAC & Bladder .npz pseudobulks cleanly!", flush=True)
