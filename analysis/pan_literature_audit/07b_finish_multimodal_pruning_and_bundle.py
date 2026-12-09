"""
Upgrade 3B Part 2: Independent Multi-Modal Validation of Strictly LOCO-Pruned Signatures
  - DepMap 24Q4 (889 pure epithelial-organ cancer lines; zero DepMap used in pruning)
  - BRCA24 matched physical bulk (GSE176078; strictly Breast-held-out pruned lists)
  - IMvigor210 clinical cohort (n=298 via crc9.full_imvigor; strictly Bladder-held-out pruned lists)
  - Exports CRC-held-out pruned gene lists for intact CRC GeoMx validation (`07c_geomx_pruned_val.R`)
  - Exports compact Pan-Cancer Reference Bundle for Upgrade 4 (`sigorigin` toolkit)

Strictly sandboxed inside data/pan_literature_audit/.
"""
import os, sys, time, shutil, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
CODE = ROOT / "source code"
BASE = ROOT / r"data\pan_literature_audit"
RES  = BASE / "results"

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)

spec = importlib.util.spec_from_file_location("oa_audit", str(BASE / "scripts" / "03_build_oa_compendium_and_audit.py"))
oa_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oa_mod)

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

LINEAGES = oa_mod.LINEAGES
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}
R_MIN_PRIMARY = 3.0
K_MIN = 5

all_samples = oa_mod.load_all_cohorts()
mem_df = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sp_df  = pd.read_csv(RES / "loco_loco_pruning_summary.tsv", sep="\t")
sig_genes_dict = {sig: g["gene"].astype(str).tolist() for sig, g in mem_df.groupby("signature")}

# Build unified 20,856-gene 9-cancer + blood 7-lineage CPM & R arrays (~6s)
gene_cohort_counts, cohort_seen = {}, {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in all_samples.items():
    if tis != "tumor": continue
    if co not in cohort_seen:
        cohort_seen[co] = set(gi)
        for g in cohort_seen[co]:
            gene_cohort_counts[g] = gene_cohort_counts.get(g, 0) + 1
sig_gene_set = set(mem_df["gene"].astype(str).unique())
common_genes = sorted([g for g, c in gene_cohort_counts.items() if c >= 5 or g in sig_gene_set])
common_idx = pd.Index(common_genes)
n_g = len(common_genes)

cancers = sorted({cancer for (co, pat, tis), (_, _, _, cancer) in all_samples.items() if tis == "tumor"})
cancer_counts = {c: np.zeros((7, n_g), dtype=np.float64) for c in cancers}
cancer_tot_umi = {c: np.zeros(7, dtype=np.float64) for c in cancers}
cancer_lin_f_list = {c: [] for c in cancers}
blood_counts = np.zeros((7, n_g), dtype=np.float64)
blood_tot_umi = np.zeros(7, dtype=np.float64)
blood_lin_f_list = []

for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items()):
    pos = common_idx.get_indexer(gi)
    vm = pos >= 0
    if tis == "tumor":
        cancer_counts[cancer][:, pos[vm]] += mat[:, vm]
        cancer_tot_umi[cancer] += tot_umi
        if tot_umi.sum() > 0:
            cancer_lin_f_list[cancer].append(tot_umi / tot_umi.sum())
    elif tis == "blood":
        blood_counts[:, pos[vm]] += mat[:, vm]
        blood_tot_umi += tot_umi
        if tot_umi.sum() > 0:
            blood_lin_f_list.append(tot_umi / tot_umi.sum())

cancer_cpm, cancer_R, cancer_med_f = {}, {}, {}
for c in cancers:
    tc = cancer_tot_umi[c]
    cpm = np.zeros((7, n_g), dtype=np.float64)
    for li in range(7):
        if tc[li] > 0:
            cpm[li] = (cancer_counts[c][li] / tc[li]) * 1e6
    cancer_cpm[c] = cpm
    R_mat = np.zeros((7, n_g), dtype=np.float64)
    tac = cancer_counts[c].sum(axis=0)
    tau = tc.sum()
    for li in range(7):
        ou = tau - tc[li]
        if tc[li] > 0 and ou > 0:
            ocpm = ((tac - cancer_counts[c][li]) / ou) * 1e6
            R_mat[li] = (cpm[li] + 0.05) / (ocpm + 0.05)
            R_mat[li, cancer_counts[c][li] == 0] = 0.0
        else:
            R_mat[li] = np.nan
    cancer_R[c] = R_mat
    cancer_med_f[c] = np.median(np.vstack(cancer_lin_f_list[c]), axis=0)

blood_cpm = np.zeros((7, n_g), dtype=np.float64)
blood_R   = np.zeros((7, n_g), dtype=np.float64)
bac, bau = blood_counts.sum(axis=0), blood_tot_umi.sum()
for li in range(7):
    if blood_tot_umi[li] > 0:
        blood_cpm[li] = (blood_counts[li] / blood_tot_umi[li]) * 1e6
        ou = bau - blood_tot_umi[li]
        ocpm = ((bac - blood_counts[li]) / ou) * 1e6
        blood_R[li] = (blood_cpm[li] + 0.05) / (ocpm + 0.05)
        blood_R[li, blood_counts[li] == 0] = 0.0
    else:
        blood_R[li] = np.nan
blood_med_f = np.median(np.vstack(blood_lin_f_list), axis=0)

def get_train_gene_R(held_c, par_idx):
    par_name = LINEAGES[par_idx]
    train_cs = [c for c in cancers if c != held_c]
    if par_name == "Neutrophil":
        train_cs = [c for c in train_cs if c in GRAN_CANCERS]
    st_R = np.vstack([cancer_R[c][par_idx] for c in train_cs])
    st_c = np.vstack([cancer_cpm[c][par_idx] for c in train_cs])
    with np.errstate(all="ignore"):
        mR = np.nanmedian(st_R, axis=0)
        fp = np.nanmean(st_c > 0.5, axis=0)
    return np.where(np.isfinite(mR) & (fp >= 0.5), mR, 0.0)

# Strictly held-out pruned gene lists for CRC (GeoMx), Breast (BRCA24), Bladder (IMvigor210)
resc = sp_df[(sp_df["orig_pct_leads"] < 0.50) & (sp_df["n_genes_orig"] >= 6) & (sp_df["status"] == "RESCUABLE")].copy()
resc = resc.sort_values("delta_pct_leads", ascending=False)

heldout_lists = {"CRC": {}, "Breast": {}, "Bladder": {}}
crc_rows = []
for _, r in resc.iterrows():
    sig, par = r["signature"], r["named_parent"]
    pi = LINEAGES.index(par)
    glist = sig_genes_dict[sig]
    for hc in ("CRC", "Breast", "Bladder"):
        tR = get_train_gene_R(hc, pi)
        kept = [g for g in glist if g in common_idx and tR[common_idx.get_loc(g)] >= R_MIN_PRIMARY]
        if len(kept) >= K_MIN:
            heldout_lists[hc][sig] = kept
            if hc == "CRC":
                for g in kept:
                    crc_rows.append({"signature": sig, "named_parent": par, "mode": "pruned_noCRC", "gene": g})
                for g in glist:
                    crc_rows.append({"signature": sig, "named_parent": par, "mode": "original", "gene": g})

pd.DataFrame(crc_rows).to_csv(RES / "loco_crc_heldout_pruned_genes.tsv", sep="\t", index=False)

# 1. DepMap 24Q4 (889 pure epithelial-organ cancer lines)
print("\n=== LOADING DEPMAP 24Q4, BRCA24 PHYSICAL BULK & IMVIGOR210 ===")
dep_expr = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
dep_expr.columns = [c.split(" ")[0] for c in dep_expr.columns]
dep_mod  = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/Model.csv")
non_heme = dep_mod[~dep_mod["OncotreeLineage"].isin(["Myeloid", "Lymphoid", "Normal"])].copy()
non_epi_lin = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Skin", "Eye", "Fibroblast"}
epi_models = non_heme[~non_heme["OncotreeLineage"].isin(non_epi_lin)]["ModelID"]
epi_ids = [m for m in epi_models if m in dep_expr.index]
dep_sub = dep_expr.loc[epi_ids]
dep_cols = set(dep_sub.columns)

# 2. BRCA24 matched physical bulk
brca_bulk = pd.read_csv(BASE / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
brca_sc_npz = np.load(BASE / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
brca_sc_keys = [str(k[1]) for k in brca_sc_npz["keys"]]
brca_sc_cnt = brca_sc_npz["counts"]
matched_pts = sorted(set(brca_sc_keys).intersection(set(brca_bulk.columns)))
brca_bulk_m = brca_bulk[matched_pts]
brca_bulk_cpm = brca_bulk_m.div(brca_bulk_m.sum(axis=0), axis=1) * 1e6
brca_bulk_pct = np.log2(1.0 + brca_bulk_cpm).rank(axis=0, pct=True)
brca_key_idx = {p: i for i, p in enumerate(brca_sc_keys)}
brca_f_mat = np.vstack([brca_sc_cnt[brca_key_idx[p]].sum(axis=1) / brca_sc_cnt[brca_key_idx[p]].sum() for p in matched_pts])

# 3. IMvigor210 via crc9.full_imvigor()
pheno, tpm, _ = crc9.full_imvigor()
ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
tpm_ev = tpm.loc[:, ev]
imv_y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()
imv_pct = np.log2(1.0 + tpm_ev).rank(axis=0, pct=True)

ANCHORS = {
    "stroma":     sig_genes_dict["Bagaev_CAF"],
    "T_NK":       sig_genes_dict["Bagaev_T_cells"],
    "myeloid":    sig_genes_dict["Bagaev_Macrophages"],
    "B":          sig_genes_dict["Bagaev_B_cells"],
    "Neutrophil": sig_genes_dict["Bagaev_Neutrophil_signature"],
    "epithelial": sig_genes_dict["Bagaev_Proliferation_rate"],
}
anchor_scores_imv = {
    k: imv_pct.loc[[g for g in ag if g in imv_pct.index]].mean(axis=0).values
    for k, ag in ANCHORS.items()
}

val_rows = []
for _, r in resc.iterrows():
    sig, par = r["signature"], r["named_parent"]
    pi = LINEAGES.index(par)
    g_orig = sig_genes_dict[sig]
    g_cons = [g for g in str(r["consensus_kept_genes"]).split(";") if g and g != "nan"]

    # DepMap (zero DepMap used during pruning!)
    go_d = [g for g in g_orig if g in dep_cols]
    gp_d = [g for g in g_cons if g in dep_cols]
    dep_orig = float(dep_sub[go_d].mean(axis=1).median()) if go_d else np.nan
    dep_prun = float(dep_sub[gp_d].mean(axis=1).median()) if gp_d else np.nan
    dep_f1_o = float((dep_sub[go_d] >= 1.0).mean(axis=1).median()) if go_d else np.nan
    dep_f1_p = float((dep_sub[gp_d] >= 1.0).mean(axis=1).median()) if gp_d else np.nan

    # BRCA24 physical bulk (strictly Breast-held-out pruned list!)
    g_br = heldout_lists["Breast"].get(sig, [])
    go_b = [g for g in g_orig if g in brca_bulk_pct.index]
    gp_b = [g for g in g_br if g in brca_bulk_pct.index]
    if len(go_b) >= 2 and len(gp_b) >= 2 and par != "Neutrophil":
        rho_b_o = spearmanr(brca_bulk_pct.loc[go_b].mean(axis=0).values, brca_f_mat[:, pi])[0]
        rho_b_p = spearmanr(brca_bulk_pct.loc[gp_b].mean(axis=0).values, brca_f_mat[:, pi])[0]
    else:
        rho_b_o = rho_b_p = np.nan

    # IMvigor210 biological alignment (strictly Bladder-held-out pruned list!)
    g_bl = heldout_lists["Bladder"].get(sig, [])
    go_i = [g for g in g_orig if g in imv_pct.index]
    gp_i = [g for g in g_bl if g in imv_pct.index]
    if len(go_i) >= 2 and len(gp_i) >= 2 and par in anchor_scores_imv:
        sc_o = imv_pct.loc[go_i].mean(axis=0).values
        sc_p = imv_pct.loc[gp_i].mean(axis=0).values
        rho_imv_o = spearmanr(sc_o, anchor_scores_imv[par])[0]
        rho_imv_p = spearmanr(sc_p, anchor_scores_imv[par])[0]
        auc_imv_o = roc_auc_score(imv_y, sc_o)
        auc_imv_p = roc_auc_score(imv_y, sc_p)
    else:
        rho_imv_o = rho_imv_p = auc_imv_o = auc_imv_p = np.nan

    val_rows.append({
        "signature": sig, "named_parent": par, "design_type": r["design_type"],
        "n_orig": int(r["n_genes_orig"]), "n_pruned_med": float(r["med_genes_kept"]),
        "loco_orig_leads": float(r["orig_pct_leads"]), "loco_pruned_leads": float(r["pruned_pct_leads"]),
        "loco_delta_leads": float(r["delta_pct_leads"]),
        "depmap_orig_log2": dep_orig, "depmap_pruned_log2": dep_prun,
        "depmap_delta_log2": (dep_prun - dep_orig) if np.isfinite(dep_prun) and np.isfinite(dep_orig) else np.nan,
        "depmap_orig_f1": dep_f1_o, "depmap_pruned_f1": dep_f1_p,
        "brca24_bulk_orig_rho": rho_b_o, "brca24_bulk_pruned_rho": rho_b_p,
        "imv_anchor_orig_rho": rho_imv_o, "imv_anchor_pruned_rho": rho_imv_p,
        "imv_auc_orig": auc_imv_o, "imv_auc_pruned": auc_imv_p,
    })

val_df = pd.DataFrame(val_rows)
val_df.to_csv(RES / "loco_pruning_multimodal_validation.tsv", sep="\t", index=False)

ne_v = val_df[val_df["named_parent"] != "epithelial"].dropna(subset=["depmap_delta_log2"])
_, p_dep_v = wilcoxon(ne_v["depmap_pruned_log2"], ne_v["depmap_orig_log2"])
print(f"\n1. DepMap 889 pure epithelial lines (non-epithelial rescued signatures, n={len(ne_v)}):")
print(f"   Mean log2(1+TPM): median {ne_v['depmap_orig_log2'].median():.2f} -> {ne_v['depmap_pruned_log2'].median():.2f} (delta {ne_v['depmap_delta_log2'].median():+.2f}, Wilcoxon P = {p_dep_v:.2e})")
print(f"   >=1 TPM fraction: median {100*ne_v['depmap_orig_f1'].median():.1f}% -> {100*ne_v['depmap_pruned_f1'].median():.1f}%")

imv_v = val_df.dropna(subset=["imv_anchor_orig_rho", "imv_anchor_pruned_rho"])
_, p_imv_v = wilcoxon(imv_v["imv_anchor_pruned_rho"], imv_v["imv_anchor_orig_rho"])
print(f"\n2. IMvigor210 clinical cohort (n=298, strictly Bladder-held-out pruned lists, n={len(imv_v)}):")
print(f"   Correlation with faithful parent anchor: median rho {imv_v['imv_anchor_orig_rho'].median():+.3f} -> {imv_v['imv_anchor_pruned_rho'].median():+.3f} (Wilcoxon P = {p_imv_v:.2e})")

brca_v = val_df.dropna(subset=["brca24_bulk_orig_rho", "brca24_bulk_pruned_rho"])
_, p_br_v = wilcoxon(brca_v["brca24_bulk_pruned_rho"], brca_v["brca24_bulk_orig_rho"])
print(f"\n3. BRCA24 matched physical bulk (strictly Breast-held-out pruned lists, n={len(brca_v)}):")
print(f"   Correlation with scRNA parent RNA fraction: median rho {brca_v['brca24_bulk_orig_rho'].median():+.3f} -> {brca_v['brca24_bulk_pruned_rho'].median():+.3f} (Wilcoxon P = {p_br_v:.2e})")

print("\nTOP 18 RESCUED SIGNATURES ACROSS ALL INDEPENDENT MODALITIES:")
print(val_df[["signature", "named_parent", "n_orig", "n_pruned_med", "loco_orig_leads", "loco_pruned_leads",
              "depmap_orig_log2", "depmap_pruned_log2", "imv_anchor_orig_rho", "imv_anchor_pruned_rho",
              "brca24_bulk_orig_rho", "brca24_bulk_pruned_rho"]].head(18).to_string(index=False))

# Export compact Pan-Cancer Reference Bundle for Upgrade 4 (`sigorigin`)!
dep_med_log2 = np.full(n_g, np.nan, dtype=np.float32)
dep_frac_ge1 = np.full(n_g, np.nan, dtype=np.float32)
for i, g in enumerate(common_genes):
    if g in dep_cols:
        v = dep_sub[g].values
        dep_med_log2[i] = float(np.median(v))
        dep_frac_ge1[i] = float(np.mean(v >= 1.0))

ref_out = RES / "sigorigin_pancancer_ref_bundle.npz"
np.savez_compressed(
    ref_out,
    genes=np.array(common_genes, dtype=object),
    cancers=np.array(cancers, dtype=object),
    lineages=np.array(LINEAGES, dtype=object),
    gran_cancers=np.array(sorted(GRAN_CANCERS), dtype=object),
    cancer_cpm=np.stack([cancer_cpm[c] for c in cancers], axis=0).astype(np.float32),
    cancer_R=np.stack([cancer_R[c] for c in cancers], axis=0).astype(np.float32),
    cancer_med_f=np.stack([cancer_med_f[c] for c in cancers], axis=0).astype(np.float32),
    blood_cpm=blood_cpm.astype(np.float32),
    blood_R=blood_R.astype(np.float32),
    blood_med_f=blood_med_f.astype(np.float32),
    depmap_epi_med_log2=dep_med_log2,
    depmap_epi_frac_ge1=dep_frac_ge1,
)
pkg_data = BASE / "sigorigin_pkg" / "sigorigin" / "data"
pkg_data.mkdir(parents=True, exist_ok=True)
shutil.copy2(ref_out, pkg_data / "sigorigin_pancancer_ref_bundle.npz")
print(f"\nSaved compact reference bundle: {ref_out} ({ref_out.stat().st_size / 1e6:.2f} MB) -> copied to sigorigin/data/")
print(f"DONE in {time.time()-t0:.1f}s!")
