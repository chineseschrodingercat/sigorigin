"""Step 3 (R1-M2): Controlled paired signature derivation experiment.
Fixes discovery cohort (BRCA_Wu or NSCLC_Salcher), target parent lineage, target biological state
(8 author-annotated lineage-distinct subtypes, 4 author-annotated cycling subtypes, 8 shared-pathway
IFN/Stress states including Neutrophil IFN), and exact signature length (k = 20).
Compares:
  (A) Within-lineage DE only (standard sorted/subclustered scRNA-seq state discovery)
  (B) Cross-lineage specificity-filtered DE (same within-lineage ranking + discovery-cohort R_c >= 3x)
Outputs exact paired 20-gene signatures + independent reference target-state gene sets (disjoint
from both derived lists when scored on held-out cancers) for zero-leakage held-out evaluation.
"""
import io
import json
import tarfile
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
OUT  = ROOT / "temp" / "rev2_20261211"
OUT.mkdir(parents=True, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]

# Canonical seed modules ONLY for defining IFN / Stress cell states when no author fine cluster exists
SEEDS = {
    "IFN": ["ISG15", "IFIT1", "IFIT2", "IFIT3", "MX1", "MX2", "IFI6", "IFI44L", "OAS1", "OAS2", "OAS3", "RSAD2", "IRF7", "STAT1", "GBP1", "XAF1"],
    "Stress_HSP": ["HSPA1A", "HSPA1B", "HSP90AA1", "HSP90AB1", "HSPD1", "HSPE1", "DNAJB1", "HSPB1", "HSPA6", "BAG3", "JUN", "FOS", "IER2", "DUSP1"],
}

def compute_discovery_R(counts_csc, genes_u, inv, lin7_arr):
    """Compute discovery-cohort 7-lineage pooled CPM and per-gene R_c for every lineage."""
    n_g = len(genes_u)
    lin_umi = np.zeros((7, n_g), dtype=np.float64)
    for li, ln in enumerate(LINEAGES):
        ix = np.flatnonzero(lin7_arr == ln)
        if len(ix) > 0:
            vec = np.asarray(counts_csc[:, ix].sum(axis=1)).ravel()
            lin_umi[li] = np.bincount(inv, weights=vec, minlength=n_g)
    tot_by_lin = lin_umi.sum(axis=1)  # (7,)
    tot_all = tot_by_lin.sum()
    cpm = 1e6 * lin_umi / np.maximum(tot_by_lin[:, None], 1.0)
    R_mat = np.zeros((7, n_g), dtype=np.float64)
    for li in range(7):
        if tot_by_lin[li] <= 0:
            continue
        oth_umi = lin_umi.sum(axis=0) - lin_umi[li]
        oth_tot = tot_all - tot_by_lin[li]
        oth_cpm = 1e6 * oth_umi / max(oth_tot, 1.0)
        R_mat[li] = (cpm[li] + 0.1) / (oth_cpm + 0.1)
    return lin_umi, cpm, R_mat

def derive_pair(counts_csc, genes_raw, genes_u, inv, lin7_arr, R_mat,
                parent_lin, pos_mask, neg_mask, k=20, R_thresh=3.0, min_pct=0.10):
    """Strictly paired within-lineage DE vs cross-lineage-filtered DE (identical cells & length k)."""
    pi = LINEAGES.index(parent_lin)
    pos_ix = np.flatnonzero(pos_mask)
    neg_ix = np.flatnonzero(neg_mask)
    assert len(pos_ix) >= 50 and len(neg_ix) >= 50, f"Too few cells: {len(pos_ix)} vs {len(neg_ix)}"

    # Aggregate raw counts and detection rates in pos vs neg cells
    pos_mat = counts_csc[:, pos_ix]
    neg_mat = counts_csc[:, neg_ix]
    pos_sum_raw = np.asarray(pos_mat.sum(axis=1)).ravel()
    neg_sum_raw = np.asarray(neg_mat.sum(axis=1)).ravel()
    pos_det_raw = np.asarray((pos_mat > 0).sum(axis=1)).ravel()
    neg_det_raw = np.asarray((neg_mat > 0).sum(axis=1)).ravel()

    n_g = len(genes_u)
    pos_sum = np.bincount(inv, weights=pos_sum_raw, minlength=n_g)
    neg_sum = np.bincount(inv, weights=neg_sum_raw, minlength=n_g)
    pos_pct = np.bincount(inv, weights=pos_det_raw, minlength=n_g) / len(pos_ix)
    neg_pct = np.bincount(inv, weights=neg_det_raw, minlength=n_g) / len(neg_ix)

    pos_cpm = 1e6 * pos_sum / max(pos_sum.sum(), 1.0)
    neg_cpm = 1e6 * neg_sum / max(neg_sum.sum(), 1.0)
    log2fc = np.log2((pos_cpm + 10.0) / (neg_cpm + 10.0))

    # Exclude mitochondrial / ribosomal housekeeping noise only if standard? No, keep raw unbiased DE
    # except exclude MT- genes which are technical stress/lysis artifacts across all scRNA papers
    not_mt = np.array([not (g.startswith("MT-") or g.startswith("RP11-") or g.startswith("ENSG")) for g in genes_u])
    cand_within = not_mt & (pos_pct >= min_pct) & (log2fc > 0.25)
    cand_cross  = cand_within & (R_mat[pi] >= R_thresh)
    cand_cross_soft = not_mt & (pos_pct >= 0.05) & (log2fc > 0.10) & (R_mat[pi] >= R_thresh)

    # Order strictly by descending within-lineage log2FC
    order = np.argsort(-log2fc)
    within_genes = [str(genes_u[i]) for i in order if cand_within[i]][:k]
    cross_strict_all = [str(genes_u[i]) for i in order if cand_cross[i]]
    n_elig_strict = len(cross_strict_all)
    if n_elig_strict >= k:
        cross_genes = cross_strict_all[:k]
        cross_fill_mode = "strict_R3_fc025"
    else:
        cross_soft_all = [str(genes_u[i]) for i in order if cand_cross_soft[i]]
        if len(cross_soft_all) >= k:
            cross_genes = cross_soft_all[:k]
            cross_fill_mode = f"relaxed_fc010 (strict={n_elig_strict})"
        else:
            # Take all R >= R_thresh with log2FC > 0, ranked by log2FC
            cross_pos_all = [str(genes_u[i]) for i in order if not_mt[i] and R_mat[pi, i] >= R_thresh and log2fc[i] > 0]
            cross_genes = cross_pos_all[:k]
            cross_fill_mode = f"relaxed_fc0 (strict={n_elig_strict}, avail={len(cross_pos_all)})"

    # Also store top-80 within-lineage DE genes (excluding the top 20 within & cross genes) as an
    # INDEPENDENT held-out validation target for the exact biological state!
    # Wait: store full top-100 within-lineage DE genes so evaluator can drop exact overlap with ANY signature!
    ref_top100 = [str(genes_u[i]) for i in order if cand_within[i]][:100]

    # Compute discovery-cohort stats of the two k-gene panels
    g2i = {str(g): i for i, g in enumerate(genes_u)}
    w_fc = float(np.median([log2fc[g2i[g]] for g in within_genes]))
    c_fc = float(np.median([log2fc[g2i[g]] for g in cross_genes])) if cross_genes else np.nan
    w_R  = float(np.median([R_mat[pi, g2i[g]] for g in within_genes]))
    c_R  = float(np.median([R_mat[pi, g2i[g]] for g in cross_genes])) if cross_genes else np.nan
    jacc = len(set(within_genes) & set(cross_genes)) / max(len(set(within_genes) | set(cross_genes)), 1)

    return dict(
        n_pos=int(len(pos_ix)), n_neg=int(len(neg_ix)),
        k_within=len(within_genes), k_cross=len(cross_genes),
        n_elig_R3_fc025=int(n_elig_strict), cross_fill_mode=cross_fill_mode,
        disc_med_log2fc_within=round(w_fc, 3), disc_med_log2fc_cross=round(c_fc, 3),
        disc_med_R_within=round(w_R, 2), disc_med_R_cross=round(c_R, 2),
        jaccard_within_vs_cross=round(jacc, 3),
        within_genes=";".join(within_genes),
        cross_genes=";".join(cross_genes),
        ref_state_top100=";".join(ref_top100),
    )

def seed_high_low_masks(counts_csc, genes_raw, lin_mask, seed_list):
    """Identify top 20% vs bottom 50% cells by log-CP10K mean of canonical seed genes inside lin_mask."""
    ix_cells = np.flatnonzero(lin_mask)
    gidx = pd.Index(genes_raw)
    g_pos = [int(np.flatnonzero(gidx == g)[0]) for g in seed_list if (gidx == g).any()]
    sub = counts_csc[:, ix_cells]
    tot = np.maximum(np.asarray(sub.sum(axis=0)).ravel(), 1.0)
    seed_sub = sub[g_pos, :].toarray().astype(np.float64)
    sc = np.log1p(1e4 * seed_sub / tot[None, :]).mean(axis=0)
    q80, q50 = np.quantile(sc, 0.80), np.quantile(sc, 0.50)
    pos_m = np.zeros(len(lin_mask), dtype=bool)
    neg_m = np.zeros(len(lin_mask), dtype=bool)
    pos_m[ix_cells[sc >= q80]] = True
    neg_m[ix_cells[sc <= q50]] = True
    return pos_m, neg_m

rows = []

# =====================================================================
# DISCOVERY COHORT 1: BRCA_Wu (GSE176078, 26 primary tumors, 100,064 cells)
# =====================================================================
print("[1/2] Loading BRCA_Wu single-cell matrix (100,064 cells)...", flush=True)
tpath = PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
with tarfile.open(tpath, "r:gz") as tf:
    meta = pd.read_csv(tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/metadata.csv"))
    barcodes = pd.read_csv(tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/count_matrix_barcodes.tsv"), header=None)[0].astype(str).to_numpy()
    genes_raw = pd.read_csv(tf.extractfile("Wu_etal_2026" if False else "Wu_etal_2021_BRCA_scRNASeq/count_matrix_genes.tsv"), header=None)[0].astype(str).to_numpy()
    mtx_bytes = tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/count_matrix_sparse.mtx").read()
counts = mmread(io.BytesIO(mtx_bytes)).tocsc()
meta = meta.set_index(meta.columns[0]).reindex(barcodes).reset_index()
maj_map = {
    "T-cells": "T_NK", "Cancer Epithelial": "epithelial", "Normal Epithelial": "epithelial",
    "Myeloid": "myeloid", "Endothelial": "stroma", "CAFs": "stroma", "PVL": "stroma",
    "Plasmablasts": "B", "B-cells": "B",
}
lin7 = meta["celltype_major"].map(maj_map).fillna("other").to_numpy(dtype=object)
genes_u, inv = np.unique(genes_raw, return_inverse=True)
_, _, R_brca = compute_discovery_R(counts, genes_u, inv, lin7)

cmin = meta["celltype_minor"].astype(str).to_numpy()
cmaj = meta["celltype_major"].astype(str).to_numpy()

brca_tasks = [
    ("BRCA_Wu", "B",       "Plasmablasts",    "Lineage_distinct_subtype", "author_subtype",
     cmaj == "Plasmablasts", cmaj == "B-cells"),
    ("BRCA_Wu", "stroma",  "myCAF",           "Lineage_distinct_subtype", "author_subtype",
     cmin == "CAFs myCAF-like", (lin7 == "stroma") & (cmin != "CAFs myCAF-like")),
    ("BRCA_Wu", "T_NK",    "NK_cells",        "Lineage_distinct_subtype", "author_subtype",
     cmin == "NK cells", (lin7 == "T_NK") & (cmin != "NK cells") & (cmin != "NKT cells")),
    ("BRCA_Wu", "myeloid", "Macrophage",      "Lineage_distinct_subtype", "author_subtype",
     cmin == "Macrophage", (lin7 == "myeloid") & (cmin != "Macrophage") & (cmin != "Cycling_Myeloid")),
    ("BRCA_Wu", "T_NK",    "Cycling_T",       "Shared_pathway_state",     "author_subtype",
     cmin == "Cycling T-cells", (lin7 == "T_NK") & (cmin != "Cycling T-cells")),
    ("BRCA_Wu", "myeloid", "Cycling_Myeloid", "Shared_pathway_state",     "author_subtype",
     cmin == "Cycling_Myeloid", (lin7 == "myeloid") & (cmin != "Cycling_Myeloid")),
]
for par, st_name, seed_key in [
    ("T_NK", "IFN", "IFN"), ("myeloid", "IFN", "IFN"), ("stroma", "IFN", "IFN"),
    ("T_NK", "Stress_HSP", "Stress_HSP"), ("myeloid", "Stress_HSP", "Stress_HSP"), ("stroma", "Stress_HSP", "Stress_HSP"),
]:
    pm, nm = seed_high_low_masks(counts, genes_raw, lin7 == par, SEEDS[seed_key])
    brca_tasks.append(("BRCA_Wu", par, st_name, "Shared_pathway_state", "seed_top20_vs_bot50", pm, nm))

for disc, par, st, st_cls, st_def, pm, nm in brca_tasks:
    d = derive_pair(counts, genes_raw, genes_u, inv, lin7, R_brca, par, pm, nm, k=20, R_thresh=3.0)
    d.update(discovery_cohort=disc, discovery_cancer="Breast", parent_lineage=par,
             state_name=st, state_class=st_cls, state_definition=st_def)
    rows.append(d)
    print(f"  [BRCA_Wu | {par:8s} | {st:16s}] n_elig_R3={d['n_elig_R3_fc025']:3d} | discR {d['disc_med_R_within']:5.1f}->{d['disc_med_R_cross']:5.1f} | fc {d['disc_med_log2fc_within']:.2f}->{d['disc_med_log2fc_cross']:.2f} | jacc={d['jaccard_within_vs_cross']:.2f}", flush=True)

del counts

# =====================================================================
# DISCOVERY COHORT 2: NSCLC_Salcher (17 untreated primary NSCLC, 65,766 cells)
# =====================================================================
print("\n[2/2] Loading NSCLC_Salcher single-cell matrix (65,766 cells)...", flush=True)
def col_h5(g):
    if isinstance(g, h5py.Dataset): return g.asstr()[:]
    return np.where(g["codes"][:] >= 0, g["categories"].asstr()[:][g["codes"][:]], "")

groups_s = {
    "Neutrophils": "Neutrophil", "Epithelial cell": "epithelial",
    "Macrophage/Monocyte": "myeloid", "cDC": "myeloid", "pDC": "myeloid",
    "B cell": "B", "Plasma cell": "B", "T cell": "T_NK", "NK cell": "T_NK",
    "Mast cell": "other", "Endothelial cell": "stroma", "Stromal": "stroma",
}
with h5py.File(DATA / "tumor_attribution/lung_extended.h5ad", "r") as f:
    o = pd.DataFrame({k: col_h5(f["obs"][k]) for k in ("study", "origin", "donor_id", "ann_coarse", "ann_fine")})
    subset = o.study.str.contains("UKIM", case=False, regex=False) & o.origin.eq("tumor_primary")
    names_s = col_h5(f["raw/var/feature_name"]).astype(str)
    X = f["raw/X"]
    indptr = X["indptr"][:]
    sub_rows = np.flatnonzero(subset)
    # Extract sparse rows cleanly in chunks
    blocks = np.split(sub_rows, np.flatnonzero(np.diff(sub_rows) > 1) + 1)
    mats_r = []
    for blk in blocks:
        s0, s1 = int(blk[0]), int(blk[-1]) + 1
        l, r = int(indptr[s0]), int(indptr[s1])
        mats_r.append(csr_matrix((X["data"][l:r], X["indices"][l:r], indptr[s0:s1+1] - l), shape=(s1 - s0, len(names_s))))
    from scipy.sparse import vstack
    counts_s = vstack(mats_r).T.tocsc()  # genes x cells
    o_sub = o.iloc[sub_rows].reset_index(drop=True)

lin7_s = o_sub["ann_coarse"].map(groups_s).fillna("other").to_numpy(dtype=object)
af_s = o_sub["ann_fine"].astype(str).to_numpy()
genes_us, inv_s = np.unique(names_s, return_inverse=True)
_, _, R_nsclc = compute_discovery_R(counts_s, genes_us, inv_s, lin7_s)

nsclc_tasks = [
    ("NSCLC_Salcher", "T_NK", "CD8_Tex",  "Lineage_distinct_subtype", "author_subtype",
     af_s == "T cell CD8 terminally exhausted", (lin7_s == "T_NK") & (af_s != "T cell CD8 terminally exhausted")),
    ("NSCLC_Salcher", "T_NK", "Treg",     "Lineage_distinct_subtype", "author_subtype",
     af_s == "T cell regulatory", (lin7_s == "T_NK") & (af_s != "T cell regulatory")),
    ("NSCLC_Salcher", "B",    "Plasma",   "Lineage_distinct_subtype", "author_subtype",
     af_s == "Plasma cell", af_s == "B cell"),
    ("NSCLC_Salcher", "T_NK", "NK_cells", "Lineage_distinct_subtype", "author_subtype",
     af_s == "NK cell", (lin7_s == "T_NK") & (af_s != "NK cell") & (af_s != "T cell NK-like")),
    ("NSCLC_Salcher", "T_NK", "Dividing_TNK", "Shared_pathway_state", "author_subtype",
     np.isin(af_s, ["T cell CD4 dividing", "T cell CD8 dividing", "NK cell dividing"]),
     (lin7_s == "T_NK") & (~np.isin(af_s, ["T cell CD4 dividing", "T cell CD8 dividing", "NK cell dividing"]))),
    ("NSCLC_Salcher", "myeloid", "Dividing_Myeloid", "Shared_pathway_state", "author_subtype",
     af_s == "Myeloid dividing", (lin7_s == "myeloid") & (af_s != "Myeloid dividing")),
]
for par, st_name, seed_key in [
    ("Neutrophil", "IFN", "IFN"),
    ("T_NK", "Stress_HSP", "Stress_HSP"),
]:
    pm, nm = seed_high_low_masks(counts_s, names_s, lin7_s == par, SEEDS[seed_key])
    nsclc_tasks.append(("NSCLC_Salcher", par, st_name, "Shared_pathway_state", "seed_top20_vs_bot50", pm, nm))

for disc, par, st, st_cls, st_def, pm, nm in nsclc_tasks:
    d = derive_pair(counts_s, names_s, genes_us, inv_s, lin7_s, R_nsclc, par, pm, nm, k=20, R_thresh=3.0)
    d.update(discovery_cohort=disc, discovery_cancer="NSCLC", parent_lineage=par,
             state_name=st, state_class=st_cls, state_definition=st_def)
    rows.append(d)
    print(f"  [NSCLC | {par:10s} | {st:16s}] n_elig_R3={d['n_elig_R3_fc025']:3d} | discR {d['disc_med_R_within']:5.1f}->{d['disc_med_R_cross']:5.1f} | fc {d['disc_med_log2fc_within']:.2f}->{d['disc_med_log2fc_cross']:.2f} | jacc={d['jaccard_within_vs_cross']:.2f}", flush=True)

df_out = pd.DataFrame(rows)
df_out.to_csv(OUT / "r1m2_derived_paired_signatures.tsv", sep="\t", index=False)
print(f"\nSaved {len(df_out)} controlled paired signatures to {OUT / 'r1m2_derived_paired_signatures.tsv'}")
