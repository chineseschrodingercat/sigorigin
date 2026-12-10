"""Sandbox Exp 2 (Prep): Export strictly held-out LOCO multi-cancer reference GEP matrices
and raw count bulk mixtures for CRC (n=11), Salcher NSCLC (n=17), and real physical bulk BRCA24 (n=24)
for official BayesPrism 2.2.3 execution in R."""
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "sota_baselines_20261210" / "bp_inputs"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

atlas = ReferenceAtlas()
all_samples = oa_mod.load_all_cohorts()
SIX_LINS = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}
mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
all_sig_genes = set(mem["gene"].astype(str))


def export_cohort(tag: str, exclude_cancer: str, bulk_counts: np.ndarray, bulk_pats: list, common_genes: pd.Index):
    """
    bulk_counts: (N, G) non-negative raw counts over common_genes.
    Exports:
      - {tag}_mixture.tsv (rows=patients, cols=genes)
      - {tag}_ref_gep.tsv (rows=cell_states, cols=genes) strictly excluding `exclude_cancer`
      - {tag}_ref_meta.tsv (cell_state, cell_type)
    """
    # Filter to genes expressed in at least 1 bulk sample and at least 1 ref state (preserving all sig genes present in common)
    r_ix = atlas.genes.get_indexer(common_genes)
    tr_ci = [i for i, c in enumerate(atlas.cancers) if c != exclude_cancer]

    ref_rows = []
    meta_rows = []
    for ci in tr_ci:
        cname = atlas.cancers[ci]
        for li, lname in enumerate(SIX_LINS):
            if lname == "Neutrophil" and cname not in GRAN_CANCERS:
                continue
            vec = np.nan_to_num(atlas.cancer_cpm[ci, atlas.lineages.index(lname), r_ix], nan=0.0)
            if vec.sum() <= 0:
                continue
            # Normalize each state profile to sum to 1e6 (GEP scale expected by BayesPrism input.type="GEP")
            vec = 1e6 * vec / vec.sum()
            ref_rows.append(vec)
            meta_rows.append({"cell_state": f"{cname}__{lname}", "cell_type": lname})

    ref_mat = np.stack(ref_rows, axis=0)  # (S_states, G)
    # Keep genes with nonzero expression in BOTH ref and bulk, plus all signature genes with >0 in ref
    in_sig = np.array([g in all_sig_genes for g in common_genes])
    keep = ((ref_mat.sum(axis=0) > 0) & (bulk_counts.sum(axis=0) > 0)) | (in_sig & (ref_mat.sum(axis=0) > 0))
    # Also restrict to top informative/expressed genes + all signature genes if >12,000? Keep ALL ~14k expressed genes!
    kept_genes = common_genes[keep]
    ref_keep = ref_mat[:, keep]
    # Re-normalize ref states to sum to 1e6 over kept genes
    ref_keep = 1e6 * ref_keep / np.maximum(ref_keep.sum(axis=1, keepdims=True), 1e-9)
    bulk_keep = np.maximum(bulk_counts[:, keep], 0.0)

    df_mix = pd.DataFrame(bulk_keep, index=bulk_pats, columns=kept_genes)
    df_ref = pd.DataFrame(ref_keep, index=[m["cell_state"] for m in meta_rows], columns=kept_genes)
    df_meta = pd.DataFrame(meta_rows)

    df_mix.to_csv(OUT / f"{tag}_mixture.tsv", sep="\t")
    df_ref.to_csv(OUT / f"{tag}_ref_gep.tsv", sep="\t")
    df_meta.to_csv(OUT / f"{tag}_ref_meta.tsv", sep="\t", index=False)
    print(f"[EXPORT] {tag:14s}: mix={df_mix.shape}, ref={df_ref.shape}, sig_genes_kept={int(in_sig[keep].sum())}")


# 1. CRC (n=11 primary tumors)
crc_recs = sorted([(pat, gi, mat) for (co, pat, tis), (gi, mat, tot, canc) in all_samples.items() if tis == "tumor" and co == "CRC"])
cg_crc = pd.Index(sorted(set(crc_recs[0][1].astype(str)).intersection(atlas.genes)))
ix_crc = crc_recs[0][1].get_indexer(cg_crc)
mix_crc = np.stack([mat[:, ix_crc].sum(axis=0) for _, _, mat in crc_recs], axis=0)
export_cohort("CRC", "CRC", mix_crc, [p for p, _, _ in crc_recs], cg_crc)

# 2. Salcher NSCLC (n=17 primary tumors)
ns_recs = sorted([(pat, gi, mat) for (co, pat, tis), (gi, mat, tot, canc) in all_samples.items() if tis == "tumor" and co == "NSCLC_Salcher"])
cg_ns = pd.Index(sorted(set(ns_recs[0][1].astype(str)).intersection(atlas.genes)))
ix_ns = ns_recs[0][1].get_indexer(cg_ns)
mix_ns = np.stack([mat[:, ix_ns].sum(axis=0) for _, _, mat in ns_recs], axis=0)
export_cohort("NSCLC_Salcher", "NSCLC", mix_ns, [p for p, _, _ in ns_recs], cg_ns)

# 3. BRCA24 Real Physical Bulk RNA-seq (n=24 matched breast tumors)
bulk_df = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
if not bulk_df.index.is_unique:
    bulk_df = bulk_df.groupby(bulk_df.index).sum()
d_sc = np.load(PAN / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
sc_genes = pd.Index(d_sc["genes"].astype(str))
sc_pats = [str(k[1]) for k in d_sc["keys"]]
common_pats = sorted(set(bulk_df.columns).intersection(sc_pats))
cg_br = pd.Index(sorted(set(bulk_df.index.astype(str)).intersection(sc_genes).intersection(atlas.genes)))
mix_br = np.nan_to_num(bulk_df.loc[cg_br, common_pats].to_numpy(dtype=np.float64).T, nan=0.0)
export_cohort("BRCA24", "Breast", mix_br, common_pats, cg_br)
print("Exp 2 prep complete!")
