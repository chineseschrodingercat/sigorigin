"""Build standardized 7-lineage raw-UMI pseudobulk atlas across 9 major solid cancer types
(~145 primary human tumors + 16 paired blood specimens) inside data/pan_literature_20261209/atlas_pseudobulks/.

Strictly READ-ONLY on official project directories.
Exact 7 lineages matching manuscript Fig. 7:
  LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
"""
from pathlib import Path
import gzip, tarfile, io, re
import numpy as np
import pandas as pd
import h5py
from scipy.io import mmread
from scipy.sparse import csr_matrix

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
BASE = ROOT / r"data\pan_literature_20261209"
DL = BASE / "oa_sc_downloads"
OUT = BASE / "atlas_pseudobulks"
OUT.mkdir(parents=True, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]

# Identical independent depth-2 marker gates from analysis_4_pancancer_icb_phase_diagram.py
MARKERS_DEPTH2 = {
    "Neutrophil": "FCGR3B CSF3R CEACAM8 CXCR2".split(),
    "Epithelial": "EPCAM KRT8 KRT18 KRT19".split(),
    "Myeloid": "LST1 CTSS TYROBP FCER1G".split(),
    "T/NK": "CD3D CD3E NKG7 KLRD1".split(),
    "B/plasma": "CD79A CD79B MS4A1 MZB1".split(),
    "Endothelial": "PECAM1 VWF CLDN5 EMCN".split(),
    "Stromal": "COL1A1 COL1A2 DCN LUM".split(),
}
GATE_TO_LIN7 = {
    "Neutrophil": "Neutrophil",
    "Myeloid": "myeloid",
    "Epithelial": "epithelial",
    "T/NK": "T_NK",
    "B/plasma": "B",
    "Stromal": "stroma",
    "Endothelial": "stroma",
    "Conflicting": "other",
    "Unassigned": "other",
}

def save_cohort_npz(cohort_name, samples_dict):
    """samples_dict: {(cohort, patient, tissue): (gene_index, mat_7xG)}"""
    # Verify common genes within cohort
    first_key = next(iter(samples_dict))
    genes = samples_dict[first_key][0].astype(str).to_numpy()
    keys = []
    mats = []
    for (co, pat, tis), (gi, mat) in sorted(samples_dict.items()):
        if not np.array_equal(gi.astype(str).to_numpy(), genes):
            # Reindex to common intersection
            common = sorted(set.intersection(*(set(v[0].astype(str)) for v in samples_dict.values())))
            genes = np.array(common, dtype=str)
            keys, mats = [], []
            for (co2, pat2, tis2), (gi2, mat2) in sorted(samples_dict.items()):
                ix = pd.Index(gi2.astype(str)).get_indexer(genes)
                keys.append((co2, str(pat2), tis2))
                mats.append(mat2[:, ix].astype(np.float64))
            break
        keys.append((co, str(pat), tis))
        mats.append(mat.astype(np.float64))
    arr = np.stack(mats, axis=0)  # (N_samples, 7, N_genes)
    dest = OUT / f"{cohort_name}.npz"
    np.savez_compressed(dest, genes=genes, keys=np.array(keys, dtype=object), counts=arr, lineages=np.array(LINEAGES))
    # Print summary
    tot_umi = arr.sum(axis=2)  # (N, 7)
    frac = tot_umi / np.maximum(tot_umi.sum(axis=1, keepdims=True), 1.0)
    med_f = {LINEAGES[i]: round(float(np.median(frac[:, i])) * 100, 2) for i in range(7)}
    print(f"[SAVED] {cohort_name:18s}: n={arr.shape[0]:3d} specimens, G={arr.shape[2]:5d} genes | median RNA%={med_f}", flush=True)


def extract_salcher_ukim():
    """17 untreated BD Rhapsody primary NSCLC tumors from local lung.h5ad (Salcher Cancer Cell 2022)."""
    dest = OUT / "NSCLC_Salcher.npz"
    if dest.exists():
        print("[SKIP] NSCLC_Salcher.npz exists", flush=True); return
    print("[RUN] Extracting NSCLC_Salcher UKIM-V (17 untreated primary tumors)...", flush=True)
    def col(g):
        if isinstance(g, h5py.Dataset): return g.asstr()[:]
        return np.where(g["codes"][:] >= 0, g["categories"].asstr()[:][g["codes"][:]], "")
    groups = {
        "Neutrophils": "Neutrophil",
        "Epithelial cell": "epithelial",
        "Macrophage/Monocyte": "myeloid", "cDC": "myeloid", "pDC": "myeloid",
        "B cell": "B", "Plasma cell": "B",
        "T cell": "T_NK", "NK cell": "T_NK",
        "Mast cell": "other",
        "Endothelial cell": "stroma", "Stromal": "stroma",
    }
    with h5py.File(DATA / "tumor_attribution/lung_extended.h5ad", "r") as f:
        o = pd.DataFrame({k: col(f["obs"][k]) for k in ("study", "origin", "donor_id", "ann_coarse")})
        subset = o.study.str.contains("UKIM", case=False, regex=False) & o.origin.eq("tumor_primary")
        names = pd.Index(col(f["raw/var/feature_name"]))
        # Deduplicate gene symbols if any
        uniq_genes, inv = np.unique(names.to_numpy(dtype=str), return_inverse=True)
        X = f["raw/X"]
        p = X["indptr"][:]
        sub_rows = np.flatnonzero(subset)
        breaks = np.flatnonzero(np.diff(sub_rows) > 1) + 1
        blocks = np.split(sub_rows, breaks)
        donors = sorted(o.loc[subset, "donor_id"].unique())
        prof = {d: np.zeros((7, len(uniq_genes)), dtype=np.float64) for d in donors}
        for block in blocks:
            for start in range(block[0], block[-1] + 1, 3000):
                stop = min(start + 3000, block[-1] + 1)
                left, right = p[start], p[stop]
                v = X["data"][left:right]
                cm = csr_matrix((v, X["indices"][left:right], p[start:stop + 1] - left), shape=(stop - start, len(names)))
                m = o.iloc[start:stop].reset_index(drop=True)
                m["lin7"] = m["ann_coarse"].map(groups).fillna("other")
                for (d, l7), ridx in m.groupby(["donor_id", "lin7"]).indices.items():
                    vec = np.asarray(cm[ridx].sum(axis=0, dtype=np.float64)).ravel()
                    prof[d][LINEAGES.index(l7)] += np.bincount(inv, weights=vec, minlength=len(uniq_genes))
    samples = {("NSCLC_Salcher", d, "tumor"): (pd.Index(uniq_genes), prof[d]) for d in donors}
    save_cohort_npz("NSCLC_Salcher", samples)


def extract_ccrcc_vilnius():
    """6 verified primary ccRCC tumors (P4..P9) from local vilnius_atlas.h5ad (Zvirblyte Commun Biol 2024)."""
    dest = OUT / "ccRCC_Vilnius.npz"
    if dest.exists():
        print("[SKIP] ccRCC_Vilnius.npz exists", flush=True); return
    print("[RUN] Extracting ccRCC_Vilnius (6 verified primary tumors, 7 lineages)...", flush=True)
    VERIFIED_PATS = {"P4", "P5", "P6", "P7", "P8", "P9"}
    with h5py.File(DATA / "tumor_attribution/vilnius_atlas.h5ad", "r") as f:
        o = f["obs"]
        def dec(k): return o["__categories"][k].asstr()[:][o[k][:]]
        cells = pd.DataFrame({k: dec(k) for k in ("patient", "tissue", "broad_cell_type", "cell_group", "cell_type")})
        x = f["X"]
        mat = csr_matrix((x["data"][:].astype(np.float64), x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"])
        genes = pd.Index(f["var/_index"].asstr()[:])
        # Independent neutrophil check + fine cell_type mapping
        neut_ix = genes.get_indexer(["FCGR3B", "CSF3R", "CEACAM8", "CXCR2"])
        neut_ix = neut_ix[neut_ix >= 0]
        is_neut = np.asarray((mat[:, neut_ix] > 0).sum(axis=1)).ravel() >= 2
        cells["is_neut"] = is_neut
        cells["row"] = np.arange(len(cells))
        sub = cells[(cells.tissue == "Tumor") & (cells.patient.isin(VERIFIED_PATS))].copy()
        def map_vilnius(row):
            if row["is_neut"]:
                return "Neutrophil"
            ct = row["cell_type"]
            cg = row["cell_group"]
            if "B cell" in ct or "Plasma" in ct or "B-cell" in ct:
                return "B"
            if cg == "Lymphoid cells":
                return "T_NK"
            if "Mast" in ct:
                return "other"
            if cg == "Myeloid cells":
                return "myeloid"
            if cg in ("Tumor cells", "Epithelial"):
                return "epithelial"
            if cg in ("Endothelium", "Stromal"):
                return "stroma"
            return "other"
        sub["lin7"] = sub.apply(map_vilnius, axis=1)
        samples = {}
        for pat, g in sub.groupby("patient"):
            m7 = np.zeros((7, len(genes)), dtype=np.float64)
            for l7, grp in g.groupby("lin7"):
                m7[LINEAGES.index(l7)] = np.asarray(mat[grp["row"].to_numpy()].sum(axis=0)).ravel()
            samples[("ccRCC_Vilnius", pat, "tumor")] = (genes, m7)
    save_cohort_npz("ccRCC_Vilnius", samples)


def extract_hnscc_bill():
    """Package the 23 extracted primary HNSCC tumors into .npz."""
    dest = OUT / "HNSCC_Bill.npz"
    if dest.exists():
        print("[SKIP] HNSCC_Bill.npz exists", flush=True); return
    pb_path = OUT / "HNSCC_Bill_primary_7lin_pseudobulk.tsv.gz"
    if not pb_path.exists():
        print("[WAIT] HNSCC TSV not ready yet", flush=True); return
    print("[RUN] Packaging HNSCC_Bill (23 primary tumors)...", flush=True)
    pb = pd.read_table(pb_path, index_col=0)
    genes = pd.Index(pb.index.astype(str))
    pats = sorted(set(c.split("__")[0] for c in pb.columns))
    samples = {}
    for pat in pats:
        m7 = np.zeros((7, len(genes)), dtype=np.float64)
        for l_i, lin in enumerate(LINEAGES):
            col = f"{pat}__{lin}"
            if col in pb.columns:
                m7[l_i] = pb[col].to_numpy(dtype=np.float64)
        samples[("HNSCC_Bill", pat, "tumor")] = (genes, m7)
    save_cohort_npz("HNSCC_Bill", samples)


def extract_brca_wu():
    """26 primary breast tumors (ER+/HER2+/TNBC, Wu Nature Genetics 2021, GSE176078)."""
    dest = OUT / "BRCA_Wu.npz"
    if dest.exists():
        print("[SKIP] BRCA_Wu.npz exists", flush=True); return
    print("[RUN] Extracting BRCA_Wu (26 primary breast tumors, 100,064 cells)...", flush=True)
    tpath = DL / "GSE176078_Wu_etal_2021_BRCA_scRNASeq.tar.gz"
    with tarfile.open(tpath, "r:gz") as tf:
        meta = pd.read_csv(tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/metadata.csv"))
        barcodes = pd.read_csv(tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/count_matrix_barcodes.tsv"), header=None)[0].astype(str).to_numpy()
        genes_raw = pd.read_csv(tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/count_matrix_genes.tsv"), header=None)[0].astype(str).to_numpy()
        mtx_bytes = tf.extractfile("Wu_etal_2021_BRCA_scRNASeq/count_matrix_sparse.mtx").read()
    counts = mmread(io.BytesIO(mtx_bytes)).tocsc()  # genes x cells
    assert counts.shape == (len(genes_raw), len(barcodes))
    meta = meta.set_index(meta.columns[0]).reindex(barcodes).reset_index()
    # Map author celltype_major -> 7 lineages, checking independent neutrophil gate inside Myeloid
    maj_map = {
        "T-cells": "T_NK",
        "Cancer Epithelial": "epithelial",
        "Normal Epithelial": "epithelial",
        "Myeloid": "myeloid",
        "Endothelial": "stroma",
        "CAFs": "stroma",
        "PVL": "stroma",
        "Plasmablasts": "B",
        "B-cells": "B",
    }
    lin7 = meta["celltype_major"].map(maj_map).fillna("other").to_numpy(dtype=object)
    # Check neutrophil marker gate inside Myeloid (preserving pure lineage identity if neutrophils exist)
    gidx = pd.Index(genes_raw)
    neut_ix = [i for i in gidx.get_indexer(["FCGR3B", "CSF3R", "CEACAM8", "CXCR2"]) if i >= 0]
    if neut_ix:
        n_hits = np.asarray((counts[neut_ix, :] > 0).sum(axis=0)).ravel()
        lin7[(lin7 == "myeloid") & (n_hits >= 2)] = "Neutrophil"
    meta["lin7"] = lin7
    uniq_genes, inv = np.unique(genes_raw, return_inverse=True)
    samples = {}
    for pat, grp in meta.groupby("orig.ident"):
        m7 = np.zeros((7, len(uniq_genes)), dtype=np.float64)
        for l7, sub in grp.groupby("lin7"):
            cidx = sub.index.to_numpy()
            vec = np.asarray(counts[:, cidx].sum(axis=1)).ravel()
            m7[LINEAGES.index(l7)] += np.bincount(inv, weights=vec, minlength=len(uniq_genes))
        samples[("BRCA_Wu", str(pat), "tumor")] = (pd.Index(uniq_genes), m7)
    save_cohort_npz("BRCA_Wu", samples)


def extract_ovarian_hgsoc():
    """11 treatment-naive Ovarian HGSOC tumors (Zhang/Lahtinen Nat Commun 2022, GSE165897)."""
    dest = OUT / "HGSOC_Ovarian.npz"
    if dest.exists():
        print("[SKIP] HGSOC_Ovarian.npz exists", flush=True); return
    print("[RUN] Extracting HGSOC_Ovarian (11 treatment-naive tumors)...", flush=True)
    meta = pd.read_csv(DL / "GSE165897_cellInfo_HGSOC.tsv.gz", sep="\t")
    naive = meta[meta["treatment_phase"] == "treatment-naive"].copy()
    keep_cells = set(naive["cell"].astype(str))
    # Map cell_subtype cleanly to 7 lineages
    def map_ov(row):
        ct = str(row["cell_type"])
        st = str(row["cell_subtype"])
        if ct == "EOC": return "epithelial"
        if st in ("T-cells", "NK", "ILC"): return "T_NK"
        if st in ("B-cells", "Plasma-cells"): return "B"
        if st in ("Macrophages", "DC-1", "DC-2", "pDC"): return "myeloid"
        if ct == "Stromal" or st.startswith("CAF") or st in ("Endothelial", "Mesothelial"): return "stroma"
        return "other"
    naive["lin7"] = naive.apply(map_ov, axis=1)
    cell_to_patlin = dict(zip(naive["cell"].astype(str), zip(naive["patient_id"].astype(str), naive["lin7"])))
    pats = sorted(naive["patient_id"].astype(str).unique())

    # Stream-read the UMI counts TSV (genes x cells) keeping only treatment-naive columns!
    with gzip.open(DL / "GSE165897_UMIcounts_HGSOC.tsv.gz", "rt", encoding="utf-8") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        # Check whether col 0 is empty/gene header or first cell
        # Inspect first cell match
        cell_cols = header[1:] if header[0] not in cell_to_patlin else header
        offset = 1 if header[0] not in cell_to_patlin else 0
        # Build column index groups per (pat, lin_idx)
        col_groups = {p: [[] for _ in range(7)] for p in pats}
        col_indices_needed = []
        col_targets = []
        for ci, cname in enumerate(cell_cols):
            if cname in cell_to_patlin:
                p, l7 = cell_to_patlin[cname]
                col_indices_needed.append(ci)
                col_targets.append((p, LINEAGES.index(l7)))
        print(f"  Matched {len(col_indices_needed):,} treatment-naive cells across {len(pats)} patients", flush=True)
        # Map each needed col to a group id for fast bincount per gene row
        grp_keys = [(p, li) for p in pats for li in range(7)]
        grp_map = {k: idx for idx, k in enumerate(grp_keys)}
        col_idx_arr = np.array(col_indices_needed, dtype=np.int32)
        col_grp_arr = np.array([grp_map[t] for t in col_targets], dtype=np.int32)
        n_grps = len(grp_keys)

        genes = []
        rows_agg = []
        for line_i, line in enumerate(fh):
            parts = line.rstrip("\n").split("\t")
            gname = parts[0]
            vals = np.fromiter((float(parts[offset + ci]) for ci in col_idx_arr), dtype=np.float64, count=len(col_idx_arr))
            agg = np.bincount(col_grp_arr, weights=vals, minlength=n_grps)
            genes.append(gname)
            rows_agg.append(agg)
            if (line_i + 1) % 5000 == 0:
                print(f"    processed {line_i+1} genes...", flush=True)
    M = np.vstack(rows_agg)  # (G, n_grps)
    uniq_genes, inv = np.unique(np.array(genes, dtype=str), return_inverse=True)
    samples = {}
    for pi, p in enumerate(pats):
        m7 = np.zeros((7, len(uniq_genes)), dtype=np.float64)
        for li in range(7):
            vec = M[:, pi * 7 + li]
            m7[li] = np.bincount(inv, weights=vec, minlength=len(uniq_genes))
        samples[("HGSOC_Ovarian", p, "tumor")] = (pd.Index(uniq_genes), m7)
    save_cohort_npz("HGSOC_Ovarian", samples)


def extract_pdac_steele():
    """16 primary PDAC tumors (Steele Nature Cancer 2020, GSE155698) using identical depth-2 lineage marker gates."""
    dest = OUT / "PDAC_Steele.npz"
    if dest.exists():
        print("[SKIP] PDAC_Steele.npz exists", flush=True); return
    print("[RUN] Extracting PDAC_Steele (16 primary PDAC tumors, depth-2 independent gates)...", flush=True)
    marker_genes = sum(MARKERS_DEPTH2.values(), [])
    pat_mats = {}
    with tarfile.open(DL / "GSE155698_RAW.tar", "r") as outer:
        members = [m for m in outer.getmembers() if "PDAC_TISSUE_" in m.name and m.name.endswith(".tar.gz")]
        for mem in sorted(members, key=lambda x: x.name):
            # Patient ID: pool 11A and 11B into PDAC_11
            m_id = re.search(r"PDAC_TISSUE_(\d+)", mem.name).group(1)
            pat = f"PDAC_{int(m_id):02d}"
            raw_bytes = outer.extractfile(mem).read()
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as inner:
                inames = inner.getnames()
                mtx_cand = [n for n in inames if n.endswith("matrix.mtx.gz") or n.endswith("matrix.mtx")]
                if mtx_cand:
                    mtx_f = mtx_cand[0]
                    feat_f = [n for n in inames if ("features.tsv" in n or "genes.tsv" in n)][0]
                    mb = inner.extractfile(mtx_f).read()
                    if mtx_f.endswith(".gz"): mb = gzip.decompress(mb)
                    counts = mmread(io.BytesIO(mb)).tocsr()
                    fb = inner.extractfile(feat_f).read()
                    if feat_f.endswith(".gz"): fb = gzip.decompress(fb)
                    gs = pd.read_csv(io.BytesIO(fb), sep="\t", header=None)
                    if gs.shape[1] > 2:
                        good = gs.iloc[:, 2].eq("Gene Expression").to_numpy()
                        counts = counts[good]
                        gs = gs[good]
                    genes = gs.iloc[:, 1].astype(str).to_numpy()
                else:
                    h5_f = [n for n in inames if n.endswith(".h5")][0]
                    hb = inner.extractfile(h5_f).read()
                    with h5py.File(io.BytesIO(hb), "r") as hf:
                        g = hf["matrix"]
                        shape = tuple(g["shape"][:])
                        # 10x h5 stores CSC (genes x cells)
                        from scipy.sparse import csc_matrix
                        counts = csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape).tocsr()
                        genes = g["features/name"].asstr()[:]
                        if "feature_type" in g["features"]:
                            ft = g["features/feature_type"].asstr()[:]
                            good = ft == "Gene Expression"
                            counts = counts[good]
                            genes = genes[good]
            # Filter out empty droplets / very low UMI cells (<500 UMIs) since GSE155698 uses filtered_feature_bc_matrix
            cell_umis = np.asarray(counts.sum(axis=0)).ravel()
            keep_c = cell_umis >= 500
            counts = counts[:, keep_c].tocsr()
            row_idx = pd.Index(genes)
            mc = []
            for _, glist in MARKERS_DEPTH2.items():
                pos = [np.flatnonzero(row_idx == g)[0] for g in glist if (row_idx == g).any()]
                if pos:
                    mc.append(np.asarray((counts[pos] > 0).sum(axis=0)).ravel())
                else:
                    mc.append(np.zeros(counts.shape[1], dtype=int))
            mc = np.column_stack(mc)
            gates = mc >= 2
            gates[gates[:, 0], 2] = False  # Neutrophil supersedes Myeloid
            n_hit = gates.sum(axis=1)
            labels = np.where(n_hit == 1, np.array(list(MARKERS_DEPTH2))[gates.argmax(axis=1)],
                              np.where(n_hit == 0, "Unassigned", "Conflicting"))
            uniq_genes, inv = np.unique(genes, return_inverse=True)
            m7 = np.zeros((7, len(uniq_genes)), dtype=np.float64)
            for raw_cls in np.unique(labels):
                cmask = labels == raw_cls
                if not cmask.any(): continue
                vec = np.asarray(counts[:, cmask].sum(axis=1)).ravel()
                m7[LINEAGES.index(GATE_TO_LIN7[raw_cls])] += np.bincount(inv, weights=vec, minlength=len(uniq_genes))
            if pat in pat_mats:
                g0, m0 = pat_mats[pat]
                assert np.array_equal(g0, uniq_genes)
                pat_mats[pat] = (g0, m0 + m7)
            else:
                pat_mats[pat] = (uniq_genes, m7)
            print(f"  [OK] {mem.name} -> {pat}: {int(keep_c.sum())} cells (Neut={int((labels=='Neutrophil').sum())}, Epi={int((labels=='Epithelial').sum())}, Str={int(((labels=='Stromal')|(labels=='Endothelial')).sum())})", flush=True)
    samples = {("PDAC_Steele", pat, "tumor"): (pd.Index(g), m) for pat, (g, m) in pat_mats.items()}
    save_cohort_npz("PDAC_Steele", samples)


if __name__ == "__main__":
    extract_hnscc_bill()
    extract_ccrcc_vilnius()
    extract_brca_wu()
    extract_ovarian_hgsoc()
    extract_pdac_steele()
    extract_salcher_ukim()
    print("\nALL NEW COHORT PSEUDOBULKS EXTRACTED!", flush=True)
