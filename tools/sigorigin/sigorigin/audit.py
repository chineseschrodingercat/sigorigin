"""
sigorigin.audit — Axis 1 Cellular Provenance, Eq. (1) Traffic-Light Standard,
Zero-scRNA Bulk-NNLS Abundance Estimation & State-Preserving Pruning Engine.

Uses the compact pre-computed 9-cancer + blood + DepMap 24Q4 reference bundle
(`sigorigin/data/sigorigin_pancancer_ref_bundle.npz`) to audit ANY user-supplied
gene signature in < 1 second without downloading raw scRNA-seq atlases.
"""
from __future__ import annotations
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata, spearmanr

# Exact 7-lineage Shapley masks & weights (precomputed once at import)
N_LIN = 7
_MASKS_7 = (np.arange(1 << N_LIN)[:, None] & (1 << np.arange(N_LIN))) != 0
_SHAPLEY_IX = [np.flatnonzero(~_MASKS_7[:, i]) for i in range(N_LIN)]
_SHAPLEY_W = [
    np.array([1.0 / (N_LIN * comb(N_LIN - 1, int(k))) for k in _MASKS_7[ix].sum(axis=1)])
    for ix in _SHAPLEY_IX
]

LINEAGE_ALIASES = {
    "neutrophil": "Neutrophil", "neutrophils": "Neutrophil", "neut": "Neutrophil", "granulocyte": "Neutrophil",
    "myeloid": "myeloid", "macrophage": "myeloid", "macrophages": "myeloid", "monocyte": "myeloid", "dc": "myeloid",
    "epithelial": "epithelial", "cancer": "epithelial", "malignant": "epithelial", "tumor": "epithelial",
    "t_nk": "T_NK", "t/nk": "T_NK", "tcell": "T_NK", "t_cell": "T_NK", "t": "T_NK", "cd8": "T_NK", "cd4": "T_NK", "nk": "T_NK",
    "b": "B", "bcell": "B", "b_cell": "B", "plasma": "B", "tls": "B",
    "stroma": "stroma", "fibroblast": "stroma", "caf": "stroma", "endothelial": "stroma", "stromal": "stroma",
}

HGNC_ALIAS_MAP = {
    "IL8": "CXCL8", "CTGF": "CCN2", "FAM101B": "RFLNB", "HIST1H2BC": "H2BC4",
    "C19orf59": "MCEMP1", "EMR2": "ADGRE2", "EMR3": "ADGRE3", "GPR97": "ADGRG3",
    "LIRRB2": "LILRB2", "FIGF": "VEGFD", "KIAA0125": "FAM30A", "PTRPC": "PTPRC",
}


def normalize_lineage(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in LINEAGE_ALIASES:
        return LINEAGE_ALIASES[key]
    raise ValueError(
        f"Unrecognized parent lineage '{name}'. Choose from: "
        "Neutrophil, myeloid, epithelial, T_NK, B, stroma."
    )


def _shapley_7(mat: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Exact 7-lineage Shapley decomposition of within-specimen midrank percentile score."""
    target = mat[:, indices]
    keep = np.ones(mat.shape[1], dtype=bool)
    keep[indices] = False
    background = np.sort(mat[:, keep].sum(axis=0))
    values = _MASKS_7 @ target
    scores = (
        len(indices) + 1
        + np.searchsorted(background, values, "left")
        + np.searchsorted(background, values, "right")
    ).mean(axis=1) / (2.0 * mat.shape[1])
    parts = np.empty(N_LIN, dtype=np.float64)
    for i in range(N_LIN):
        ix = _SHAPLEY_IX[i]
        parts[i] = np.dot(_SHAPLEY_W[i], scores[ix | (1 << i)] - scores[ix])
    s = parts.sum()
    return parts / s if s > 0 else np.full(N_LIN, np.nan)


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman rank correlation between x and y controlling for z."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 5:
        return float("nan")
    rx, ry, rz = rankdata(x[mask]), rankdata(y[mask]), rankdata(z[mask])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan")
    if np.std(rz) < 1e-12:
        return float(np.corrcoef(rx, ry)[0, 1])
    bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(bx) < 1e-12 or np.std(by) < 1e-12:
        return float("nan")
    return float(np.corrcoef(bx, by)[0, 1])


def traffic_light_from_share(mol_share: float) -> str:
    """Equation (1) traffic-light verdict (heuristic defaults: 50% / 20%)."""
    if not np.isfinite(mol_share):
        return "UNKNOWN"
    if mol_share >= 0.50:
        return "GREEN"
    if mol_share >= 0.20:
        return "AMBER"
    return "RED"


class ReferenceAtlas:
    """Lightweight pre-computed 9-cancer + blood + DepMap 24Q4 reference bundle."""

    def __init__(self, bundle_path: str | Path | None = None):
        if bundle_path is None:
            bundle_path = Path(__file__).parent / "data" / "sigorigin_pancancer_ref_bundle.npz"
        self.bundle_path = Path(bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Reference bundle not found at {self.bundle_path}")
        d = np.load(self.bundle_path, allow_pickle=True)
        self.genes = pd.Index(d["genes"].astype(str))
        self.cancers = [str(x) for x in d["cancers"]]
        self.lineages = [str(x) for x in d["lineages"]]
        self.gran_cancers = set(str(x) for x in d["gran_cancers"])
        self.cancer_cpm = d["cancer_cpm"].astype(np.float64)     # (9, 7, n_g)
        self.cancer_R = d["cancer_R"].astype(np.float64)         # (9, 7, n_g)
        self.cancer_med_f = d["cancer_med_f"].astype(np.float64) # (9, 7)
        self.blood_cpm = d["blood_cpm"].astype(np.float64)       # (7, n_g)
        self.blood_R = d["blood_R"].astype(np.float64)           # (7, n_g)
        self.blood_med_f = d["blood_med_f"].astype(np.float64)   # (7,)
        self.depmap_log2 = d["depmap_epi_med_log2"].astype(np.float64)
        self.depmap_f1 = d["depmap_epi_frac_ge1"].astype(np.float64)
        self.has_patient_ranks = "pat_within_rank_u8" in d.files
        if self.has_patient_ranks:
            self.pat_rank_u8 = d["pat_within_rank_u8"]
            self.pat_cidx = d["pat_within_cancer_idx"]
            self.pat_lidx = d["pat_within_lineage_idx"]
            self.anchor_gene_indices = [np.asarray(x, dtype=np.int32) for x in d["anchor_gene_indices"]]
        else:
            self.pat_rank_u8 = None
            self.pat_cidx = None
            self.pat_lidx = None
            self.anchor_gene_indices = []

    def resolve_genes(self, genes: list[str]) -> tuple[list[str], np.ndarray, list[str]]:
        """Map gene symbols (with HGNC alias fallback) onto the reference universe."""
        matched_names, matched_ix, missing = [], [], []
        seen_ix = set()
        for raw_g in genes:
            g = str(raw_g).strip()
            if not g:
                continue
            cand = g if g in self.genes else HGNC_ALIAS_MAP.get(g, g)
            if cand in self.genes:
                ix = int(self.genes.get_loc(cand))
                if ix not in seen_ix:
                    seen_ix.add(ix)
                    matched_names.append(cand)
                    matched_ix.append(ix)
            else:
                missing.append(g)
        return matched_names, np.array(matched_ix, dtype=int), missing

    def estimate_bulk_f_nnls(
        self,
        expr_df: pd.DataFrame,
        log_input: bool = False,
        top_k_per_lineage: int = 40,
        exclude_cancers: list[str] | None = None,
    ) -> dict:
        """
        Zero-scRNA target abundance estimation via row-scaled nonnegative least squares (NNLS).

        Builds a 6-lineage signature matrix (Neutrophil, myeloid, epithelial, T_NK, B, stroma;
        top 40 markers per lineage with training R >= 5x and CPM >= 20) strictly from the
        bundled pan-cancer single-cell reference and estimates median lineage RNA fractions
        f_hat across a user's bulk expression matrix (genes x samples).
        """
        excl = {c.strip().lower() for c in (exclude_cancers or [])}
        use_ci = [i for i, c in enumerate(self.cancers) if c.lower() not in excl]
        if not use_ci:
            raise ValueError("exclude_cancers excluded all bundled reference cancers.")
        six_lins = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
        lin_idx = [self.lineages.index(l) for l in six_lins]

        # Pan-cancer median CPM and R per lineage (granulocyte-inclusive cohorts for Neutrophil)
        ref_cpm = np.zeros((len(six_lins), len(self.genes)), dtype=np.float64)
        ref_R = np.zeros((len(six_lins), len(self.genes)), dtype=np.float64)
        for li, (lname, l_orig) in enumerate(zip(six_lins, lin_idx)):
            ci_sub = [i for i in use_ci if (lname != "Neutrophil" or self.cancers[i] in self.gran_cancers)]
            if not ci_sub:
                ci_sub = use_ci
            ref_cpm[li] = np.nanmedian(self.cancer_cpm[ci_sub, l_orig, :], axis=0)
            ref_R[li] = np.nanmedian(self.cancer_R[ci_sub, l_orig, :], axis=0)

        bulk_genes = pd.Index(expr_df.index.astype(str))
        common_genes = self.genes.intersection(bulk_genes)
        if len(common_genes) < 50:
            raise ValueError(f"Only {len(common_genes)} shared genes with reference atlas (need >= 50).")
        ref_ix = self.genes.get_indexer(common_genes)
        R_sub = np.nan_to_num(ref_cpm[:, ref_ix], nan=0.0)
        RR_sub = np.nan_to_num(ref_R[:, ref_ix], nan=0.0)

        # Select top fold-enriched lineage markers per compartment (R >= 5x, CPM >= 20; fallback if tiny gene subset)
        marker_ix: set[int] = set()
        for li in range(len(six_lins)):
            cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 20.0))[0]
            if len(cand) < 5:
                oth = np.delete(R_sub, li, axis=0).mean(axis=0) + 1.0
                fc = (R_sub[li] + 1.0) / oth
                top_i = np.argsort(fc)[::-1][:top_k_per_lineage]
            else:
                top_i = cand[np.argsort(-RR_sub[li, cand])[:top_k_per_lineage]]
            marker_ix.update(top_i.tolist())
        m_ix = np.array(sorted(marker_ix), dtype=int)

        # Normalize both reference and bulk profiles to identical 1e6 CPM over common_genes, then row-scale markers
        B_all = expr_df.loc[common_genes].to_numpy(dtype=np.float64)
        B_all = np.nan_to_num(B_all, nan=0.0)
        if log_input:
            B_all = np.maximum(np.power(2.0, B_all) - 1.0, 0.0)
        else:
            B_all = np.maximum(B_all, 0.0)

        tot_ref = np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)
        R_cpm = 1e6 * R_sub / tot_ref
        A = R_cpm[:, m_ix].T  # (n_markers, 6)
        row_scale = np.maximum(A.max(axis=1, keepdims=True), 1.0)
        A_norm = A / row_scale

        col_sums = np.maximum(B_all.sum(axis=0, keepdims=True), 1e-9)
        B_cpm = 1e6 * B_all[m_ix, :] / col_sums
        B_norm = B_cpm / row_scale

        fracs = np.zeros((B_norm.shape[1], len(six_lins)), dtype=np.float64)
        for j in range(B_norm.shape[1]):
            w, _ = nnls(A_norm, B_norm[:, j])
            ws = w.sum()
            if ws > 0:
                fracs[j] = w / ws

        med_f = {six_lins[i]: round(float(np.median(fracs[:, i])), 5) for i in range(len(six_lins))}
        iqr_f = {
            six_lins[i]: [round(float(np.quantile(fracs[:, i], 0.25)), 5), round(float(np.quantile(fracs[:, i], 0.75)), 5)]
            for i in range(len(six_lins))
        }
        return {
            "estimator": "nnls",
            "n_samples": int(B_norm.shape[1]),
            "n_markers_used": int(len(m_ix)),
            "median_f_hat": med_f,
            "iqr_f_hat": iqr_f,
        }

    def estimate_bulk_f(
        self,
        expr_df: pd.DataFrame,
        estimator: str = "median_ratio",
        log_input: bool = False,
        top_k_per_lineage: int = 25,
        exclude_cancers: list[str] | None = None,
    ) -> dict:
        """
        Estimate target-cohort 6-lineage mRNA-mass composition directly from bulk RNA-seq
        without target single-cell data.

        Parameters
        ----------
        estimator : {"median_ratio", "nnls"}
            "median_ratio" (default) computes the per-lineage median of B_cpm[g] / R_cpm[l, g]
            across the top expressed lineage-specific markers (R >= 5x, CPM >= 50) and normalizes
            across compartments. This avoids NNLS boundary zero-collapse on length-weighted bulk
            quantifications (e.g., TCGA RSEM) while remaining calibrated on linear counts/TPM.
            "nnls" delegates to row-scaled linear NNLS (`estimate_bulk_f_nnls`).
        """
        est = estimator.strip().lower()
        if est == "nnls":
            return self.estimate_bulk_f_nnls(
                expr_df,
                log_input=log_input,
                top_k_per_lineage=max(top_k_per_lineage, 40),
                exclude_cancers=exclude_cancers,
            )
        if est != "median_ratio":
            raise ValueError(f"Unknown estimator '{estimator}'. Choose 'median_ratio' or 'nnls'.")

        excl = {c.strip().lower() for c in (exclude_cancers or [])}
        use_ci = [i for i, c in enumerate(self.cancers) if c.lower() not in excl]
        if not use_ci:
            raise ValueError("exclude_cancers excluded all bundled reference cancers.")
        six_lins = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
        lin_idx = [self.lineages.index(l) for l in six_lins]

        ref_cpm = np.zeros((len(six_lins), len(self.genes)), dtype=np.float64)
        ref_R = np.zeros((len(six_lins), len(self.genes)), dtype=np.float64)
        for li, (lname, l_orig) in enumerate(zip(six_lins, lin_idx)):
            ci_sub = [i for i in use_ci if (lname != "Neutrophil" or self.cancers[i] in self.gran_cancers)]
            if not ci_sub:
                ci_sub = use_ci
            ref_cpm[li] = np.nanmedian(self.cancer_cpm[ci_sub, l_orig, :], axis=0)
            ref_R[li] = np.nanmedian(self.cancer_R[ci_sub, l_orig, :], axis=0)

        bulk_genes = pd.Index(expr_df.index.astype(str))
        common_genes = self.genes.intersection(bulk_genes)
        if len(common_genes) < 50:
            raise ValueError(f"Only {len(common_genes)} shared genes with reference atlas (need >= 50).")
        ref_ix = self.genes.get_indexer(common_genes)
        R_sub = np.nan_to_num(ref_cpm[:, ref_ix], nan=0.0)
        RR_sub = np.nan_to_num(ref_R[:, ref_ix], nan=0.0)

        tot_ref = np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)
        R_cpm = 1e6 * R_sub / tot_ref

        B_all = expr_df.loc[common_genes].to_numpy(dtype=np.float64)
        B_all = np.nan_to_num(B_all, nan=0.0)
        if log_input:
            B_all = np.maximum(np.power(2.0, B_all) - 1.0, 0.0)
        else:
            B_all = np.maximum(B_all, 0.0)
        col_sums = np.maximum(B_all.sum(axis=0, keepdims=True), 1e-9)
        B_cpm = 1e6 * B_all / col_sums

        n_samp = B_cpm.shape[1]
        raw_mass = np.zeros((n_samp, len(six_lins)), dtype=np.float64)
        n_markers_used = 0
        for li in range(len(six_lins)):
            cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
            if len(cand) < 5:
                cand = np.where((RR_sub[li] >= 3.0) & (R_sub[li] >= 10.0))[0]
            if len(cand) < 3:
                oth = np.delete(R_sub, li, axis=0).mean(axis=0) + 1.0
                fc = (R_sub[li] + 1.0) / oth
                top_i = np.argsort(fc)[::-1][:top_k_per_lineage]
            else:
                score = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
                top_i = cand[np.argsort(-score)[:top_k_per_lineage]]
            n_markers_used += len(top_i)
            ratios = B_cpm[top_i, :] / np.maximum(R_cpm[li, top_i][:, None], 1e-9)
            raw_mass[:, li] = np.median(ratios, axis=0)

        fracs = raw_mass / np.maximum(raw_mass.sum(axis=1, keepdims=True), 1e-9)
        med_f = {six_lins[i]: round(float(np.median(fracs[:, i])), 5) for i in range(len(six_lins))}
        iqr_f = {
            six_lins[i]: [round(float(np.quantile(fracs[:, i], 0.25)), 5), round(float(np.quantile(fracs[:, i], 0.75)), 5)]
            for i in range(len(six_lins))
        }
        return {
            "estimator": "median_ratio",
            "n_samples": int(n_samp),
            "n_markers_used": int(n_markers_used),
            "median_f_hat": med_f,
            "iqr_f_hat": iqr_f,
        }

    def _eval_tissue(
        self, cpm_7xg: np.ndarray, f_7: np.ndarray, gene_ix: np.ndarray, par_idx: int
    ) -> dict:
        """Evaluate exact Eq. (1) and 7-lineage Shapley on a strictly normalized 7-lineage tissue."""
        f_arr = np.maximum(np.asarray(f_7, dtype=np.float64), 0.0)
        f_sum = float(f_arr.sum())
        if f_sum <= 0.0:
            return {
                "f_parent": 0.0, "R_parent": float("nan"), "R50_required": float("inf"),
                "omega_ratio": 0.0, "mol_share_parent": 0.0,
                "shapley_parent": 0.0, "leading_lineage": "none",
                "leading_shapley": 0.0, "traffic_light": "RED",
                "shapley_by_lineage": {l: 0.0 for l in self.lineages},
            }
        # Normalize weights to sum strictly to 1.0 so oth_f = 1 - f_p matches sum_{k!=p} f_k exactly
        f_norm = f_arr / f_sum
        mat = f_norm[:, None] * cpm_7xg
        mol = mat[:, gene_ix].sum(axis=1)
        tot_mol = float(mol.sum())
        f_p = float(f_norm[par_idx])
        if tot_mol <= 0:
            return {
                "f_parent": f_p, "R_parent": float("nan"), "R50_required": float("nan"),
                "omega_ratio": float("nan"), "mol_share_parent": 0.0,
                "shapley_parent": 0.0, "leading_lineage": "none",
                "leading_shapley": 0.0, "traffic_light": "RED",
                "shapley_by_lineage": {l: 0.0 for l in self.lineages},
            }
        mol_share = float(mol[par_idx] / tot_mol)
        oth_f = 1.0 - f_p
        oth_mol = tot_mol - float(mol[par_idx])
        if f_p > 0 and oth_f > 0:
            par_dens = float(mol[par_idx] / f_p)
            oth_dens = float(oth_mol / oth_f)
            R_p = (par_dens / oth_dens) if oth_dens > 0 else float("inf")
            R50 = oth_f / f_p
            omega = (f_p * R_p) / oth_f if np.isfinite(R_p) else float("inf")
        else:
            R_p, R50, omega = 0.0, float("inf"), 0.0

        sh = _shapley_7(mat, gene_ix)
        lead_i = int(np.nanargmax(sh)) if np.any(np.isfinite(sh)) else 0
        return {
            "f_parent": round(f_p, 5),
            "R_parent": round(R_p, 6) if np.isfinite(R_p) else float("inf"),
            "R50_required": round(R50, 2) if np.isfinite(R50) else float("inf"),
            "omega_ratio": round(omega, 6) if np.isfinite(omega) else float("inf"),
            "mol_share_parent": round(mol_share, 6),
            "shapley_parent": round(float(sh[par_idx]), 4),
            "leading_lineage": self.lineages[lead_i],
            "leading_shapley": round(float(sh[lead_i]), 4),
            "traffic_light": traffic_light_from_share(mol_share),
            "shapley_by_lineage": {self.lineages[i]: round(float(sh[i]), 4) for i in range(N_LIN)},
        }

    def _eval_R_only(
        self, cpm_7xg: np.ndarray, f_7: np.ndarray, gene_ix: np.ndarray, par_idx: int
    ) -> float:
        """Exact normalized Eq. (1) relative expression density R_parent (matches _eval_tissue identically)."""
        f_arr = np.maximum(np.asarray(f_7, dtype=np.float64), 0.0)
        f_sum = float(f_arr.sum())
        if f_sum <= 0.0:
            return float("nan")
        f_norm = f_arr / f_sum
        mol = (f_norm[:, None] * cpm_7xg[:, gene_ix]).sum(axis=1)
        tot_mol = float(mol.sum())
        f_p = float(f_norm[par_idx])
        if tot_mol <= 0.0:
            return float("nan")
        oth_f = 1.0 - f_p
        oth_mol = tot_mol - float(mol[par_idx])
        if f_p > 0.0 and oth_f > 0.0:
            par_dens = float(mol[par_idx] / f_p)
            oth_dens = float(oth_mol / oth_f)
            return round(par_dens / oth_dens, 6) if oth_dens > 0.0 else float("inf")
        return 0.0

    def compute_reference_R(
        self,
        gene_ix: np.ndarray,
        par_idx: int,
        exclude_cancers: list[str] | None = None,
    ) -> float:
        """
        Canonical cancer-balanced relative expression density R_c across eligible reference cancers.
        Used identically by production `sigorigin audit` / `bulk-audit` and all LOCO / L2CO folds.
        """
        par = self.lineages[par_idx]
        excl = {c.strip().lower() for c in (exclude_cancers or [])}
        use_ci = [
            ci for ci, cname in enumerate(self.cancers)
            if cname.lower() not in excl and (par != "Neutrophil" or cname in self.gran_cancers)
        ]
        if not use_ci:
            use_ci = [ci for ci, cname in enumerate(self.cancers) if cname.lower() not in excl]
        r_vals = []
        for ci in use_ci:
            rv = self._eval_R_only(self.cancer_cpm[ci], self.cancer_med_f[ci], gene_ix, par_idx)
            if np.isfinite(rv):
                r_vals.append(float(rv))
        return float(np.median(r_vals)) if r_vals else 0.0

    def predict_eq1_share(
        self,
        genes: list[str],
        parent_lineage: str,
        target_f: float,
        exclude_cancers: list[str] | None = None,
    ) -> dict:
        """Fast canonical Eq. (1) prediction for LOCO / L2CO / bulk-audit parity."""
        par = normalize_lineage(parent_lineage)
        pi = self.lineages.index(par)
        _, gene_ix, _ = self.resolve_genes(genes)
        if len(gene_ix) < 2:
            return {"R_ref": 0.0, "omega_hat": 0.0, "mol_share_hat": 0.0, "traffic_light": "RED"}
        R_use = self.compute_reference_R(gene_ix, pi, exclude_cancers=exclude_cancers)
        if target_f <= 0.0 or R_use <= 0.0 or not np.isfinite(target_f):
            om, sh_hat = 0.0, 0.0
        elif target_f >= 1.0:
            om, sh_hat = float("inf"), 1.0
        else:
            om = (target_f * R_use) / (1.0 - target_f)
            sh_hat = om / (1.0 + om)
        return {
            "R_ref": float(R_use),
            "omega_hat": float(om),
            "mol_share_hat": float(sh_hat),
            "traffic_light": traffic_light_from_share(sh_hat),
        }

    def audit_signature(
        self,
        genes: list[str],
        parent_lineage: str,
        signature_name: str = "UserSignature",
        target_cancer: str | None = None,
        target_f: float | None = None,
        prune_R_min: float = 3.0,
        prune_k_min: int = 5,
        exclude_cancers: list[str] | None = None,
    ) -> dict:
        """
        Run complete Axis 1 Pre-Deployment Audit + Per-Gene Contaminant Table +
        Automatic Fidelity-Guided Pruning Check.
        """
        par = normalize_lineage(parent_lineage)
        pi = self.lineages.index(par)
        matched_names, gene_ix, missing = self.resolve_genes(genes)
        if len(gene_ix) < 2:
            raise ValueError(
                f"Only {len(gene_ix)} genes matched the 20,856-gene reference universe "
                f"(missing: {missing[:10]})."
            )

        excl = {c.strip().lower() for c in (exclude_cancers or [])}

        # 1. Per-cancer & paired blood provenance table
        cancer_rows = []
        for ci, cname in enumerate(self.cancers):
            ev = self._eval_tissue(self.cancer_cpm[ci], self.cancer_med_f[ci], gene_ix, pi)
            ev["tissue"] = cname
            ev["granulocyte_inclusive"] = cname in self.gran_cancers
            cancer_rows.append(ev)
        blood_ev = self._eval_tissue(self.blood_cpm, self.blood_med_f, gene_ix, pi)
        blood_ev["tissue"] = "Blood (paired)"
        blood_ev["granulocyte_inclusive"] = True

        # Summarize across relevant non-excluded solid cancers (granulocyte-inclusive for Neutrophil)
        rel_rows = [
            r for r in cancer_rows
            if r["tissue"].lower() not in excl and (par != "Neutrophil" or r["granulocyte_inclusive"])
        ]
        if not rel_rows:
            rel_rows = [r for r in cancer_rows if r["tissue"].lower() not in excl]
        med_mol = float(np.median([r["mol_share_parent"] for r in rel_rows]))
        med_shap = float(np.median([r["shapley_parent"] for r in rel_rows]))
        med_R = self.compute_reference_R(gene_ix, pi, exclude_cancers=exclude_cancers)
        n_parent_leads = sum(1 for r in rel_rows if r["leading_lineage"] == par)
        overall_tl = traffic_light_from_share(med_mol)

        # Optional target-cancer or custom target-f Eq. (1) verdict
        custom_verdict = None
        if target_cancer is not None:
            tc_match = [r for r in cancer_rows if r["tissue"].lower() == target_cancer.strip().lower()]
            if not tc_match:
                raise ValueError(f"Unknown target_cancer '{target_cancer}'. Options: {self.cancers}")
            custom_verdict = dict(tc_match[0])
        if target_f is not None:
            if not (0.0 < target_f < 1.0):
                raise ValueError("target_f must lie strictly in (0, 1).")
            R_use = med_R if np.isfinite(med_R) else 0.0
            om = (target_f * R_use) / (1.0 - target_f)
            sh_hat = om / (1.0 + om)
            custom_verdict = {
                "tissue": f"Custom (f={target_f:.4f})",
                "f_parent": round(target_f, 5),
                "R_parent": round(R_use, 6),
                "R50_required": round((1.0 - target_f) / target_f, 2),
                "omega_ratio": round(om, 6),
                "mol_share_parent": round(sh_hat, 6),
                "traffic_light": traffic_light_from_share(sh_hat),
            }

        # 2. DepMap 24Q4 Pure Epithelial Cancer Cell Line Check (889 lines)
        d_log = self.depmap_log2[gene_ix]
        d_f1 = self.depmap_f1[gene_ix]
        dep_mean_log2 = float(np.nanmean(d_log)) if np.any(np.isfinite(d_log)) else float("nan")
        dep_frac_ge1 = float(np.nanmean(d_log >= 1.0)) if np.any(np.isfinite(d_log)) else float("nan")
        dep_flag = (par != "epithelial") and np.isfinite(dep_mean_log2) and (dep_mean_log2 >= 2.0)

        # 3. Per-Gene Contaminant Diagnostics Table
        use_ci = [
            i for i, c in enumerate(self.cancers)
            if c.lower() not in excl and (par != "Neutrophil" or c in self.gran_cancers)
        ]
        if not use_ci:
            use_ci = [i for i, c in enumerate(self.cancers) if c.lower() not in excl]
        gene_rows = []
        for gname, gix in zip(matched_names, gene_ix):
            r_vals = self.cancer_R[use_ci, pi, gix]
            c_vals = self.cancer_cpm[use_ci, pi, gix]
            with np.errstate(all="ignore"):
                g_med_R = float(np.nanmedian(r_vals))
                g_frac_pos = float(np.nanmean(c_vals > 0.5))
            if not np.isfinite(g_med_R) or g_frac_pos < 0.5:
                g_med_R = 0.0
            # Dominant RNA-supplying lineage across relevant cancers
            lin_shares = []
            for ci in use_ci:
                v = self.cancer_med_f[ci] * self.cancer_cpm[ci, :, gix]
                s = v.sum()
                if s > 0:
                    lin_shares.append(v / s)
            if lin_shares:
                mean_ls = np.mean(np.vstack(lin_shares), axis=0)
                dom_lin = self.lineages[int(np.argmax(mean_ls))]
                par_g_share = float(mean_ls[pi])
            else:
                dom_lin, par_g_share = "none", 0.0

            dl = float(self.depmap_log2[gix])
            df1 = float(self.depmap_f1[gix])
            keep = g_med_R >= prune_R_min
            gene_rows.append({
                "gene": gname,
                "med_R_parent": round(g_med_R, 3),
                "mean_mol_share_parent": round(par_g_share, 4),
                "dominant_bulk_lineage": dom_lin,
                "depmap_epi_med_log2": round(dl, 3) if np.isfinite(dl) else float("nan"),
                "depmap_epi_frac_ge1": round(df1, 3) if np.isfinite(df1) else float("nan"),
                "pruning_action": "KEEP" if keep else "DROP_CONTAMINANT",
            })
        gene_rows.sort(key=lambda x: -x["med_R_parent"])

        # 4. Automatic Fidelity-Guided Pruning Proposal (Eq. 2 verified!)
        kept_genes = [r["gene"] for r in gene_rows if r["pruning_action"] == "KEEP"]
        dropped_genes = [r["gene"] for r in gene_rows if r["pruning_action"] != "KEEP"]
        if len(kept_genes) >= prune_k_min:
            _, kept_ix, _ = self.resolve_genes(kept_genes)
            pruned_cancers = []
            for ci, cname in enumerate(self.cancers):
                ev = self._eval_tissue(self.cancer_cpm[ci], self.cancer_med_f[ci], kept_ix, pi)
                ev["tissue"] = cname
                ev["granulocyte_inclusive"] = cname in self.gran_cancers
                pruned_cancers.append(ev)
            pr_rel = [
                r for r in pruned_cancers
                if r["tissue"].lower() not in excl and (par != "Neutrophil" or r["granulocyte_inclusive"])
            ]
            if not pr_rel:
                pr_rel = [r for r in pruned_cancers if r["tissue"].lower() not in excl]
            pr_med_mol = float(np.median([r["mol_share_parent"] for r in pr_rel]))
            pr_med_shap = float(np.median([r["shapley_parent"] for r in pr_rel]))
            pr_med_R = float(np.nanmedian([r["R_parent"] for r in pr_rel if np.isfinite(r["R_parent"])]))
            pr_dep_log2 = float(np.nanmean(self.depmap_log2[kept_ix]))
            pr_tl = traffic_light_from_share(pr_med_mol)
            if overall_tl == "GREEN":
                p_status = "ALREADY_FAITHFUL"
            elif pr_tl == "GREEN":
                p_status = "RESCUED_TO_GREEN"
            elif pr_tl == "AMBER" and overall_tl == "RED":
                p_status = "IMPROVED_TO_AMBER"
            elif pr_tl == "AMBER" and pr_med_mol > med_mol + 0.05:
                p_status = "IMPROVED_WITHIN_AMBER"
            else:
                p_status = "UNRESCUABLE_STILL_RED"
            # Within-parent patient-level midrank state-preservation correlation screen
            # (exact match to paper protocol: median across reference cancers of patient-level
            #  rho_drop = rho(kept, dropped) >= 0.30 and rho_part = rho(kept, orig | anchor) >= 0.50)
            rho_drop = float("nan")
            rho_part = float("nan")
            state_screen_method = "patient_within_cancer_midrank" if self.has_patient_ranks else "cross_cancer_cpm_fallback"
            state_screen_status = "NOT_EVALUABLE"
            state_collapse_warn = False
            if len(dropped_genes) >= 2:
                _, drop_ix, _ = self.resolve_genes(dropped_genes)
                if self.has_patient_ranks and pi < len(self.anchor_gene_indices):
                    anch_ix = self.anchor_gene_indices[pi]
                    r_pd_list, pr_a_list = [], []
                    for ci in use_ci:
                        rm = np.where((self.pat_cidx == ci) & (self.pat_lidx == pi))[0]
                        if len(rm) < 5:
                            continue
                        sub_u8 = self.pat_rank_u8[rm]

                        def _u8_mean(ix_arr: np.ndarray) -> np.ndarray:
                            if len(ix_arr) < 2:
                                return np.full(len(rm), np.nan, dtype=np.float64)
                            vals = sub_u8[:, ix_arr].astype(np.float64)
                            ok = vals < 255.0
                            cnt = ok.sum(axis=1)
                            tot = np.where(ok, vals / 254.0, 0.0).sum(axis=1)
                            return np.where(cnt >= 2, tot / np.maximum(cnt, 1), np.nan)

                        so = _u8_mean(gene_ix)
                        sk = _u8_mean(kept_ix)
                        sd = _u8_mean(drop_ix)
                        sa = _u8_mean(anch_ix)
                        m2 = np.isfinite(sk) & np.isfinite(sd)
                        if m2.sum() >= 5 and np.std(sk[m2]) > 1e-12 and np.std(sd[m2]) > 1e-12:
                            rv = float(spearmanr(sk[m2], sd[m2]).statistic)
                            if np.isfinite(rv):
                                r_pd_list.append(rv)
                        if len(anch_ix) >= 2:
                            prv = _partial_spearman(so, sk, sa)
                            if np.isfinite(prv):
                                pr_a_list.append(prv)
                    if r_pd_list:
                        rho_drop = round(float(np.nanmedian(r_pd_list)), 3)
                    if pr_a_list:
                        rho_part = round(float(np.nanmedian(pr_a_list)), 3)
                    if np.isfinite(rho_drop) and np.isfinite(rho_part):
                        state_collapse_warn = bool((rho_drop < 0.30) or (rho_part < 0.50))
                        state_screen_status = "WARN_COLLAPSE" if state_collapse_warn else "PASS"
                    elif np.isfinite(rho_drop):
                        state_collapse_warn = bool(rho_drop < 0.30)
                        state_screen_status = "WARN_COLLAPSE" if state_collapse_warn else "PASS_RHO_DROP_ONLY"
                else:
                    p_kept_vec = np.array([
                        float(np.nanmean(np.log2(1.0 + np.maximum(self.cancer_cpm[ci, pi, kept_ix], 0.0))))
                        for ci in use_ci
                    ])
                    p_drop_vec = np.array([
                        float(np.nanmean(np.log2(1.0 + np.maximum(self.cancer_cpm[ci, pi, drop_ix], 0.0))))
                        for ci in use_ci
                    ])
                    if len(use_ci) >= 4 and np.std(p_kept_vec) > 0 and np.std(p_drop_vec) > 0:
                        r_val = float(spearmanr(p_kept_vec, p_drop_vec).statistic)
                        if np.isfinite(r_val):
                            rho_drop = round(r_val, 3)
                            state_collapse_warn = bool(rho_drop < 0.30)
                            state_screen_status = "WARN_COLLAPSE" if state_collapse_warn else "PASS_HEURISTIC"

            pruning = {
                "status": p_status,
                "R_min_threshold": prune_R_min,
                "k_min_threshold": prune_k_min,
                "n_kept": len(kept_genes),
                "n_dropped": len(dropped_genes),
                "kept_genes": kept_genes,
                "dropped_genes": dropped_genes,
                "pruned_med_mol_share": round(pr_med_mol, 4),
                "pruned_med_shapley": round(pr_med_shap, 4),
                "pruned_med_R": round(pr_med_R, 3),
                "pruned_depmap_mean_log2": round(pr_dep_log2, 3) if np.isfinite(pr_dep_log2) else float("nan"),
                "pruned_traffic_light": pr_tl,
                "within_parent_rho_drop": rho_drop,
                "within_parent_rho_part": rho_part,
                "state_screen_method": state_screen_method,
                "state_screen_status": state_screen_status,
                "state_collapse_warning": state_collapse_warn,
                "per_cancer_pruned": pruned_cancers,
            }
            if p_status == "UNRESCUABLE_STILL_RED":
                pruning["recommendation"] = (
                    f"Although {len(kept_genes)}/{len(matched_names)} genes pass R >= {prune_R_min:.1f}x "
                    f"(raising R from {med_R:.1f}x to {pr_med_R:.1f}x), low {par} abundance in solid tumors keeps "
                    f"pruned molecular share at {100*pr_med_mol:.1f}% (<20%, STILL RED under Eq. 1). "
                    + (
                        "Consider whole-blood RNA profiling (blood RNA verdict: GREEN), lineage-gated flow cytometry, spatial profiling, or validated deconvolution."
                        if blood_ev["traffic_light"] == "GREEN"
                        else "Use lineage-resolved spatial/single-cell profiling, FACS, or validated multi-compartment deconvolution."
                    )
                )
        else:
            pruning = {
                "status": "UNRESCUABLE_NO_CORE",
                "R_min_threshold": prune_R_min,
                "k_min_threshold": prune_k_min,
                "n_kept": len(kept_genes),
                "n_dropped": len(dropped_genes),
                "kept_genes": kept_genes,
                "dropped_genes": dropped_genes,
                "within_parent_rho_drop": float("nan"),
                "within_parent_rho_part": float("nan"),
                "state_screen_status": "NOT_EVALUABLE",
                "state_collapse_warning": False,
                "recommendation": (
                    f"Only {len(kept_genes)}/{len(matched_names)} genes reach R >= {prune_R_min:.1f}x "
                    f"(minimum {prune_k_min} required). Direct bulk scoring cannot preserve {par} provenance; "
                    + (
                        "consider whole-blood RNA profiling (blood RNA verdict: GREEN), lineage-gated flow cytometry, spatial profiling, or validated deconvolution."
                        if blood_ev["traffic_light"] == "GREEN"
                        else "use lineage-resolved spatial/single-cell profiling, FACS, or validated multi-compartment deconvolution."
                    )
                ),
            }

        # 5. Human-readable Actionable Recommendation
        if overall_tl == "GREEN":
            rec_text = (
                f"GREEN (Provenance supported): {par} supplies a median {100*med_mol:.1f}% of bulk target transcripts "
                f"(R={med_R:.1f}x) across reference solid tumors. Check target-cancer context below for rare-lineage exceptions."
            )
        elif pruning["status"] in ("RESCUED_TO_GREEN", "IMPROVED_TO_AMBER", "IMPROVED_WITHIN_AMBER"):
            rec_text = (
                f"{overall_tl} -> {pruning['status']}: Unpruned {par} molecular share is {100*med_mol:.1f}% (R={med_R:.1f}x). "
                f"Pruning to the {pruning['n_kept']} lineage-enriched core genes (R >= {prune_R_min:.1f}x) raises median "
                f"molecular share to {100*pruning['pruned_med_mol_share']:.1f}% ({pruning['pruned_traffic_light']}, R={pruning['pruned_med_R']:.1f}x)."
            )
        else:
            rec_text = (
                f"{overall_tl} ({pruning['status']}): {par} supplies only {100*med_mol:.1f}% of target transcripts "
                f"(R={med_R:.1f}x). " + pruning["recommendation"]
            )

        return {
            "signature_name": signature_name,
            "named_parent": par,
            "n_genes_input": len(list(dict.fromkeys(genes))),
            "n_genes_matched": len(matched_names),
            "missing_genes": missing,
            "eval_scope": "4 granulocyte-inclusive cancers (CRC, NSCLC, PDAC, HNSCC)" if par == "Neutrophil" else "9 solid cancers",
            "overall_traffic_light": overall_tl,
            "med_mol_share_parent": round(med_mol, 4),
            "med_shapley_parent": round(med_shap, 4),
            "med_R_parent": round(med_R, 3),
            "n_cancers_parent_leads": f"{n_parent_leads}/{len(rel_rows)}",
            "depmap_epi_mean_log2": round(dep_mean_log2, 3) if np.isfinite(dep_mean_log2) else float("nan"),
            "depmap_epi_frac_ge1": round(dep_frac_ge1, 3) if np.isfinite(dep_frac_ge1) else float("nan"),
            "depmap_epithelial_leakage_flag": bool(dep_flag),
            "blood_paired": blood_ev,
            "target_override": custom_verdict,
            "per_cancer": cancer_rows,
            "per_gene": gene_rows,
            "pruning": pruning,
            "recommendation": rec_text,
        }
