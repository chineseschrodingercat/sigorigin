"""
sigorigin.stats_gate — Axis 2 Statistical Pre-Deployment Audit (Equation 2 & Gene Covariance).

Evaluates a candidate gene signature on an individual-patient bulk expression matrix with
binary clinical outcome labels, computing:
  1. Outcome-blind patient-level ROC AUC with stratified bootstrap 95% CI
  2. Welch t-statistic (z) between responder and nonresponder patient scores
  3. Equation (2) theoretical group-simulation ROC AUC ceiling: Phi(z)
  4. Mean pairwise target gene correlation (r_bar) and the covariance variance-shrinkage
     factor sqrt(1 + (m - 1) * r_bar) caused by independent gene sampling
  5. Clear LOW / MODERATE / HIGH statistical diagnostic flags against group-simulation bias.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def _exact_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney U exact ROC AUC with half weight for ties."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    u = np.sum(ranks[y == 1]) - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n0))


def _bootstrap_auc_ci(
    y_true: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float]:
    """Stratified percentile bootstrap 95% CI for patient-level AUC."""
    rng = np.random.default_rng(seed)
    idx1 = np.flatnonzero(y_true == 1)
    idx0 = np.flatnonzero(y_true == 0)
    if len(idx1) < 2 or len(idx0) < 2:
        return (float("nan"), float("nan"))
    aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s1 = rng.choice(idx1, size=len(idx1), replace=True)
        s0 = rng.choice(idx0, size=len(idx0), replace=True)
        sel = np.concatenate([s1, s0])
        aucs[b] = _exact_auc(y_true[sel], scores[sel])
    return (float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975)))


def audit_statistical_gate(
    expr_df: pd.DataFrame,
    y_binary: np.ndarray | pd.Series,
    genes: list[str],
    log_transform: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Run the Axis 2 Statistical Pre-Deployment Audit (Eq. 1 + Gene-Dependence Check).

    Parameters
    ----------
    expr_df : DataFrame (genes x patients)
        Bulk tumor expression matrix (log2(1+TPM) recommended, or linear TPM with log_transform=True).
    y_binary : array-like of {0, 1} (length = n_patients)
        Binary clinical outcome labels aligned with columns of expr_df (1 = responder, 0 = nonresponder).
    genes : list[str]
        Candidate signature gene symbols.
    log_transform : bool
        If True, apply log2(1 + max(x, 0)) before scoring.
    n_boot : int
        Bootstrap replicates for patient-level AUC 95% CI.
    seed : int
        Random seed for reproducibility.
    """
    y = np.asarray(y_binary, dtype=int).ravel()
    if len(y) != expr_df.shape[1]:
        raise ValueError(f"y_binary length ({len(y)}) != expr_df columns ({expr_df.shape[1]})")

    present = [g for g in dict.fromkeys(genes) if g in expr_df.index]
    if len(present) < 2:
        raise ValueError(f"Only {len(present)} signature genes found in expression matrix (need >= 2).")

    mat = expr_df.loc[present].to_numpy(dtype=float)
    if log_transform:
        mat = np.log2(1.0 + np.maximum(mat, 0.0))

    # Patient-level equal-weight mean z-score (blind to outcome)
    mu = mat.mean(axis=1, keepdims=True)
    sd = mat.std(axis=1, ddof=1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    z_mat = (mat - mu) / sd
    pat_scores = z_mat.mean(axis=0)

    # Also compute within-sample midrank percentile score (completely sample-independent)
    all_mat = expr_df.to_numpy(dtype=float)
    if log_transform:
        all_mat = np.log2(1.0 + np.maximum(all_mat, 0.0))
    gene_ix = expr_df.index.get_indexer(present)
    pct_scores = np.empty(expr_df.shape[1], dtype=float)
    n_all = all_mat.shape[0]
    for j in range(expr_df.shape[1]):
        r = rankdata(all_mat[:, j], method="average") / n_all
        pct_scores[j] = float(np.mean(r[gene_ix]))

    auc_z = _exact_auc(y, pat_scores)
    ci_lo, ci_hi = _bootstrap_auc_ci(y, pat_scores, n_boot=n_boot, seed=seed)
    auc_pct = _exact_auc(y, pct_scores)

    # Welch t-statistic (z) between responders and nonresponders
    s1 = pat_scores[y == 1]
    s0 = pat_scores[y == 0]
    n1, n0 = len(s1), len(s0)
    v1 = float(np.var(s1, ddof=1)) if n1 > 1 else 0.0
    v0 = float(np.var(s0, ddof=1)) if n0 > 1 else 0.0
    se_diff = np.sqrt(v1 / n1 + v0 / n0) if (n1 > 0 and n0 > 0) else float("nan")
    welch_z = float((np.mean(s1) - np.mean(s0)) / se_diff) if se_diff > 0 else 0.0
    phi_z = float(norm.cdf(welch_z))  # Equation (1): theoretical group-simulation AUC!

    # Inter-gene correlation & covariance shrinkage factor (exclude constant genes cleanly)
    m = len(present)
    var_ok = np.std(z_mat, axis=1) > 0
    if int(var_ok.sum()) >= 2:
        corr = np.corrcoef(z_mat[var_ok])
        tri_u = corr[np.triu_indices(corr.shape[0], k=1)]
        tri_u = tri_u[np.isfinite(tri_u)]
        mean_r = float(np.mean(tri_u)) if len(tri_u) > 0 else 0.0
    else:
        mean_r = 0.0
    cov_sd_factor = float(np.sqrt(max(1.0 + (m - 1) * mean_r, 1e-6)))
    # Variance inflation factor from substituting group-mean SE for patient SD:
    pat_sd_diff = np.sqrt(v1 + v0)
    disp_shrink_ratio = float(pat_sd_diff / se_diff) if se_diff > 0 else float("nan")

    # Risk flags for group-simulation inflation
    sim_inflation_gap = abs(phi_z - auc_z)
    if sim_inflation_gap >= 0.20 or abs(phi_z - 0.5) >= 0.35:
        sim_risk = "HIGH"
    elif sim_inflation_gap >= 0.10:
        sim_risk = "MODERATE"
    else:
        sim_risk = "LOW"

    flags = []
    if sim_risk in ("HIGH", "MODERATE"):
        flags.append(
            f"Group-summary simulation would distort AUC from {auc_z:.3f} to Eq.(2) Phi(z)={phi_z:.3f} "
            f"(Welch z={welch_z:+.2f}, dispersion shrinkage {disp_shrink_ratio:.1f}x)."
        )
    if mean_r >= 0.25:
        flags.append(
            f"Strong inter-gene co-regulation (mean r={mean_r:.3f}, m={m}): independent gene sampling "
            f"artificially shrinks composite SD by {cov_sd_factor:.2f}x."
        )
    if (ci_lo <= 0.5 <= ci_hi) and np.isfinite(ci_lo):
        flags.append(f"Patient-level 95% CI [{ci_lo:.3f}, {ci_hi:.3f}] spans 0.50 (no proven patient separation).")

    return {
        "n_patients": int(n1 + n0),
        "n_responders": int(n1),
        "n_nonresponders": int(n0),
        "n_genes_covered": int(m),
        "n_genes_input": int(len(dict.fromkeys(genes))),
        "patient_auc_zscore": round(auc_z, 4),
        "patient_auc_ci95_lo": round(ci_lo, 4),
        "patient_auc_ci95_hi": round(ci_hi, 4),
        "patient_auc_percentile": round(auc_pct, 4),
        "welch_z": round(welch_z, 4),
        "eq2_group_sim_phi_z": round(phi_z, 4),
        "eq1_group_sim_phi_z": round(phi_z, 4),  # backwards-compatible alias
        "sim_inflation_gap": round(sim_inflation_gap, 4),
        "dispersion_shrinkage_x": round(disp_shrink_ratio, 2),
        "mean_pairwise_gene_r": round(mean_r, 4),
        "indep_gene_sd_shrinkage_x": round(cov_sd_factor, 2),
        "group_sim_distortion_risk": sim_risk,
        "warnings": flags,
    }
