"""Module 4: Multi-signature generalization of Formula (1) and the open response-group
simulation across 8 representative clinical/TME signatures in IMvigor210 (n = 298:
68 responders vs 230 non-responders, 32 simulation seeds, fixed 2,048 background universe).

Signatures:
  Existing benchmarks: NeutIFN-15, IFN-gamma-6
  5 requested additions: IMmotion150 Teff, Ayers 18-gene GEP, Pan-F-TBRS (CAF),
                         ISG.RS, Fibroblast S05
  1 extra symmetric control: Fibroblast S03

Reuses exact group_estimates, simulate, discrete_kernel, rank_permutations,
rearrange_rank, and GSVA definitions from analysis_2_multicohort_multimethod_sim.py (read-only).
All outputs written exclusively to data/fibroblast_s05_validation/.
"""
from pathlib import Path
import importlib.util
import os
import sys
import numpy as np
import pandas as pd
import gseapy
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
CODE = (
    Path(__file__).resolve().parents[1]
    if (Path(__file__).resolve().parents[1] / "open_group_simulation").exists()
    else (ROOT / "source code" if (ROOT / "source code").exists() else ROOT / "analysis")
)
MEM_PATH = (
    DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
    if (DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv").exists()
    else CODE / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
)
OUT = DATA / "fibroblast_s05_validation"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)

sys.path.insert(0, str(CODE / "open_group_simulation"))
sys.path.insert(0, str(CODE / "clinical_and_mechanism_audit" / "mechanism"))
from open_group import simulate, group_estimates
from dependence import discrete_kernel, rank_permutations, rearrange_rank

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

TARGET_SIGNATURES = [
    "NeutIFN-15",
    "IFN-gamma-6",
    "IMmotion150 Teff",
    "Ayers 18-gene GEP",
    "ISG.RS",
    "Pan-F-TBRS (CAF)",
    "Fibroblast S05",
    "Fibroblast S03",
]


def score_gsva_from_density(density, genes, targets):
    """Exact GSVA enrichment score from Gaussian kernel CDF density (samples x genes)."""
    order = np.argsort(-density.T, axis=0, kind="stable")  # (g, n)
    n_genes = len(genes)
    gene_positions = np.abs(np.arange(n_genes, 0, -1) - n_genes / 2.0)
    hits = np.isin(genes, targets)[order]
    n_target = int(np.isin(genes, targets).sum())
    w = hits * gene_positions[:, None]
    w_sum = w.sum(axis=0)
    w_sum = np.where(w_sum == 0, 1.0, w_sum)
    walk = np.cumsum(w / w_sum - (~hits) / (n_genes - n_target), axis=0)
    return walk.max(axis=0) + walk.min(axis=0)


def main():
    mem = pd.read_table(MEM_PATH)
    sig_raw = {s: list(dict.fromkeys(mem.loc[mem.signature == s, "gene"].tolist())) for s in TARGET_SIGNATURES}

    print("Loading full IMvigor210 linear TPM (298 response-evaluable patients)...", flush=True)
    pheno, tpm, _ = crc9.full_imvigor()
    ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
    tpm_ev = tpm.loc[:, ev]
    y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()
    lin_df = tpm_ev.T  # (298, genes)
    r_idx = np.flatnonzero(y == 1)
    nr_idx = np.flatnonzero(y == 0)
    n1, n0 = len(r_idx), len(nr_idx)
    assert (n1, n0) == (68, 230), f"Expected (68, 230), got {(n1, n0)}"
    y_ord = np.r_[np.ones(n1), np.zeros(n0)]
    print(f"  IMvigor210 shape: {lin_df.shape} (R={n1}, NR={n0})", flush=True)

    # Map signatures to variable genes present in IMvigor210
    present_var = set(lin_df.columns[lin_df.max(axis=0) > lin_df.min(axis=0)])
    sig_genes = {}
    all_sig_genes = []
    for s in TARGET_SIGNATURES:
        hits = [g for g in sig_raw[s] if g in present_var]
        sig_genes[s] = hits
        all_sig_genes.extend(hits)
        print(f"  {s:20s}: {len(hits)}/{len(sig_raw[s])} variable genes present in IMvigor210")
    all_sig_genes = list(dict.fromkeys(all_sig_genes))
    all_sig_set = set(all_sig_genes)

    # Full-transcriptome GSVA (standard reference patient-level scores on log2(1+TPM))
    print("Computing full-transcriptome GSVA reference scores...", flush=True)
    log_full_df = np.log2(1.0 + tpm_ev)
    log_full_var = log_full_df.loc[log_full_df.max(axis=1) > log_full_df.min(axis=1)]
    gsva_full = gseapy.gsva(
        data=log_full_var, gene_sets=sig_genes, kcdf="Gaussian", weight=1,
        mx_diff=True, abs_rnk=False, min_size=1, max_size=500, threads=4, outdir=None, verbose=False
    ).res2d.pivot(index="Name", columns="Term", values="ES").astype(float).loc[tpm_ev.columns]

    # Select fixed 2,048 background genes expressed >= 1.0 TPM in >= 20% of patients (disjoint from all signatures)
    bg_cands = [
        g for g in lin_df.columns
        if g not in all_sig_set and (lin_df[g] >= 1.0).mean() >= 0.20 and lin_df[g].max() > lin_df[g].min()
    ]
    rng_bg = np.random.default_rng(20261205)
    bg_2048 = sorted(rng_bg.choice(bg_cands, size=2048, replace=False).tolist())
    u_genes = np.array(all_sig_genes + bg_2048)
    n_sig_union = len(all_sig_genes)
    bg_col_mask = np.zeros(len(u_genes), dtype=bool)
    bg_col_mask[n_sig_union:] = True

    mat = np.ascontiguousarray(lin_df[u_genes].to_numpy(dtype=float))
    real = [mat[r_idx], mat[nr_idx]]
    stacked = np.vstack(real)
    valid_m = stacked.max(axis=0) > stacked.min(axis=0)

    # Compute exact discrete_kernel densities on measured data
    print("Computing matched-universe (sig + 2,048 bg) measured AUCs and Welch z...", flush=True)
    dens_meas = discrete_kernel(stacked, np.argsort(stacked, axis=0, kind="stable"))

    sig_meta = {}
    for s in TARGET_SIGNATURES:
        hits = sig_genes[s]
        # Full-transcriptome stats
        sv_full = gsva_full[s].to_numpy(float)
        sr_f, snr_f = sv_full[y == 1], sv_full[y == 0]
        auc_full = float(roc_auc_score(y, sv_full))
        z_full = float((sr_f.mean() - snr_f.mean()) / np.sqrt(sr_f.var(ddof=1) / n1 + snr_f.var(ddof=1) / n0))
        phi_full = float(norm.cdf(z_full))

        # Matched (sig + 2,048 bg) universe stats
        s_mask = np.isin(u_genes, hits)
        sub_mask = (s_mask | bg_col_mask) & valid_m
        sv_m = score_gsva_from_density(dens_meas[:, sub_mask], u_genes[sub_mask], hits)
        sr_m, snr_m = sv_m[:n1], sv_m[n1:]
        auc_m = float(roc_auc_score(y_ord, sv_m))
        z_m = float((sr_m.mean() - snr_m.mean()) / np.sqrt(sr_m.var(ddof=1) / n1 + snr_m.var(ddof=1) / n0))
        phi_m = float(norm.cdf(z_m))

        # Mean pairwise gene correlation on log2(1+TPM) scale (overall, and mean within-group)
        gi = np.flatnonzero(s_mask)
        log_t = np.log2(1.0 + stacked[:, gi])
        iu = np.triu_indices(len(gi), 1)
        mean_r = float(np.nanmean(np.corrcoef(log_t, rowvar=False)[iu]))
        mean_rho = float(np.nanmean(np.corrcoef(rankdata(stacked[:, gi], axis=0), rowvar=False)[iu]))

        sig_meta[s] = dict(
            signature=s,
            n_genes_covered=len(hits),
            n_genes_total=len(sig_raw[s]),
            measured_auc_full=auc_full,
            welch_z_full=z_full,
            phi_z_full=phi_full,
            measured_auc_matched=auc_m,
            welch_z_matched=z_m,
            phi_z_matched=phi_m,
            mean_pairwise_r_log=mean_r,
            mean_pairwise_rho=mean_rho,
            s_mask=s_mask,
            hits=hits,
        )

    # Run 32 simulation seeds under Bulk Estimate CV and Bulk Patient CV,
    # both independent and rank-dependence-retained
    print("Running 32-seed group simulation (Estimate CV vs Patient CV; Independent vs Rank-Dependence)...", flush=True)
    boot = np.random.default_rng(20261205)
    estimates = [group_estimates(None, grp, boot, "bulk") for grp in real]

    seed_rows = []
    for rep in range(32):
        ranks = [rank_permutations(arr, np.random.SeedSequence([20261205, 502, rep, i])) for i, arr in enumerate(real)]
        for mode in ["estimate", "patient"]:
            rng = np.random.default_rng(np.random.SeedSequence([20261205, 7, rep, 0 if mode == "estimate" else 1]))
            sim = [simulate(est[0], est[1 if mode == "estimate" else 2], n, rng) for est, n in zip(estimates, [n1, n0])]
            cnt = np.vstack(sim)
            val = cnt.max(axis=0) > cnt.min(axis=0)
            dens_ind = discrete_kernel(cnt, np.argsort(cnt, axis=0, kind="stable"))
            dens_dep = np.vstack([rearrange_rank(d, r) for d, r in zip(np.split(dens_ind, [n1]), ranks)])

            for s in TARGET_SIGNATURES:
                sm = sig_meta[s]["s_mask"]
                hits = sig_meta[s]["hits"]
                sub_val = (sm | bg_col_mask) & val
                if not (sm & val).any():
                    continue
                g_sub = u_genes[sub_val]
                auc_ind = float(roc_auc_score(y_ord, score_gsva_from_density(dens_ind[:, sub_val], g_sub, hits)))
                auc_dep = float(roc_auc_score(y_ord, score_gsva_from_density(dens_dep[:, sub_val], g_sub, hits)))
                seed_rows.append(dict(
                    signature=s, replicate=rep, dispersion=mode,
                    n_target_var=int((sm & val).sum()),
                    auc_independent=auc_ind,
                    auc_dependence_retained=auc_dep,
                ))
        if (rep + 1) % 8 == 0:
            print(f"  Completed seed {rep + 1}/32", flush=True)

    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(OUT / "module4_multisig_group_sim_32seeds.tsv", sep="\t", index=False)

    # Aggregate summary table
    sum_rows = []
    for s in TARGET_SIGNATURES:
        meta = sig_meta[s]
        g_est = df_seeds[(df_seeds.signature == s) & (df_seeds.dispersion == "estimate")]
        g_pat = df_seeds[(df_seeds.signature == s) & (df_seeds.dispersion == "patient")]
        est_ind_med = float(g_est["auc_independent"].median())
        est_dep_med = float(g_est["auc_dependence_retained"].median())
        pat_ind_med = float(g_pat["auc_independent"].median())
        pat_dep_med = float(g_pat["auc_dependence_retained"].median())
        sum_rows.append(dict(
            signature=s,
            n_genes_covered=meta["n_genes_covered"],
            n_genes_total=meta["n_genes_total"],
            measured_auc_full=meta["measured_auc_full"],
            welch_z_full=meta["welch_z_full"],
            phi_z_full=meta["phi_z_full"],
            measured_auc_matched=meta["measured_auc_matched"],
            welch_z_matched=meta["welch_z_matched"],
            phi_z_matched=meta["phi_z_matched"],
            mean_pairwise_r_log=meta["mean_pairwise_r_log"],
            mean_pairwise_rho=meta["mean_pairwise_rho"],
            sim_est_ind_median=est_ind_med,
            sim_est_ind_q25=float(g_est["auc_independent"].quantile(0.25)),
            sim_est_ind_q75=float(g_est["auc_independent"].quantile(0.75)),
            sim_est_dep_median=est_dep_med,
            sim_pat_ind_median=pat_ind_med,
            sim_pat_ind_q25=float(g_pat["auc_independent"].quantile(0.25)),
            sim_pat_ind_q75=float(g_pat["auc_independent"].quantile(0.75)),
            sim_pat_dep_median=pat_dep_med,
            sim_pat_dep_q25=float(g_pat["auc_dependence_retained"].quantile(0.25)),
            sim_pat_dep_q75=float(g_pat["auc_dependence_retained"].quantile(0.75)),
            abs_err_est_ind_vs_phi_matched=abs(est_ind_med - meta["phi_z_matched"]),
            abs_err_pat_dep_vs_meas_matched=abs(pat_dep_med - meta["measured_auc_matched"]),
            abs_err_pat_dep_vs_meas_full=abs(pat_dep_med - meta["measured_auc_full"]),
            inflation_est_ind_minus_meas=est_ind_med - meta["measured_auc_matched"],
            residual_ind_inflation_pat_ind_minus_pat_dep=pat_ind_med - pat_dep_med,
        ))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "module4_multisig_group_sim.tsv", sep="\t", index=False)

    print("\n=== MODULE 4: MULTI-SIGNATURE FORMULA (1) & GROUP SIMULATION (IMvigor210, n=298, 32 seeds) ===")
    cols = [
        "signature", "n_genes_covered", "measured_auc_full", "measured_auc_matched",
        "welch_z_matched", "phi_z_matched", "mean_pairwise_r_log",
        "sim_est_ind_median", "sim_pat_ind_median", "sim_pat_dep_median",
        "abs_err_pat_dep_vs_meas_matched",
    ]
    print(df_sum[cols].round(3).to_string(index=False))

    # Plot Module 4 summary figure (2 panels: A = paired ladder by signature; B = Formula 1 theoretical curve Phi(z) vs simulated AUCs)
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=220)

    # Panel A: Horizontal dumbbell / dot plot for all 8 signatures
    ax = axes[0]
    df_plot = df_sum.sort_values("welch_z_matched", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    for i, r in df_plot.iterrows():
        ax.plot([r["measured_auc_matched"], r["sim_est_ind_median"]], [i, i], color="#CBD5E0", lw=2.2, zorder=1)
    ax.scatter(df_plot["measured_auc_matched"], y_pos, color="#1A202C", s=65, marker="o", zorder=5, label="Measured patient AUC")
    ax.scatter(df_plot["sim_pat_dep_median"], y_pos, color="#2B6CB0", s=55, marker="D", zorder=6, label="Patient CV + rank cov. (restored)")
    ax.scatter(df_plot["sim_pat_ind_median"], y_pos, color="#D69E2E", s=55, marker="^", zorder=4, label="Patient CV (independent)")
    ax.scatter(df_plot["sim_est_ind_median"], y_pos, color="#C83E37", s=70, marker="s", zorder=4, label="Estimate CV (independent)")
    ax.scatter(df_plot["phi_z_matched"], y_pos, facecolors="none", edgecolors="#742A2A", s=110, lw=1.6, marker="o", zorder=7, label="Formula (1) Φ(z)")
    ax.axvline(0.5, color="gray", ls="--", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['signature']} (z={r['welch_z_matched']:+.2f}, r={r['mean_pairwise_r_log']:.2f})" for _, r in df_plot.iterrows()], fontsize=8.5)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel("IMvigor210 Response ROC AUC (n = 298; 32 seeds)", fontsize=9.5)
    ax.set_title("A. Multi-Signature Inflation & Exact Restoration\n(Both Positive-z and Negative-z Signatures)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", ls="--", alpha=0.3)

    # Panel B: Welch z vs AUC with analytical Φ(z) curve
    ax = axes[1]
    zs = np.linspace(-4.2, 4.2, 300)
    ax.plot(zs, norm.cdf(zs), color="#742A2A", lw=2.0, ls="--", label="Analytical Φ(z) [Eq. 1]")
    ax.scatter(df_sum["welch_z_matched"], df_sum["sim_est_ind_median"], color="#C83E37", s=65, marker="s", zorder=5, label="Bulk Estimate CV (indep.)")
    ax.scatter(df_sum["welch_z_matched"], df_sum["sim_pat_dep_median"], color="#2B6CB0", s=55, marker="D", zorder=6, label="Bulk Patient CV + rank cov.")
    ax.scatter(df_sum["welch_z_matched"], df_sum["measured_auc_matched"], color="#1A202C", s=40, marker="o", zorder=7, label="Measured patient AUC")
    for _, r in df_sum.iterrows():
        ax.plot([r["welch_z_matched"], r["welch_z_matched"]], [r["measured_auc_matched"], r["sim_est_ind_median"]],
                color="#A0AEC0", lw=1.0, ls=":", zorder=2)
        dy = 0.04 if r["sim_est_ind_median"] < 0.88 else -0.06
        short = r["signature"].replace(" (CAF)", "").replace("IMmotion150 ", "IM150 ").replace("Ayers 18-gene ", "")
        ax.text(r["welch_z_matched"], r["sim_est_ind_median"] + dy, short, fontsize=7.5, ha="center", color="#2D3748")
    ax.axhline(0.5, color="gray", ls=":", lw=0.9)
    ax.axvline(0.0, color="gray", ls=":", lw=0.9)
    ax.set_xlabel("Observed Two-Sample Welch z (Responders vs Non-responders)", fontsize=9.5)
    ax.set_ylabel("ROC AUC", fontsize=9.5)
    ax.set_xlim(-4.0, 4.3)
    ax.set_ylim(-0.04, 1.06)
    ax.set_title("B. Universal Formula (1) Two-Sided Collapse\nAcross 8 Clinical & TME Gene Signatures", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(ls="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT / "module4_multisig_group_sim.png", dpi=220)
    plt.close(fig)
    print(f"\nSaved Module 4 outputs to {OUT}", flush=True)


if __name__ == "__main__":
    main()
