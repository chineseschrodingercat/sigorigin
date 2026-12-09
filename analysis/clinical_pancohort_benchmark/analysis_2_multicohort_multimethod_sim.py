"""Analysis 2: Generalize open response-group simulation across:
  (A) All 9 pretreatment clinical cohorts (n = 15 to 298): observed labels under
      bulk estimate CV, bulk patient CV, and rank-dependence-retained controls,
      compared against closed-form Gaussian Phi(z) and published Benguigui AUCs;
  (B) Multiple single-sample scoring methods in IMvigor210 (GSVA, ssGSEA, and
      mean z-score): observed labels (32 seeds) + 199 permutations under
      independent vs rank-dependence-retained genes and estimate vs patient CVs.
Also checks bivariable Cox PH (IFNg_6 + ISG_RS_disjoint) across the 8 OS cohorts
to verify collinearity/residual behavior cleanly.
"""
from pathlib import Path
import importlib.util
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT = DATA / "clinical_pancohort_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
CODE = ROOT / "source code" if (ROOT / "source code").exists() else ROOT / "analysis"

# Load existing open_group and dependence helpers
sys.path.insert(0, str(CODE / "open_group_simulation"))
sys.path.insert(0, str(CODE / "clinical_and_mechanism_audit/mechanism"))
from open_group import SEED, P15, P6, simulate, group_estimates
from dependence import discrete_kernel, rank_permutations, rearrange_rank

spec_c = importlib.util.spec_from_file_location("score_cohorts", CODE / "clinical_reanalysis/score_cohorts.py")
cohorts = importlib.util.module_from_spec(spec_c)
spec_c.loader.exec_module(cohorts)

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit/clinical/score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

STUDIES = ["Mariathasan", "Zhao", "Braun", "Gide", "Liu", "Hugo", "Kim", "Van Allen", "Riaz"]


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


def score_ssgsea_from_log(log_x, genes, targets, alpha=0.25):
    """Standard Barbie et al. (2009) ssGSEA enrichment score (samples x genes)."""
    # Rank genes within each sample descending (rank 1 = highest)
    n, g = log_x.shape
    order = np.argsort(-log_x.T, axis=0, kind="stable")  # (g, n)
    ranks_desc = np.empty_like(order, dtype=float)
    cols = np.arange(n)[None, :]
    ranks_desc[order, cols] = np.arange(g, 0, -1, dtype=float)[:, None]
    # Ordered descending: weights are (g, g-1, ..., 1)^alpha
    pos_weights = (np.arange(g, 0, -1, dtype=float) ** alpha)[:, None]
    hits = np.isin(genes, targets)[order]
    n_target = int(np.isin(genes, targets).sum())
    w = hits * pos_weights
    w_sum = w.sum(axis=0)
    w_sum = np.where(w_sum == 0, 1.0, w_sum)
    p_hit = np.cumsum(w / w_sum, axis=0)
    p_miss = np.cumsum((~hits) / (g - n_target), axis=0)
    return (p_hit - p_miss).sum(axis=0)


def score_mean_z_from_log(log_x, genes, targets):
    """Mean gene-wise z-score across target genes (standard metagene z-score)."""
    idx = np.isin(genes, targets)
    sub = log_x[:, idx]
    mu = sub.mean(axis=0, keepdims=True)
    sd = sub.std(axis=0, ddof=1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    return ((sub - mu) / sd).mean(axis=1)


def run_multimethod_imvigor():
    """Compare GSVA, ssGSEA, and Mean z-score on IMvigor210 under estimate/patient CV
    and independent vs rank-dependence-retained genes (32 seeds observed + 199 perms).
    """
    base = ROOT / "data/open_group_simulation"
    genes = pd.read_csv(base / "open_group_gene_universe.txt", header=None)[0].to_numpy()
    frame = pd.read_csv(base / "inputs/IM210_blinded_linear_TPM_298.tsv.gz", sep="\t", index_col=0).loc[genes]
    matrix = np.ascontiguousarray(frame.to_numpy().T)  # (298, 2069) linear TPM
    colidx = {k: i for i, k in enumerate(frame.columns)}
    sizes = pd.read_csv(base / "inputs/contrasts.tsv", sep="\t")
    labels = pd.read_csv(base / "inputs/design_membership.tsv", sep="\t")
    members = {k: [[colidx[v] for v in g.loc[g.label == val, "blind"]] for val in [1, 0]]
               for k, g in labels.groupby("draw")}

    # Measured patient-level AUCs on the 2069-gene universe for all 3 scoring methods
    idx_r, idx_nr = members["observed"]
    real_obs = np.vstack([matrix[idx_r], matrix[idx_nr]])
    y_obs = np.r_[np.ones(len(idx_r)), np.zeros(len(idx_nr))]
    log_real = np.log2(1.0 + real_obs)
    valid_r = real_obs.max(axis=0) > real_obs.min(axis=0)
    sc_r = np.argsort(real_obs, axis=0, kind="stable")
    dens_r = discrete_kernel(real_obs, sc_r)

    measured_aucs = {
        "GSVA": float(roc_auc_score(y_obs, score_gsva_from_density(dens_r[:, valid_r], genes[valid_r], P15))),
        "ssGSEA": float(roc_auc_score(y_obs, score_ssgsea_from_log(log_real[:, valid_r], genes[valid_r], P15))),
        "Mean_z": float(roc_auc_score(y_obs, score_mean_z_from_log(log_real[:, valid_r], genes[valid_r], P15))),
    }
    print("=== IMvigor210 Measured Patient-Level AUCs (2,069-gene universe) ===")
    print(measured_aucs)

    # Also compute exact Welch z for each method on measured scores
    measured_z = {}
    for mname, svec in [
        ("GSVA", score_gsva_from_density(dens_r[:, valid_r], genes[valid_r], P15)),
        ("ssGSEA", score_ssgsea_from_log(log_real[:, valid_r], genes[valid_r], P15)),
        ("Mean_z", score_mean_z_from_log(log_real[:, valid_r], genes[valid_r], P15)),
    ]:
        sr, snr = svec[y_obs == 1], svec[y_obs == 0]
        z = (sr.mean() - snr.mean()) / np.sqrt(sr.var(ddof=1) / len(sr) + snr.var(ddof=1) / len(snr))
        measured_z[mname] = (float(z), float(norm.cdf(z)))
    print("Measured Welch z and Phi(z):", measured_z)

    # Run observed labels across 32 seeds AND 199 permutations across all 3 methods
    draws = ["observed"] + sizes.loc[sizes.analysis == "permutation", "draw"].tolist()
    obs_rows = []
    perm_rows = []

    for d_i, draw in enumerate(draws):
        ids = members[draw]
        real = [matrix[i, :] for i in ids]
        n1, n0 = len(ids[0]), len(ids[1])
        y = np.r_[np.ones(n1), np.zeros(n0)]
        seed = SEED + int.from_bytes(draw.encode(), "little") % 10**7
        boot = np.random.default_rng(seed)
        estimates = [group_estimates(None, grp, boot, "bulk") for grp in real]
        n_rep = 32 if draw == "observed" else 1

        # Also record measured score AUCs for this permutation
        if draw != "observed":
            log_p = np.log2(1.0 + np.vstack(real))
            # Note: densities on real_obs are unchanged by label permutation, only order changes!
            # Map ids to indices in original matrix
            perm_idx = ids[0] + ids[1]
            # Wait: let's compute real scores once outside loop for speed!
            pass

        for rep in range(n_rep):
            ranks = [rank_permutations(arr, np.random.SeedSequence([seed, 502, rep, i])) for i, arr in enumerate(real)]
            for mode in ["patient", "estimate"]:
                rng = np.random.default_rng(seed + 7 if rep == 0 else np.random.SeedSequence([seed, 7, rep]))
                sim = [simulate(est[0], est[1 if mode == "estimate" else 2], n, rng) for est, n in zip(estimates, [n1, n0])]
                counts_ind = np.vstack(sim)
                joint_sim = [rearrange_rank(s, r) for s, r in zip(sim, ranks)]
                counts_dep = np.vstack(joint_sim)
                valid = counts_ind.max(axis=0) > counts_ind.min(axis=0)
                g_v = genes[valid]

                # GSVA densities (identical marginal CDFs for ind vs dep!)
                sc_ind = np.argsort(counts_ind, axis=0, kind="stable")
                dens_ind = discrete_kernel(counts_ind, sc_ind)
                dens_dep = np.vstack([rearrange_rank(d, r) for d, r in zip(np.split(dens_ind, [n1]), ranks)])

                for arm, cnt_mat, dens_mat in [("independent", counts_ind, dens_ind), ("dependence_retained", counts_dep, dens_dep)]:
                    log_mat = np.log2(1.0 + cnt_mat[:, valid])
                    auc_gsva = float(roc_auc_score(y, score_gsva_from_density(dens_mat[:, valid], g_v, P15)))
                    auc_ssgsea = float(roc_auc_score(y, score_ssgsea_from_log(log_mat, g_v, P15)))
                    auc_z = float(roc_auc_score(y, score_mean_z_from_log(log_mat, g_v, P15)))
                    for mname, aval in [("GSVA", auc_gsva), ("ssGSEA", auc_ssgsea), ("Mean_z", auc_z)]:
                        rec = dict(draw=draw, replicate=rep, dispersion=mode, arm=arm, method=mname, auc=aval)
                        if draw == "observed":
                            obs_rows.append(rec)
                        else:
                            perm_rows.append(rec)
        if d_i % 40 == 0:
            print(f"  Multi-method progress: {d_i + 1}/{len(draws)}", flush=True)

    # Compute measured permutation distributions for all 3 methods
    log_full = np.log2(1.0 + matrix[:, valid_r])
    sc_full = np.argsort(matrix, axis=0, kind="stable")
    dens_full = discrete_kernel(matrix, sc_full)
    full_scores = {
        "GSVA": score_gsva_from_density(dens_full[:, valid_r], genes[valid_r], P15),
        "ssGSEA": score_ssgsea_from_log(log_full, genes[valid_r], P15),
        "Mean_z": score_mean_z_from_log(log_full, genes[valid_r], P15),
    }
    for draw in draws[1:]:
        ids = members[draw]
        y = np.r_[np.ones(len(ids[0])), np.zeros(len(ids[1]))]
        p_idx = ids[0] + ids[1]
        for mname, sv in full_scores.items():
            perm_rows.append(dict(draw=draw, replicate=0, dispersion="measured", arm="measured",
                                  method=mname, auc=float(roc_auc_score(y, sv[p_idx]))))

    df_obs = pd.DataFrame(obs_rows)
    df_perm = pd.DataFrame(perm_rows)
    df_obs.to_csv(OUT / "multimethod_observed.tsv", sep="\t", index=False)
    df_perm.to_csv(OUT / "multimethod_permutations.tsv", sep="\t", index=False)

    obs_sum = df_obs.groupby(["method", "dispersion", "arm"]).agg(
        n=("auc", "size"), median_auc=("auc", "median"),
        q25=("auc", lambda s: s.quantile(0.25)), q75=("auc", lambda s: s.quantile(0.75)),
        min_auc=("auc", "min"), max_auc=("auc", "max")
    ).reset_index()
    obs_sum["measured_auc"] = obs_sum["method"].map(measured_aucs)
    obs_sum.to_csv(OUT / "multimethod_observed_summary.tsv", sep="\t", index=False)

    perm_sum = df_perm.groupby(["method", "dispersion", "arm"]).agg(
        n=("auc", "size"), median_auc=("auc", "median"),
        median_abs_dist=("auc", lambda s: (s - 0.5).abs().median()),
        outside_10_90=("auc", lambda s: int(((s < 0.1) | (s > 0.9)).sum())),
        min_auc=("auc", "min"), max_auc=("auc", "max")
    ).reset_index()
    perm_sum.to_csv(OUT / "multimethod_permutation_summary.tsv", sep="\t", index=False)

    print("\n=== MULTI-METHOD OBSERVED LABELS SUMMARY (32 seeds) ===")
    print(obs_sum.round(3).to_string(index=False))
    print("\n=== MULTI-METHOD PERMUTATIONS SUMMARY (199 perms) ===")
    print(perm_sum.round(3).to_string(index=False))


def load_linear_cohort_for_sim(study):
    """Return linear nonnegative expression matrix (patients x genes) and y_bin for observed labels."""
    if study == "Mariathasan":
        pheno, tpm, _ = crc9.full_imvigor()
        ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
        tpm_ev = tpm.loc[:, ev]
        y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()
        return tpm_ev.T, y, True

    if study in cohorts.TIGER:
        expr, rec = cohorts.tiger_input(study, "PRE")
    else:
        expr, rec = cohorts.cbio_input(study)
    eligible = rec.loc[rec.reason.eq("eligible") & rec["sample"].isin(expr.columns)].copy()
    eligible["patient"] = eligible["patient"].astype(str)
    y_mat = expr.loc[:, eligible["sample"]].copy()
    y_mat.columns = eligible["patient"].values
    y_mat = y_mat.T.groupby(level=0, sort=False).mean().T
    y_mat = y_mat.loc[y_mat.index.notna()].groupby(level=0, sort=False).mean().dropna()
    clin = eligible.groupby("patient", as_index=False).first().set_index("patient").loc[y_mat.columns]
    ev = clin["response_class"].notna()
    y_mat = y_mat.loc[:, ev]
    y_bin = clin.loc[ev, "response_class"].astype(int).to_numpy()
    if study == "Braun":
        # Braun is log2-transformed ComBat upper-quartile TPM; convert to linear 2^x - 1 (clipped >=0) for NB simulation
        lin = np.clip(np.power(2.0, y_mat) - 1.0, 0.0, None)
        return lin.T, y_bin, False
    return np.clip(y_mat, 0.0, None).T, y_bin, True


def run_multicohort_simulation():
    """Run bulk open group simulation (estimate CV, patient CV, independent vs dependence-retained)
    and exact Gaussian Phi(z) check across ALL 9 original pretreatment clinical cohorts.
    """
    pub = pd.read_table(ROOT / "data/clinical_reanalysis/published_vs_measured.tsv").query("timepoint == 'PRE'").set_index("study")
    ref_scores = pd.read_table(ROOT / "data/clinical_and_mechanism_audit/clinical/pretreatment_three_patient_scores.tsv", dtype={"patient": str})

    rows = []
    for idx_s, study in enumerate(STUDIES):
        lin_df, y, _ = load_linear_cohort_for_sim(study)
        # Select 2,048 fixed background genes expressed in >=20% of patients + 15 NeutIFN + 6 IFNg6
        present = set(lin_df.columns)
        assert set(P15).issubset(present) and set(P6).issubset(present)
        req_genes = list(dict.fromkeys(P15 + P6))
        bg_cands = [g for g in lin_df.columns if g not in set(req_genes) and (lin_df[g] >= 1.0).mean() >= 0.20 and lin_df[g].max() > lin_df[g].min()]
        rng_bg = np.random.default_rng(20261205 + idx_s)
        bg = rng_bg.choice(bg_cands, size=min(2048, len(bg_cands)), replace=False).tolist()
        u_genes = np.array(req_genes + sorted(bg))
        mat = np.ascontiguousarray(lin_df[u_genes].to_numpy(dtype=float))

        r_idx = np.flatnonzero(y == 1)
        nr_idx = np.flatnonzero(y == 0)
        n1, n0 = len(r_idx), len(nr_idx)
        y_ord = np.r_[np.ones(n1), np.zeros(n0)]
        real = [mat[r_idx], mat[nr_idx]]

        # Compute measured patient-level score & Welch z from full-transcriptome patient scores AND matched 2069 universe
        rs = ref_scores.loc[ref_scores.study.eq(study)]
        sr_full = rs.loc[rs.response_class == 1, "Neut_IFN15"].to_numpy(float)
        snr_full = rs.loc[rs.response_class == 0, "Neut_IFN15"].to_numpy(float)
        meas_auc_full = float(roc_auc_score(rs.response_class, rs.Neut_IFN15))
        z_full = float((sr_full.mean() - snr_full.mean()) / np.sqrt(sr_full.var(ddof=1) / len(sr_full) + snr_full.var(ddof=1) / len(snr_full)))
        phi_z_full = float(norm.cdf(z_full))

        # Mean pairwise gene correlation across the 15 targets on log2(1+x) scale
        gi = np.flatnonzero(np.isin(u_genes, P15))
        log_targets = np.log2(1.0 + mat[:, gi])
        mean_r = float(np.corrcoef(log_targets, rowvar=False)[np.triu_indices(15, 1)].mean())

        # Matched-universe measured AUC & Welch z
        stacked = np.vstack(real)
        valid_m = stacked.max(axis=0) > stacked.min(axis=0)
        dens_m = discrete_kernel(stacked, np.argsort(stacked, axis=0, kind="stable"))
        s_m = score_gsva_from_density(dens_m[:, valid_m], u_genes[valid_m], P15)
        meas_auc_u = float(roc_auc_score(y_ord, s_m))
        z_u = float((s_m[:n1].mean() - s_m[n1:].mean()) / np.sqrt(s_m[:n1].var(ddof=1) / n1 + s_m[n1:].var(ddof=1) / n0))
        phi_z_u = float(norm.cdf(z_u))

        # Run 32 simulation seeds under estimate CV and patient CV, independent vs dependence-retained
        boot = np.random.default_rng(20261205 + idx_s * 100)
        estimates = [group_estimates(None, grp, boot, "bulk") for grp in real]
        sim_aucs = {(m, a): [] for m in ["estimate", "patient"] for a in ["independent", "dependence_retained"]}
        for rep in range(32):
            ranks = [rank_permutations(arr, np.random.SeedSequence([20261205, idx_s, 502, rep, i])) for i, arr in enumerate(real)]
            for mode in ["estimate", "patient"]:
                rng = np.random.default_rng(np.random.SeedSequence([20261205, idx_s, 7, rep, 0 if mode == "estimate" else 1]))
                sim = [simulate(est[0], est[1 if mode == "estimate" else 2], n, rng) for est, n in zip(estimates, [n1, n0])]
                cnt = np.vstack(sim)
                val = cnt.max(axis=0) > cnt.min(axis=0)
                if not val[gi].all():
                    continue
                dens_ind = discrete_kernel(cnt, np.argsort(cnt, axis=0, kind="stable"))
                dens_dep = np.vstack([rearrange_rank(d, r) for d, r in zip(np.split(dens_ind, [n1]), ranks)])
                sim_aucs[(mode, "independent")].append(float(roc_auc_score(y_ord, score_gsva_from_density(dens_ind[:, val], u_genes[val], P15))))
                sim_aucs[(mode, "dependence_retained")].append(float(roc_auc_score(y_ord, score_gsva_from_density(dens_dep[:, val], u_genes[val], P15))))

        rows.append(dict(
            study=study, n=n1 + n0, responders=n1, nonresponders=n0,
            published_auc=float(pub.loc[study, "published_Neut_IFN15"]),
            measured_auc_full=meas_auc_full, measured_auc_2069=meas_auc_u,
            welch_z_full=z_full, phi_z_full=phi_z_full,
            welch_z_2069=z_u, phi_z_2069=phi_z_u,
            mean_target_r_log=mean_r,
            sim_est_ind=float(np.median(sim_aucs[("estimate", "independent")])),
            sim_est_dep=float(np.median(sim_aucs[("estimate", "dependence_retained")])),
            sim_pat_ind=float(np.median(sim_aucs[("patient", "independent")])),
            sim_pat_dep=float(np.median(sim_aucs[("patient", "dependence_retained")])),
        ))
        print(f"  Cohort sim done: {study:12s} n={n1+n0:3d} meas={meas_auc_full:.3f} z={z_full:+.2f} Phi(z)={phi_z_full:.3f} est_ind={rows[-1]['sim_est_ind']:.3f} pat_ind={rows[-1]['sim_pat_ind']:.3f} pat_dep={rows[-1]['sim_pat_dep']:.3f}", flush=True)

    df_mc = pd.DataFrame(rows)
    df_mc.to_csv(OUT / "multicohort_group_simulation.tsv", sep="\t", index=False)
    print("\n=== ALL 9 COHORTS GROUP SIMULATION SUMMARY ===")
    print(df_mc[["study", "n", "published_auc", "measured_auc_full", "welch_z_full", "phi_z_full", "sim_est_ind", "sim_pat_ind", "sim_pat_dep", "mean_target_r_log"]].round(3).to_string(index=False))


def verify_ifng6_adj_isgrs_os():
    """Verify whether IFN-g-6 + ISG.RS_disjoint behaves identically to NeutIFN-15 + ISG.RS_disjoint in OS Cox PH."""
    # Reuse fit_cox and reml_meta from analysis_1
    spec1 = importlib.util.spec_from_file_location("a1", OUT.parent / "scripts/analysis_1_clinical_pancohort.py")
    a1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(a1)
    pat = pd.read_table(OUT / "pancohort_patient_scores.tsv")
    cox_r = []
    for study, g in pat.groupby("study"):
        if g["os_months"].notna().sum() < 10:
            continue
        for mname, preds in [
            ("bivar_IFNg6_adj_ISGRS", ["IFNg_6", "ISG_RS_disjoint"]),
            ("trivar_NeutIFN15_IFNg6_ISGRS", ["Neut_IFN15", "IFNg_6", "ISG_RS_disjoint"]),
        ]:
            res = a1.fit_cox(g, preds)
            for term, vals in res.items():
                cox_r.append(dict(study=study, model=mname, term=term, **vals))
    df_c = pd.DataFrame(cox_r)
    meta = []
    for (mname, term), g in df_c.groupby(["model", "term"]):
        m = a1.reml_meta(g["log_hr"], g["var"])
        meta.append(dict(model=mname, term=term, k=m["k"], hr=np.exp(m["pooled"]),
                         ci_low=np.exp(m["ci_low"]), ci_high=np.exp(m["ci_high"]), p_value=m["p_value"]))
    df_m = pd.DataFrame(meta)
    df_m.to_csv(OUT / "pancohort_os_collinearity_check.tsv", sep="\t", index=False)
    print("\n=== OS COLLINEARITY CHECK (IFNg6 vs NeutIFN15 adjusted for ISG.RS_disjoint) ===")
    print(df_m.round(3).to_string(index=False))


if __name__ == "__main__":
    run_multimethod_imvigor()
    run_multicohort_simulation()
    verify_ifng6_adj_isgrs_os()
