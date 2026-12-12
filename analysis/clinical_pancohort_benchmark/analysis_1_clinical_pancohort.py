"""Analysis 1: Pan-cohort clinical correlations, OS Cox meta-analysis, incremental
discrimination over IFN-g-6, and immune-phenotype/purity stratification across
all 9 evaluable pretreatment cohorts (zero new data downloads).
"""
from pathlib import Path
import importlib.util
import json
import os
import numpy as np
import pandas as pd
import gseapy
import subprocess
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit as sigmoid
from scipy.stats import rankdata, spearmanr, t as t_dist, chi2
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT = DATA / "clinical_pancohort_benchmark"
OUT.mkdir(parents=True, exist_ok=True)
RAW = DATA / "clinical_reanalysis/raw"
CODE = (
    Path(__file__).resolve().parents[1]
    if (Path(__file__).resolve().parents[1] / "clinical_reanalysis").exists()
    else (ROOT / "source code" if (ROOT / "source code").exists() else ROOT / "analysis")
)

# Reuse exact cohort loader from score_cohorts.py and score_crc9.py
spec_c = importlib.util.spec_from_file_location("score_cohorts", CODE / "clinical_reanalysis/score_cohorts.py")
cohorts = importlib.util.module_from_spec(spec_c)
spec_c.loader.exec_module(cohorts)

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit/clinical/score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

# Load exact frozen gene panels from IMvigor210_coverage.tsv + memberships.json
_cov_path = (
    DATA / "figure_source/IMvigor210_coverage.tsv"
    if (DATA / "figure_source/IMvigor210_coverage.tsv").exists()
    else DATA / "IMvigor210_coverage.tsv"
)
cov = pd.read_table(_cov_path)
memberships = json.loads((CODE / "clinical_and_mechanism_audit/resource/memberships.json").read_text())

NEUT15 = list(cohorts.SETS["Neut_IFN15"])
IFNG6 = list(cohorts.SETS["IFNg_6"])
ISGRS = list(memberships["ISG.RS"]["genes"])
ISGRS_DISJOINT = [g for g in ISGRS if g not in set(NEUT15)]
IFNG_GS = cov.loc[cov["set"] == "IFNG_GS", "source_symbol"].dropna().unique().tolist()
IFNG_GS_DISJOINT = [g for g in IFNG_GS if g not in set(NEUT15)]
NEU_ABUND = list(memberships["Neutrophil abundance"]["genes"])
TEFF = list(memberships["IMmotion150 Teff"]["genes"])

ALL_SETS = {
    "Neut_IFN15": NEUT15,
    "IFNg_6": IFNG6,
    "ISG_RS": ISGRS,
    "ISG_RS_disjoint": ISGRS_DISJOINT,
    "IFNG_GS_disjoint": IFNG_GS_DISJOINT,
    "NeuAbundance": NEU_ABUND,
    "IMmotion150_Teff": TEFF,
}

STUDIES = ["Mariathasan", "Zhao", "Braun", "Gide", "Liu", "Hugo", "Kim", "Van Allen", "Riaz"]


def run_gsva(matrix, sets):
    m = matrix.loc[matrix.max(axis=1) > matrix.min(axis=1)]
    filt_sets = {}
    coverage = {}
    idx = set(m.index)
    for k, genes in sets.items():
        present = [g for g in genes if g in idx]
        filt_sets[k] = present
        coverage[k] = (len(present), len(genes))
    res = gseapy.gsva(
        data=m, gene_sets=filt_sets, kcdf="Gaussian", weight=1,
        mx_diff=True, abs_rnk=False, min_size=1, max_size=500, threads=4, outdir=None, verbose=False
    )
    es = res.res2d.pivot(index="Name", columns="Term", values="ES").astype(float)
    return es, coverage


def load_study_matrix_and_clinical(study):
    """Return log-scale expression matrix (genes x patients) and clinical df indexed by patient."""
    if study == "Mariathasan":
        pheno, tpm, _ = crc9.full_imvigor()
        mat = np.log2(1 + tpm)  # indexed by sample (348), later mapped to patient
        cds = pd.read_table(OUT / "imvigor_cds_clinical.tsv")
        cds["sample"] = cds["sample"].astype(str)
        pheno2 = pheno.reset_index().merge(
            cds[["sample", "os", "censOS", "Immune phenotype", "IC Level", "TC Level", "FMOne mutation burden per MB", "Lund2"]],
            on="sample", how="left", validate="one_to_one"
        )
        pheno2["patient"] = pheno2["patient"].astype(str)
        pheno2["response_class"] = pheno2["source_response"].map({"CR": 1, "PR": 1, "SD": 0, "PD": 0})
        # Deduplicate the single duplicate patient (both NE) after GSVA; return sample-indexed mat
        return mat, pheno2, True

    if study in cohorts.TIGER:
        expr, rec = cohorts.tiger_input(study, "PRE")
    else:
        expr, rec = cohorts.cbio_input(study)

    if study == "Van Allen":
        # Use verified Van_TPM.csv (all 39 evaluable patients, full HGNC gene symbols)
        # First verify exact alignment with primary matrix
        secondary = pd.read_csv(RAW / "Van_TPM.csv", index_col=0)
        eligible = rec.loc[rec.reason.eq("eligible") & rec["sample"].isin(expr.columns)].copy()
        eligible["patient"] = eligible["patient"].astype(str)
        shared = [p for p in secondary.index if p in set(eligible["patient"])]
        assert len(shared) == 39
        mat = np.log2(1 + secondary.loc[shared].T)
        clin = eligible.groupby("patient", as_index=False).first().set_index("patient").loc[shared]
        clin["os_months"] = pd.to_numeric(clin["OS_MONTHS"], errors="coerce")
        clin["os_event"] = clin["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
        return mat, clin, False

    eligible = rec.loc[rec.reason.eq("eligible") & rec["sample"].isin(expr.columns)].copy()
    eligible["patient"] = eligible["patient"].astype(str)
    y = expr.loc[:, eligible["sample"]].copy()
    y.columns = eligible["patient"].values
    y = y.T.groupby(level=0, sort=False).mean().T
    y = y.loc[y.index.notna()].groupby(level=0, sort=False).mean().dropna()
    mat = y if study == "Braun" else np.log2(1 + y)

    clin = eligible.groupby("patient", as_index=False).first().set_index("patient").loc[mat.columns]
    # Attach OS
    if study == "Braun":
        bs1 = pd.read_excel(RAW / "Braun_supplement.xlsx", sheet_name="S1_Clinical_and_Immune_Data", skiprows=1)
        bs1 = bs1.loc[bs1.Arm.eq("NIVOLUMAB") & bs1.RNA_ID.notna()].copy()
        bs1["patient"] = bs1["SUBJID"].astype(str)
        bs1 = bs1.drop_duplicates("patient").set_index("patient")
        clin["os_months"] = pd.to_numeric(bs1.reindex(clin.index)["OS"], errors="coerce")
        clin["os_event"] = pd.to_numeric(bs1.reindex(clin.index)["OS_CNSR"], errors="coerce")
        clin["pfs_months"] = pd.to_numeric(bs1.reindex(clin.index)["PFS"], errors="coerce")
        clin["pfs_event"] = pd.to_numeric(bs1.reindex(clin.index)["PFS_CNSR"], errors="coerce")
        clin["purity"] = pd.to_numeric(bs1.reindex(clin.index)["Purity"], errors="coerce")
        clin["immune_phenotype"] = bs1.reindex(clin.index)["ImmunoPhenotype"]
    elif study == "Liu":
        clin["os_months"] = pd.to_numeric(clin["OS_MONTHS"], errors="coerce")
        clin["os_event"] = clin["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    elif study in {"Zhao", "Hugo", "Gide", "Riaz"}:
        clin["os_months"] = pd.to_numeric(clin["overall survival (days)"], errors="coerce") / 30.4375
        clin["os_event"] = clin["vital status"].map({"Dead": 1, "Alive": 0})
    elif study == "Kim":
        clin["os_months"] = np.nan
        clin["os_event"] = np.nan
    return mat, clin, False


def boot_spearman(x, y, seed, n_boot=5000):
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    xb = x[idx]
    yb = y[idx]
    # Assign exact average midranks per bootstrap draw so resampled ties are handled properly
    rx = rankdata(xb, axis=1)
    ry = rankdata(yb, axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    r_boot = np.divide((rx * ry).sum(axis=1), denom, out=np.full(n_boot, np.nan), where=denom > 0)
    lo, hi = np.nanquantile(r_boot, [0.025, 0.975])
    return rho, float(lo), float(hi)


def reml_meta(y, v):
    y = np.asarray(y, dtype=float)
    v = np.asarray(v, dtype=float)
    k = len(y)
    def neg_reml(tau2):
        w = 1.0 / (v + tau2)
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + tau2)) + np.log(np.sum(w)) + np.sum(w * (y - mu) ** 2))
    opt = minimize_scalar(neg_reml, bounds=(0.0, max(4.0, np.var(y) * 10)), method="bounded", options={"xatol": 1e-12})
    tau2 = opt.x if opt.fun < neg_reml(0.0) - 1e-10 else 0.0
    w = 1.0 / (v + tau2)
    mu = float(np.sum(w * y) / np.sum(w))
    hk = max(1.0, float(np.sum(w * (y - mu) ** 2) / (k - 1)))
    sem2 = hk / float(np.sum(w))
    hw_ci = float(t_dist.ppf(0.975, k - 1) * np.sqrt(sem2))
    hw_pi = float(t_dist.ppf(0.975, k - 2) * np.sqrt(sem2 + tau2))
    p_val = float(2 * t_dist.sf(abs(mu) / np.sqrt(sem2), k - 1))
    return dict(k=k, pooled=mu, ci_low=mu - hw_ci, ci_high=mu + hw_ci,
                pi_low=mu - hw_pi, pi_high=mu + hw_pi, tau2=tau2, hk=hk, p_value=p_val)


def logit_llf(y, X):
    """Exact unpenalized logistic regression log-likelihood via Newton-Raphson (IRLS)."""
    n, p = X.shape
    X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    X_int = np.column_stack([np.ones(n), X_std])
    beta = np.zeros(p + 1)
    for _ in range(50):
        z = X_int @ beta
        pr = sigmoid(z)
        w = np.clip(pr * (1.0 - pr), 1e-12, None)
        g = X_int.T @ (y - pr)
        H = X_int.T @ (w[:, None] * X_int)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-11:
            break
    z = X_int @ beta
    return float(np.sum(y * z - np.logaddexp(0.0, z)))


def fit_cox_efron(time, event, X_mat):
    """Exact Cox PH with Efron ties via Newton/BFGS + Hessian SE."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    X = np.asarray(X_mat, dtype=float)
    n, p = X.shape
    # Sort descending by time
    order = np.argsort(-time, kind="mergesort")
    t_s = time[order]
    e_s = event[order]
    X_s = X[order]
    # Precompute unique event times
    unique_event_times = np.unique(t_s[e_s == 1])[::-1]

    def neg_pl(beta):
        eta = X_s @ beta
        eta_shift = eta - np.max(eta)
        exp_eta = np.exp(eta_shift)
        cum_exp = np.cumsum(exp_eta)
        ll = 0.0
        for ut in unique_event_times:
            ev_mask = (t_s == ut) & (e_s == 1)
            d = int(ev_mask.sum())
            # Risk set includes all subjects with t_s >= ut
            last_risk_idx = np.searchsorted(-t_s, -ut, side="right") - 1
            r_sum = cum_exp[last_risk_idx]
            d_sum = exp_eta[ev_mask].sum()
            ll += np.sum(eta_shift[ev_mask])
            for j in range(d):
                ll -= np.log(r_sum - (j / d) * d_sum)
        return -ll

    def grad_hess(beta):
        eta = X_s @ beta
        eta_shift = eta - np.max(eta)
        exp_eta = np.exp(eta_shift)
        cum_exp = np.cumsum(exp_eta)
        cum_x = np.cumsum(X_s * exp_eta[:, None], axis=0)
        # X_i X_i^T * exp_eta
        xx = (X_s[:, :, None] * X_s[:, None, :]) * exp_eta[:, None, None]
        cum_xx = np.cumsum(xx, axis=0)
        g = np.zeros(p)
        H = np.zeros((p, p))
        for ut in unique_event_times:
            ev_mask = (t_s == ut) & (e_s == 1)
            d = int(ev_mask.sum())
            last_risk_idx = np.searchsorted(-t_s, -ut, side="right") - 1
            r0 = cum_exp[last_risk_idx]
            r1 = cum_x[last_risk_idx]
            r2 = cum_xx[last_risk_idx]
            d0 = exp_eta[ev_mask].sum()
            d1 = (X_s[ev_mask] * exp_eta[ev_mask, None]).sum(axis=0)
            d2 = xx[ev_mask].sum(axis=0)
            g += X_s[ev_mask].sum(axis=0)
            for j in range(d):
                frac = j / d
                denom = r0 - frac * d0
                num1 = r1 - frac * d1
                num2 = r2 - frac * d2
                mean1 = num1 / denom
                g -= mean1
                H += (num2 / denom) - np.outer(mean1, mean1)
        return -g, H

    res = minimize(neg_pl, np.zeros(p), jac=lambda b: grad_hess(b)[0], hess=lambda b: grad_hess(b)[1],
                   method="Newton-CG", options={"xtol": 1e-11})
    beta = res.x
    _, H = grad_hess(beta)
    cov = np.linalg.inv(H)
    se = np.sqrt(np.diag(cov))
    from scipy.stats import norm
    pvals = 2 * norm.sf(np.abs(beta) / se)
    return beta, se, pvals


def fit_cox(df, predictors):
    sub = df.dropna(subset=["os_months", "os_event"] + predictors).copy()
    sub = sub.loc[sub["os_months"] > 0]
    X = sub[predictors].copy()
    for c in predictors:
        X[c] = (X[c] - X[c].mean()) / X[c].std(ddof=1)
    beta, se, pvals = fit_cox_efron(sub["os_months"].to_numpy(float), sub["os_event"].to_numpy(int), X.to_numpy(float))
    out = {}
    for j, c in enumerate(predictors):
        b = float(beta[j])
        s = float(se[j])
        out[c] = dict(
            n=len(sub), events=int(sub["os_event"].sum()),
            log_hr=b, se=s, var=s**2,
            hr=float(np.exp(b)),
            ci_low=float(np.exp(b - 1.96 * s)),
            ci_high=float(np.exp(b + 1.96 * s)),
            p_value=float(pvals[j]),
        )
    return out


def main():
    ref_scores = pd.read_table(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_three_patient_scores.tsv", dtype={"patient": str})

    all_patient_rows = []
    all_os_patient_rows = []
    cov_rows = []
    corr_rows = []
    cox_rows = []
    incr_rows = []
    strat_rows = []

    for idx_s, study in enumerate(STUDIES):
        print(f"=== Processing {study} ===", flush=True)
        mat, clin, is_imvigor = load_study_matrix_and_clinical(study)
        es, coverage = run_gsva(mat, ALL_SETS)
        for sig, (p_n, t_n) in coverage.items():
            cov_rows.append(dict(study=study, signature=sig, present=p_n, total=t_n))

        if is_imvigor:
            clin_clean = clin.drop(columns=[c for c in ["Neut_IFN15", "IFNg_6"] if c in clin.columns])
            df = clin_clean.merge(es.reset_index().rename(columns={"Name": "sample"}), on="sample", validate="one_to_one")
            df["os_months"] = pd.to_numeric(df["os"], errors="coerce")
            df["os_event"] = pd.to_numeric(df["censOS"], errors="coerce")
            # Keep unique patients for OS (average single duplicate NE patient across its 2 samples)
            df_pat = df.groupby("patient", as_index=False).agg({
                "response_class": "first",
                "os_months": "first",
                "os_event": "first",
                "Immune phenotype": "first",
                **{k: "mean" for k in ALL_SETS}
            })
            df_eval = df_pat.loc[df_pat.response_class.notna()].copy()
        else:
            df_pat = clin.join(es, how="inner").rename_axis("patient").reset_index()
            df_eval = df_pat.loc[df_pat.response_class.notna()].copy()

        # Verify exact match to published reanalysis scores (except Van Allen uses Van_TPM for full gene sets)
        ref_sub = ref_scores.loc[ref_scores.study.eq(study)].set_index("patient")
        ev_chk = df_eval.set_index("patient").loc[ref_sub.index]
        assert len(ev_chk) == len(ref_sub)
        if study != "Van Allen":
            np.testing.assert_allclose(ev_chk["Neut_IFN15"].values, ref_sub["Neut_IFN15"].values, atol=1e-6)
            np.testing.assert_allclose(ev_chk["IFNg_6"].values, ref_sub["IFNg_6"].values, atol=1e-6)
        else:
            r_chk = spearmanr(ev_chk["Neut_IFN15"].values, ref_sub["Neut_IFN15"].values).statistic
            print(f"  Van Allen secondary vs primary Neut_IFN15 Spearman rho = {r_chk:.4f}")
            # Keep primary Neut_IFN15 and IFNg_6 for exact clinical alignment, use secondary for extended panels
            ev_chk["Neut_IFN15_sec"] = ev_chk["Neut_IFN15"]
            ev_chk["Neut_IFN15"] = ref_sub["Neut_IFN15"].values
            ev_chk["IFNg_6"] = ref_sub["IFNg_6"].values
            df_eval = ev_chk.reset_index()
            # Also align df_pat
            df_pat = df_pat.set_index("patient")
            df_pat.loc[ref_sub.index, "Neut_IFN15"] = ref_sub["Neut_IFN15"].values
            df_pat.loc[ref_sub.index, "IFNg_6"] = ref_sub["IFNg_6"].values
            df_pat = df_pat.reset_index()

        df_eval["study"] = study
        df_eval["Neut_IFN15_for_correlations"] = df_eval["Neut_IFN15_sec"] if study == "Van Allen" else df_eval["Neut_IFN15"]
        all_patient_rows.append(df_eval[["study", "patient", "response_class", "os_months", "os_event", *ALL_SETS, "Neut_IFN15_for_correlations"]])
        df_pat["study"] = study
        os_sub = df_pat.dropna(subset=["os_months", "os_event"]).copy()
        os_sub = os_sub.loc[os_sub["os_months"] > 0]
        if len(os_sub):
            all_os_patient_rows.append(os_sub[["study", "patient", "response_class", "os_months", "os_event", *ALL_SETS]])

        # 1) Pan-cohort correlations on response-evaluable patients (n=819 total)
        x_neut = df_eval["Neut_IFN15"].to_numpy(float) if study != "Van Allen" else df_eval["Neut_IFN15_sec"].to_numpy(float)
        for comp in ["ISG_RS", "ISG_RS_disjoint", "IFNG_GS_disjoint", "IFNg_6", "NeuAbundance", "IMmotion150_Teff"]:
            y_comp = df_eval[comp].to_numpy(float)
            rho, lo, hi = boot_spearman(x_neut, y_comp, seed=20261205 + idx_s * 17 + len(comp))
            corr_rows.append(dict(study=study, n=len(df_eval), comparator=comp, rho=rho, ci_low=lo, ci_high=hi))

        # 2) Overall Survival Cox PH (on all OS-evaluable pretreatment patients AND response-evaluable subset)
        if df_pat["os_months"].notna().sum() >= 10:
            for scope_name, scope_df in [("all_pre_os", df_pat), ("response_evaluable", df_eval)]:
                for model_name, preds in [
                    ("univar_NeutIFN15", ["Neut_IFN15"]),
                    ("univar_IFNg6", ["IFNg_6"]),
                    ("univar_ISGRS_disjoint", ["ISG_RS_disjoint"]),
                    ("bivar_NeutIFN15_adj_IFNg6", ["Neut_IFN15", "IFNg_6"]),
                    ("bivar_NeutIFN15_adj_ISGRS", ["Neut_IFN15", "ISG_RS_disjoint"]),
                    ("bivar_IFNg6_adj_ISGRS", ["IFNg_6", "ISG_RS_disjoint"]),
                    ("trivar_NeutIFN15_IFNg6_ISGRS", ["Neut_IFN15", "IFNg_6", "ISG_RS_disjoint"]),
                ]:
                    res = fit_cox(scope_df, preds)
                    for term, vals in res.items():
                        cox_rows.append(dict(study=study, scope=scope_name, model=model_name, term=term, **vals))

        # 3) Incremental response discrimination over IFN-g-6 (LRT + repeated 5-fold CV AUC)
        y_bin = df_eval["response_class"].to_numpy(int)
        X_g6 = df_eval[["IFNg_6"]].to_numpy(float)
        X_n15 = df_eval[["Neut_IFN15"]].to_numpy(float)
        X_both = df_eval[["IFNg_6", "Neut_IFN15"]].to_numpy(float)
        ll_g6 = logit_llf(y_bin, X_g6)
        ll_n15 = logit_llf(y_bin, X_n15)
        ll_both = logit_llf(y_bin, X_both)
        lrt_add_n15 = max(0.0, 2 * (ll_both - ll_g6))
        p_add_n15 = float(chi2.sf(lrt_add_n15, 1))
        lrt_add_g6 = max(0.0, 2 * (ll_both - ll_n15))
        p_add_g6 = float(chi2.sf(lrt_add_g6, 1))

        # Repeated 5-fold CV AUC (or 3-fold if minority class < 8)
        n_splits = 5 if min(y_bin.sum(), (1 - y_bin).sum()) >= 8 else 3
        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=20, random_state=20261205 + idx_s)
        aucs = {k: [] for k in ["Neut_IFN15", "IFNg_6", "Both"]}
        for tr, te in rskf.split(X_both, y_bin):
            for k, cols in [("Neut_IFN15", ["Neut_IFN15"]), ("IFNg_6", ["IFNg_6"]), ("Both", ["IFNg_6", "Neut_IFN15"])]:
                Xtr = df_eval[cols].to_numpy(float)[tr]
                Xte = df_eval[cols].to_numpy(float)[te]
                mu_tr, sd_tr = Xtr.mean(0), Xtr.std(0) + 1e-12
                clf = LogisticRegression(C=1.0, solver="lbfgs").fit((Xtr - mu_tr) / sd_tr, y_bin[tr])
                p_te = clf.predict_proba((Xte - mu_tr) / sd_tr)[:, 1]
                aucs[k].append(roc_auc_score(y_bin[te], p_te))
        incr_rows.append(dict(
            study=study, n=len(df_eval), responders=int(y_bin.sum()),
            lrt_add_NeutIFN15_to_IFNg6=lrt_add_n15, p_add_NeutIFN15=p_add_n15,
            lrt_add_IFNg6_to_NeutIFN15=lrt_add_g6, p_add_IFNg6=p_add_g6,
            cv_auc_NeutIFN15=float(np.mean(aucs["Neut_IFN15"])),
            cv_auc_IFNg6=float(np.mean(aucs["IFNg_6"])),
            cv_auc_Both=float(np.mean(aucs["Both"])),
            cv_delta_Both_minus_IFNg6=float(np.mean(aucs["Both"]) - np.mean(aucs["IFNg_6"])),
        ))

        # 4) Stratification by immune infiltration (IMmotion150_Teff median split across all 9 cohorts)
        med_teff = df_eval["IMmotion150_Teff"].median()
        for stratum, mask in [("Teff_low", df_eval["IMmotion150_Teff"] <= med_teff), ("Teff_high", df_eval["IMmotion150_Teff"] > med_teff)]:
            sub = df_eval.loc[mask]
            y_sub = sub["response_class"].to_numpy(int)
            auc_n = float(roc_auc_score(y_sub, sub["Neut_IFN15"])) if len(np.unique(y_sub)) == 2 else np.nan
            auc_g = float(roc_auc_score(y_sub, sub["IFNg_6"])) if len(np.unique(y_sub)) == 2 else np.nan
            x_s = sub["Neut_IFN15"].to_numpy(float) if study != "Van Allen" else sub["Neut_IFN15_sec"].to_numpy(float)
            rho_isg = float(spearmanr(x_s, sub["ISG_RS_disjoint"]).statistic)
            rho_neu = float(spearmanr(x_s, sub["NeuAbundance"]).statistic)
            strat_rows.append(dict(
                study=study, strat_type="Teff_median", stratum=stratum,
                n=len(sub), responders=int(y_sub.sum()),
                median_NeutIFN15=float(sub["Neut_IFN15"].median()),
                rho_ISGRS_disjoint=rho_isg, rho_NeuAbundance=rho_neu,
                auc_NeutIFN15=auc_n, auc_IFNg6=auc_g
            ))

        # Specific histological immune phenotype in IMvigor210 and WES purity in Braun
        if study == "Mariathasan":
            for phen in ["desert", "excluded", "inflamed"]:
                sub = df_eval.loc[df_eval["Immune phenotype"] == phen]
                y_sub = sub["response_class"].to_numpy(int)
                strat_rows.append(dict(
                    study="Mariathasan", strat_type="histologic_immune_phenotype", stratum=phen,
                    n=len(sub), responders=int(y_sub.sum()),
                    median_NeutIFN15=float(sub["Neut_IFN15"].median()),
                    rho_ISGRS_disjoint=float(spearmanr(sub["Neut_IFN15"], sub["ISG_RS_disjoint"]).statistic),
                    rho_NeuAbundance=float(spearmanr(sub["Neut_IFN15"], sub["NeuAbundance"]).statistic),
                    auc_NeutIFN15=float(roc_auc_score(y_sub, sub["Neut_IFN15"])),
                    auc_IFNg6=float(roc_auc_score(y_sub, sub["IFNg_6"])),
                ))
        if study == "Braun":
            sub_p = df_eval.dropna(subset=["purity"])
            med_p = sub_p["purity"].median()
            print(f"  Braun purity n={len(sub_p)}, spearman(NeutIFN15, purity)={spearmanr(sub_p['Neut_IFN15'], sub_p['purity']).statistic:.3f}, spearman(IFNg6, purity)={spearmanr(sub_p['IFNg_6'], sub_p['purity']).statistic:.3f}")
            for stratum, mask in [("Purity_low", sub_p["purity"] <= med_p), ("Purity_high", sub_p["purity"] > med_p)]:
                sub = sub_p.loc[mask]
                y_sub = sub["response_class"].to_numpy(int)
                strat_rows.append(dict(
                    study="Braun", strat_type="WES_purity_median", stratum=stratum,
                    n=len(sub), responders=int(y_sub.sum()),
                    median_NeutIFN15=float(sub["Neut_IFN15"].median()),
                    rho_ISGRS_disjoint=float(spearmanr(sub["Neut_IFN15"], sub["ISG_RS_disjoint"]).statistic),
                    rho_NeuAbundance=float(spearmanr(sub["Neut_IFN15"], sub["NeuAbundance"]).statistic),
                    auc_NeutIFN15=float(roc_auc_score(y_sub, sub["Neut_IFN15"])),
                    auc_IFNg6=float(roc_auc_score(y_sub, sub["IFNg_6"])),
                ))

    # Save tables
    pd.concat(all_patient_rows, ignore_index=True).to_csv(OUT / "pancohort_patient_scores.tsv", sep="\t", index=False)
    pd.concat(all_os_patient_rows, ignore_index=True).to_csv(OUT / "pancohort_os_patient_scores.tsv", sep="\t", index=False)
    pd.DataFrame(cov_rows).to_csv(OUT / "pancohort_gene_coverage.tsv", sep="\t", index=False)
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(OUT / "pancohort_correlations.tsv", sep="\t", index=False)
    cox_df = pd.DataFrame(cox_rows)
    cox_df.to_csv(OUT / "pancohort_os_cox.tsv", sep="\t", index=False)
    incr_df = pd.DataFrame(incr_rows)
    incr_df.to_csv(OUT / "pancohort_incremental_response.tsv", sep="\t", index=False)
    strat_df = pd.DataFrame(strat_rows)
    strat_df.to_csv(OUT / "pancohort_stratification.tsv", sep="\t", index=False)

    # Meta-analyze OS Cox HRs across the 8 cohorts
    cox_meta = []
    for (scope, model, term), g in cox_df.groupby(["scope", "model", "term"]):
        m = reml_meta(g["log_hr"], g["var"])
        cox_meta.append(dict(
            scope=scope, model=model, term=term, k=m["k"],
            total_n=int(g["n"].sum()), total_events=int(g["events"].sum()),
            hr=np.exp(m["pooled"]), ci_low=np.exp(m["ci_low"]), ci_high=np.exp(m["ci_high"]),
            pi_low=np.exp(m["pi_low"]), pi_high=np.exp(m["pi_high"]),
            p_value=m["p_value"], tau2=m["tau2"]
        ))
    cox_meta_df = pd.DataFrame(cox_meta)
    cox_meta_df.to_csv(OUT / "pancohort_os_meta.tsv", sep="\t", index=False)
    col_check = cox_meta_df.loc[
        cox_meta_df["model"].isin(["bivar_IFNg6_adj_ISGRS", "trivar_NeutIFN15_IFNg6_ISGRS"]),
        ["scope", "model", "term", "k", "total_n", "total_events", "hr", "ci_low", "ci_high", "p_value"]
    ]
    col_check.to_csv(OUT / "pancohort_os_collinearity_check.tsv", sep="\t", index=False)

    # Print crisp summaries
    print("\n=== SUMMARY 1: PAN-COHORT CORRELATIONS WITH NeutIFN-15 (9 cohorts) ===")
    piv = corr_df.pivot(index="study", columns="comparator", values="rho").loc[STUDIES]
    print(piv.round(3).to_string())
    print("\nMedians across 9 cohorts:")
    print(piv.median().round(3).to_string())
    print("\nMin-Max across 9 cohorts:")
    for col in piv.columns:
        print(f"  {col:18s}: median={piv[col].median():.3f} (range {piv[col].min():.3f} to {piv[col].max():.3f})")

    print("\n=== SUMMARY 2: OS COX META-ANALYSIS (8 cohorts) ===")
    print(cox_meta_df.loc[cox_meta_df.scope.eq("response_evaluable")].round(3).to_string(index=False))
    print("\nAll pretreatment OS-evaluable patients:")
    print(cox_meta_df.loc[cox_meta_df.scope.eq("all_pre_os")].round(3).to_string(index=False))

    print("\n=== SUMMARY 3: INCREMENTAL RESPONSE DISCRIMINATION OVER IFN-g-6 ===")
    print(incr_df.round(3).to_string(index=False))
    print(f"Mean CV AUC: NeutIFN15={incr_df.cv_auc_NeutIFN15.mean():.3f}, IFNg6={incr_df.cv_auc_IFNg6.mean():.3f}, Both={incr_df.cv_auc_Both.mean():.3f}, median delta={incr_df.cv_delta_Both_minus_IFNg6.median():.3f}")

    print("\n=== SUMMARY 4: IMVIGOR210 HISTOLOGIC IMMUNE PHENOTYPE & BRAUN PURITY ===")
    print(strat_df.loc[strat_df.strat_type.ne("Teff_median")].round(3).to_string(index=False))
    print("\nTeff-low vs Teff-high median across 9 cohorts:")
    print(strat_df.loc[strat_df.strat_type.eq("Teff_median")].groupby("stratum")[["rho_ISGRS_disjoint", "rho_NeuAbundance", "auc_NeutIFN15", "auc_IFNg6"]].median().round(3).to_string())


if __name__ == "__main__":
    main()
