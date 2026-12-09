"""Pair two patient ROC AUCs within study, then synthesize pretreatment cohorts."""
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import t
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLIN = ROOT / "data/clinical_reanalysis"
OUT = ROOT / "data/clinical_and_mechanism_audit/clinical"
NAMES = ["Neut_IFN15", "IFNg_6", "CRC_selective9"]
DELTA = "Neut_IFN15_minus_IFNg_6"


def paired_stats(d, seed):
    """U-statistic, paired DeLong covariance, paired stratified bootstrap CI."""
    cases = d.loc[d.response_class.eq(1), NAMES].to_numpy()
    controls = d.loc[d.response_class.eq(0), NAMES].to_numpy()
    a, b = len(cases), len(controls)
    pairs = (cases[:, None, :] > controls).astype(float) + 0.5 * (cases[:, None, :] == controls)
    auc = pairs.mean(axis=(0, 1))
    np.testing.assert_allclose(auc, [roc_auc_score(d.response_class, d[key]) for key in NAMES])
    cov = np.cov(pairs.mean(axis=1).T) / a + np.cov(pairs.mean(axis=0).T) / b
    rng = np.random.default_rng(seed)
    case_weights = rng.multinomial(a, np.full(a, 1 / a), size=5000)
    control_weights = rng.multinomial(b, np.full(b, 1 / b), size=5000)
    boot = np.column_stack([np.sum((case_weights @ pairs[:, :, j]) * control_weights, axis=1) / (a * b)
                            for j in range(len(NAMES))])
    rows = []
    for j, name in enumerate(NAMES):
        lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
        rows.append(dict(measure=name, value=auc[j], variance=cov[j, j], ci_low=lo, ci_high=hi))
    diff = np.array([1.0, -1.0, 0.0])
    lo, hi = np.quantile(boot @ diff, [0.025, 0.975])
    rows.append(dict(measure=DELTA, value=auc @ diff, variance=diff @ cov @ diff, ci_low=lo, ci_high=hi))
    return rows


def synthesize(group, measure):
    y = group.value.to_numpy()
    v = group.variance.to_numpy()
    if measure != DELTA:
        v = v / (y * (1 - y)) ** 2
        y = logit(y)
        back = expit
    else:
        back = np.asarray
    assert np.all(v > 0)
    k = len(y)

    def neg_reml(tau2):
        w = 1 / (v + tau2)
        return (np.log(v + tau2).sum() + np.log(w.sum()) + (w * (y - w @ y / w.sum()) ** 2).sum()) / 2

    opt = minimize_scalar(neg_reml, bounds=(0, max(4, np.var(y) * 10)), method="bounded",
                          options={"xatol": 1e-12})
    assert opt.success
    tau2 = opt.x if opt.fun < neg_reml(0) - 1e-10 else 0.0
    w = 1 / (v + tau2)
    mu = w @ y / w.sum()
    hk_factor = max(1.0, np.sum(w * (y - mu) ** 2) / (k - 1))
    sem2 = hk_factor / w.sum()
    hw_ci = t.ppf(.975, k - 1) * np.sqrt(sem2)
    hw_pi = t.ppf(.975, k - 2) * np.sqrt(sem2 + tau2)
    return dict(measure=measure, k=k, pooled=back(mu), ci_low=back(mu - hw_ci), ci_high=back(mu + hw_ci),
                pi_low=back(mu - hw_pi), pi_high=back(mu + hw_pi), tau_squared=tau2,
                model_scale="difference" if measure == DELTA else "logit AUC", modified_hk_factor=hk_factor)


def main():
    scores = pd.read_table(OUT / "pretreatment_three_patient_scores.tsv", dtype={"patient": str})
    published = pd.read_table(CLIN / "published_vs_measured.tsv")
    rows = []
    coverage = []
    for order, r in published.iterrows():
        measured = pd.notna(r.measured_IFNg_6)
        inside = r.ci_low_IFNg_6 <= r.published_IFNg_6 <= r.ci_high_IFNg_6 if measured else None
        coverage.append(dict(study=r.study, timepoint=r.timepoint, fig7_n=r.fig7_n, auc_n=r.n_patients,
                             published_IFNg_6=r.published_IFNg_6, measured_IFNg_6=r.measured_IFNg_6,
                             measured_CI_low=r.ci_low_IFNg_6, measured_CI_high=r.ci_high_IFNg_6,
                             measured_minus_published=r.measured_IFNg_6 - r.published_IFNg_6,
                             published_inside_measured_CI=inside, status=r.status))
        if not measured or r.timepoint != "PRE":
            continue
        d = scores[scores.study.eq(r.study)]
        assert d.patient.is_unique and len(d) == r.n_patients and d.response_class.sum() == r.responders
        stats = paired_stats(d, 20261129 + order)
        for metric in stats:
            name = metric["measure"]
            if name in NAMES[:2]:
                np.testing.assert_allclose([metric["value"], metric["ci_low"], metric["ci_high"]],
                                           r[[f"measured_{name}", f"ci_low_{name}", f"ci_high_{name}"]].values.astype(float),
                                           atol=2e-8)
            rows.append(dict(study=r.study, n=len(d), responders=int(d.response_class.sum()),
                             nonresponders=int(len(d) - d.response_class.sum()), **metric))
    details = pd.DataFrame(rows)
    assert len(details) == 36
    details.to_csv(OUT / "pretreatment_auc_and_paired_differences.tsv", sep="\t", index=False, float_format="%.12g")
    pd.DataFrame(coverage).to_csv(OUT / "published_IFNg6_interval_check.tsv", sep="\t", index=False, float_format="%.12g")
    meta = []
    for key, subset in details.groupby("measure", sort=False):
        for omitted in [None, *subset.study]:
            scope = subset if omitted is None else subset[subset.study.ne(omitted)]
            meta.append(dict(omitted_study=omitted or "none", **synthesize(scope, key)))
    pd.DataFrame(meta).to_csv(OUT / "pretreatment_random_effects.tsv", sep="\t", index=False, float_format="%.12g")
    print(pd.DataFrame(meta).query("omitted_study == 'none'").round(4).to_string(index=False))
    print(details.query("measure == @DELTA").round(4).to_string(index=False))
    print(details.query("measure == 'CRC_selective9'").round(4).to_string(index=False))
    (OUT / "software.json").write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__,
        pandas=pd.__version__, scipy=scipy.__version__, bootstrap_draws=5000, bootstrap_seed="20261129 + 0-based published row"),
        indent=2))


if __name__ == "__main__":
    main()
