"""Audit the analytical score-level benchmark against the frozen 270 bulk runs."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, ndtri
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get('NEUTIFN15_ROOT', Path(__file__).resolve().parents[3]))
BASE = ROOT / 'data/open_group_simulation'
OUT = ROOT / 'data/clinical_and_mechanism_audit/mechanism'
OUT.mkdir(parents=True, exist_ok=True)
P15 = 'IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()


def save(frame, name):
    frame.to_csv(OUT / name, sep='\t', index=False, float_format='%.12g')


def main():
    runs = pd.read_csv(BASE / 'open_group_runs.tsv', sep='\t').query("level == 'bulk'").copy()
    scores = pd.read_csv(BASE / 'inputs/fixed_bulk_scores.tsv', sep='\t').set_index('blind', verify_integrity=True)
    membership = pd.read_csv(BASE / 'inputs/design_membership.tsv', sep='\t')
    checks = []
    for draw, group in membership.groupby('draw', sort=False):
        assert not group.blind.duplicated().any()
        y = group.label.to_numpy() == 1
        x = scores.loc[group.blind, 'NeutIFN15'].to_numpy()
        a, b = x[y], x[~y]
        z = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1)/len(a) + b.var(ddof=1)/len(b))
        checks.append(dict(draw=draw, welch_recalculated=z, fixed_recalculated=roc_auc_score(y,x)))
    runs = runs.merge(pd.DataFrame(checks), validate='many_to_one')
    assert runs.draw.nunique() == 270 and len(runs) == 540
    assert np.allclose(runs.z_fixed, runs.welch_recalculated, atol=2e-12, rtol=0)
    assert np.allclose(runs.fixed_bulk_auc, runs.fixed_recalculated, atol=2e-12, rtol=0)
    runs['gaussian_estimate_benchmark'] = ndtr(runs.z_fixed)
    # Under equal normal within-group variances, this is the patient-SD benchmark.
    runs['gaussian_patient_equal_sd_benchmark'] = ndtr(runs.z_fixed * np.sqrt((1/runs.n_R + 1/runs.n_NR)/2))
    summaries = []
    for mode, data in runs.groupby('dispersion'):
        for key, group in [('all', data), *list(data.groupby('analysis'))]:
            if len(group) < 3:
                continue
            z = group.z_fixed.to_numpy()
            auc = group.auc_NeutIFN15.to_numpy()
            # 68 x 230 simulated comparisons per design, including the size scans.
            eps = 0.5 / (68 * 230)
            interior = (auc > 0) & (auc < 1)
            normal = ndtri(np.clip(auc, eps, 1-eps))
            def fit_origin(x, y):
                return np.dot(x, y) / np.dot(x, x)
            slope = fit_origin(z, normal)
            beta, intercept = np.polyfit(z, normal, 1)
            prediction = ndtr(slope * z)
            probit_pred = slope * z
            alt = minimize_scalar(lambda c: np.mean((auc-ndtr(c*z))**2),bounds=(0,5), method='bounded')
            summaries.append(dict(dispersion=mode, group=key, designs=len(group), exact_zero=int((auc==0).sum()),
                exact_one=int((auc==1).sum()), slope_origin=slope, slope_interior=fit_origin(z[interior],normal[interior]),
                slope_auc_scale=alt.x, slope_with_intercept=beta, intercept=intercept,
                probit_rmse=np.sqrt(np.mean((probit_pred-normal)**2)),auc_mae=np.mean(np.abs(prediction-auc)),
                auc_rmse=np.sqrt(np.mean((prediction-auc)**2)),auc_mae_c1=np.mean(np.abs(ndtr(z)-auc)),
                spearman=spearmanr(z,auc).statistic, observed_extreme_fraction=np.mean((auc<.1)|(auc>.9)),
                null_gaussian_extreme_fraction=2*ndtr(-ndtri(.9)/slope),
                observed_median_abs_distance=np.median(np.abs(auc-.5)),null_gaussian_median_abs_distance=ndtr(slope*ndtri(.75))-.5))
        full = next(r for r in summaries if r['dispersion']==mode and r['group']=='all')
        runs.loc[data.index,'probit_fitted_all'] = ndtr(full['slope_origin'] * data.z_fixed)
    save(pd.DataFrame(summaries), 'probit_fits.tsv')
    save(runs[['draw','analysis','target_auc','n_R','n_NR','dispersion','fixed_bulk_auc','z_fixed','auc_NeutIFN15','gaussian_estimate_benchmark','gaussian_patient_equal_sd_benchmark','probit_fitted_all']], 'design_probit.tsv')
    save(runs.groupby(['dispersion','analysis','target_auc'],dropna=False).agg(designs=('draw','size'),median_welch=('z_fixed','median'),median_fixed=('fixed_bulk_auc','median'), median_gaussian_est=('gaussian_estimate_benchmark','median'),median_sim_auc=('auc_NeutIFN15','median')).reset_index(),'calibration.tsv')
    mat = pd.read_csv(BASE/'inputs/IM210_blinded_linear_TPM_298.tsv.gz',sep='\t',index_col=0)
    x = mat.loc[P15,scores.index].T
    tri = np.triu_indices(len(P15),1)
    corr = []
    pairs = []
    for group, frame in [('all',x),('R',x.loc[scores.response==1]),('NR',x.loc[scores.response==0])]:
        for unit, values in [('linear_TPM',frame),('log2_1plus_TPM',np.log2(1+frame))]:
            for method in ['pearson','spearman']:
                m = values.corr(method=method).to_numpy()[tri]
                corr.append(dict(group=group,n=len(values),scale=unit,correlation=method,pairs=len(m),
                    mean=m.mean(),median=np.median(m),minimum=m.min(),maximum=m.max(),linear_standardized_mean_SD_ratio=np.sqrt(1+14*m.mean())))
                for i,j,r in zip(*tri,m):
                    pairs.append(dict(group=group,scale=unit,correlation=method,gene1=P15[i],gene2=P15[j],r=r))
    save(pd.DataFrame(corr),'correlation_summary.tsv')
    save(pd.DataFrame(pairs),'gene_pair_correlations.tsv')
    z = runs.query("draw=='observed'").z_fixed.iat[0]
    print('Observed Welch',z,'Phi(z)',ndtr(z))
    print(pd.DataFrame(summaries).query("group in ['all','permutation']").to_string(index=False))
    print(pd.DataFrame(corr).to_string(index=False))


if __name__ == '__main__':
    main()
