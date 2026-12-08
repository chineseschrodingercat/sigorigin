import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from paths import INPUTS, OUT
B = str(INPUTS) + '/'
O = str(OUT) + '/'
con = pd.read_csv(B + 'contrasts.tsv', sep='\t')
des = pd.read_csv(B + 'design_membership.tsv', sep='\t')
fx = pd.read_csv(B + 'fixed_bulk_scores.tsv', sep='\t').set_index('blind')
runs = pd.read_json(O + 'open_group_runs.jsonl', lines=True)
runs = runs.merge(con[['draw', 'analysis', 'replicate', 'target_auc', 'n', 'fixed_bulk_auc']], on='draw', how='left')
# standardized group difference of fixed scores
z = {}
for d, g in des.groupby('draw'):
    s = fx.loc[g.blind, 'NeutIFN15'].values; y = g.label.values == 1
    a, b = s[y], s[~y]
    z[d] = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
runs['z_fixed'] = runs.draw.map(z)
runs.to_csv(O + 'open_group_runs.tsv', sep='\t', index=False)
f3 = lambda x: f'{x:.3f}'
f2 = lambda x: f'{x:.2f}'
def andjoin(xs):
    xs = list(xs); return ', '.join(xs[:-1]) + ' and ' + xs[-1]
N = {}
def sel(level, disp, analysis=None):
    q = runs[(runs.level == level) & (runs.dispersion == disp)]
    return q if analysis is None else q[q.analysis == analysis]
ob = lambda l, d, c='auc_NeutIFN15': sel(l, d, 'observed')[c].iloc[0]
N['obs_bulk_est'] = f3(ob('bulk', 'estimate')); N['obs_bulk_pat'] = f3(ob('bulk', 'patient'))
N['obs_neut_est'] = f3(ob('neutrophil', 'estimate')); N['obs_neut_pat'] = f3(ob('neutrophil', 'patient'))
obsn = sel('neutrophil', 'estimate', 'observed').iloc[0]; N['obs_neut_pos_R'] = int(obsn.targets_positive_R); N['obs_neut_pos_NR'] = int(obsn.targets_positive_NR)
N['obs_neut_zero_R'] = 15 - int(obsn.targets_positive_R)
N['ifng_obs_bulk_est'] = f3(ob('bulk', 'estimate', 'auc_IFNg6')); N['ifng_obs_bulk_pat'] = f3(ob('bulk', 'patient', 'auc_IFNg6'))
pm = con[con.analysis == 'permutation'].fixed_bulk_auc
pb = sel('bulk', 'estimate', 'permutation').auc_NeutIFN15
pp = sel('bulk', 'patient', 'permutation').auc_NeutIFN15
pn = sel('neutrophil', 'estimate', 'permutation').auc_NeutIFN15
pnp = sel('neutrophil', 'patient', 'permutation').auc_NeutIFN15
N['perm_meas_min'], N['perm_meas_max'] = f3(pm.min()), f3(pm.max())
N['perm_bulk_min'], N['perm_bulk_max'] = f3(pb.min()), f3(pb.max())
N['perm_bulk_dev'] = f2(np.median(np.abs(pb - 0.5))); N['perm_meas_dev'] = f2(np.median(np.abs(pm - 0.5)))
N['perm_pat_dev'] = f2(np.median(np.abs(pp - 0.5)))
N['perm_neut_dev'] = f2(np.median(np.abs(pn - 0.5))); N['perm_neutpat_dev'] = f2(np.median(np.abs(pnp - 0.5)))
N['perm_bulk_n90'] = int((pb > 0.9).sum()); N['perm_bulk_n10'] = int((pb < 0.1).sum())
N['perm_bulk_n_extreme'] = int(((pb > 0.9) | (pb < 0.1)).sum())
N['perm_n'] = int(len(pb))
N['perm_pat_min'], N['perm_pat_max'] = f3(pp.min()), f3(pp.max())
N['perm_neut_median'] = f2(pn.median())
N['perm_pat_ratio'] = f'{np.median(np.abs(pp - 0.5)) / np.median(np.abs(pm - 0.5)):.1f}'
def rank_of(obs, null):
    k = int(1 + (np.asarray(null) > obs).sum())
    suf = 'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')
    return f'{k}{suf}'
N['perm_bulk_rank'] = rank_of(ob('bulk', 'estimate'), pb); N['perm_meas_rank'] = rank_of(con[con.analysis == 'observed'].fixed_bulk_auc.iloc[0], pm)
N['perm_pat_rank'] = rank_of(ob('bulk', 'patient'), pp)
neut_perm = sel('neutrophil', 'estimate', 'permutation')
N['perm_neut_total'] = int(len(neut_perm)); N['perm_neut_complete'] = int(((neut_perm.targets_positive_R == 15) & (neut_perm.targets_positive_NR == 15)).sum())
N['neut_targets_scored_range'] = f'{int(neut_perm.targets_scored.min())}–{int(neut_perm.targets_scored.max())}'
# size sweep
rows = []
for n in [25, 50, 100, 200, 298]:
    an = 'observed' if n == 298 else 'size_scan'
    for lev, disp in [('bulk', 'estimate'), ('bulk', 'patient'), ('neutrophil', 'estimate'), ('neutrophil', 'patient')]:
        q = sel(lev, disp, an); q = q[q.n == n] if an == 'size_scan' else q
        est = q[q.status != 'not_estimable']
        rows.append(dict(n=n, level=lev, dispersion=disp, n_designs=len(q), n_estimable=len(est),
                         auc_median=est.auc_NeutIFN15.median() if len(est) else np.nan, auc_min=est.auc_NeutIFN15.min() if len(est) else np.nan,
                         auc_max=est.auc_NeutIFN15.max() if len(est) else np.nan, cv_R_median=est.target_cv_R.median() if len(est) else np.nan,
                         diff_median=est.target_log2_diff.median() if len(est) else np.nan, absdiff_median=est.target_log2_diff.abs().median() if len(est) else np.nan))
    qm = con[(con.analysis == an) & (con.n == n)] if an == 'size_scan' else con[con.analysis == 'observed']
    rows.append(dict(n=n, level='measured', dispersion='fixed', n_designs=len(qm), n_estimable=len(qm), auc_median=qm.fixed_bulk_auc.median(), auc_min=qm.fixed_bulk_auc.min(), auc_max=qm.fixed_bulk_auc.max()))
size = pd.DataFrame(rows); size.to_csv(O + 'open_group_size_summary.tsv', sep='\t', index=False)
g = lambda lev, disp, col='auc_median': size[(size.level == lev) & (size.dispersion == disp)].set_index('n')[col]
sn = g('neutrophil', 'estimate'); N['size_neut_50'] = f2(sn[50]); N['size_neut_200'] = f3(sn[200])
N['size_meas'] = andjoin(f2(v) for v in g('measured', 'fixed').values)
sb = g('bulk', 'estimate'); N['size_bulk'] = andjoin(f2(v) for v in sb.values)
cvr = g('bulk', 'estimate', 'cv_R_median'); N['cv_25'] = f3(cvr[25]); N['cv_50'] = f3(cvr[50]); N['cv_298'] = f3(cvr[298])
N['cv_pred_25'] = f3(cvr[298] * np.sqrt(68 / 6)); N['cv_pred_50'] = f3(cvr[298] * np.sqrt(68 / 11))
N['diff_size'] = ', '.join(f2(v) for v in g('bulk', 'estimate', 'diff_median').values)
N['absdiff_size'] = ', '.join(f2(v) for v in g('bulk', 'estimate', 'absdiff_median').values)
# calibration
cal = []
for t in [0.55, 0.65, 0.75]:
    for lev, disp in [('bulk', 'estimate'), ('bulk', 'patient'), ('neutrophil', 'estimate'), ('neutrophil', 'patient')]:
        q = sel(lev, disp, 'assigned_bulk_AUC'); q = q[np.isclose(q.target_auc, t)]
        cal.append(dict(target=t, level=lev, dispersion=disp, n=len(q), median=q.auc_NeutIFN15.median(), min=q.auc_NeutIFN15.min(), max=q.auc_NeutIFN15.max(), achieved=q.fixed_bulk_auc.median()))
cal = pd.DataFrame(cal); cal.to_csv(O + 'open_group_calibration_summary.tsv', sep='\t', index=False)
cb = cal[(cal.level == 'bulk') & (cal.dispersion == 'estimate')]; cp = cal[(cal.level == 'bulk') & (cal.dispersion == 'patient')]
N['cal_bulk'] = andjoin(f2(v) for v in cb['median']); N['cal_pat'] = andjoin(f2(v) for v in cp['median'])
N['cal_bulk_ranges'] = '; '.join(f'{a:.2f}–{b:.2f}' for a, b in zip(cb['min'], cb['max']))
be = runs[(runs.level == 'bulk') & (runs.dispersion == 'estimate')]
N['z_rho'] = f2(spearmanr(be.z_fixed, be.auc_NeutIFN15)[0])
bp = runs[(runs.level == 'bulk') & (runs.dispersion == 'patient')]
N['z_rho_pat'] = f2(spearmanr(bp.z_fixed, bp.auc_NeutIFN15)[0])
N['abs_obs_best'] = f'{max(float(N["obs_bulk_est"]), float(N["obs_neut_est"])):.2f}'
N['abs_perm'] = f'{float(N["perm_bulk_min"]):.2f}–{float(N["perm_bulk_max"]):.2f}'
pj = json.load(open(O + 'open_patient_neutrophil.json'))
N['pat_neut_auc'] = f3(pj['auc']); N['pat_neut_ci'] = f'{pj["ci"][0]:.3f}–{pj["ci"][1]:.3f}'
# per-type summary table
tab = runs.groupby(['analysis', 'level', 'dispersion']).agg(designs=('draw', 'nunique'), estimable=('status', lambda s: int((s != 'not_estimable').sum())),
      auc_median=('auc_NeutIFN15', 'median'), auc_min=('auc_NeutIFN15', 'min'), auc_max=('auc_NeutIFN15', 'max'),
      abs_dev_median=('auc_NeutIFN15', lambda s: np.nanmedian(np.abs(s - 0.5))), targets_scored_min=('targets_scored', 'min'), targets_scored_max=('targets_scored', 'max')).reset_index()
tab.to_csv(O + 'open_group_type_summary.tsv', sep='\t', index=False)
json.dump(N, open(O + 'numbers.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(N, indent=1, ensure_ascii=False)); print(size.round(3).to_string()); print(cal.round(3).to_string())
