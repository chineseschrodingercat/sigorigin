import sys, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from style import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from paths import INPUTS, OUT, FIGURES
O = str(OUT) + '/'
runs = pd.read_csv(O + 'open_group_runs.tsv', sep='\t')
size = pd.read_csv(O + 'open_group_size_summary.tsv', sep='\t')
N = json.load(open(O + 'numbers.json'))
B = str(INPUTS) + '/'
con = pd.read_csv(B + 'contrasts.tsv', sep='\t')
pj = json.load(open(O + 'open_patient_neutrophil.json'))
def sel(level, disp, analysis):
    return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]
fig = plt.figure(figsize=(7.2, 6.3))
g1 = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.2, 0.85], left=0.235, right=0.985, top=0.95, bottom=0.6, wspace=0.38)
g2 = fig.add_gridspec(1, 4, left=0.075, right=0.975, top=0.44, bottom=0.1, wspace=0.6)
# a
ax = fig.add_subplot(g1[0, 0]); tag(ax, 'a', x=-0.86, y=1.03)
meas = (0.5771, 0.504, 0.652)
rows = [('Published (vendor Group mode)', 0.9681, None, 'black', 'D', 'white'),
        ('Simulated: neutrophil, estimate CV', sel('neutrophil', 'estimate', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 'o', RUST),
        ('Simulated: neutrophil, patient CV', sel('neutrophil', 'patient', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 'o', 'white'),
        ('Simulated: bulk, estimate CV', sel('bulk', 'estimate', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 's', RUST),
        ('Simulated: bulk, patient CV', sel('bulk', 'patient', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 's', 'white'),
        ('Patient level: open neutrophil estimate', pj['auc'], pj['ci'], TEAL, 'o', 'white'),
        ('Patient level: measured whole tumor', 0.5774, (0.504, 0.652), TEAL, 'o', TEAL)]
for i, (lab, v, ci, c, mk, fc) in enumerate(rows[::-1]):
    if ci is not None:
        ax.plot(ci, [i, i], color=c, lw=1.1)
    ax.scatter(v, i, marker=mk, s=26, facecolor=fc, edgecolor=c, lw=1.0, zorder=3)
    ax.text(v + (0.05 if v < 0.85 else -0.05), i + 0.32, f'{v:.3f}', va='center', ha='left' if v < 0.85 else 'right', fontsize=5.8, color='#333')
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.axhspan(1.5, 5.5, color='#F6E3DC', alpha=0.45, lw=0, zorder=0)
ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(-0.03, 1.03), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel='AUC, observed labels')
ax.set_ylim(-0.6, len(rows) - 0.4); ax.tick_params(axis='y', labelsize=6.6)
ax.set_title('IMvigor210, 68 R / 230 NR', loc='left')
# b permutation strips
ax = fig.add_subplot(g1[0, 1]); tag(ax, 'b', x=-0.1, y=1.03)
pm = con[con.analysis == 'permutation'].fixed_bulk_auc.values
series = [('Measured', pm, con[con.analysis == 'observed'].fixed_bulk_auc.iloc[0], TEAL),
          ('Bulk, patient CV', sel('bulk', 'patient', 'permutation').auc_NeutIFN15.values, sel('bulk', 'patient', 'observed').auc_NeutIFN15.iloc[0], '#D9A08F'),
          ('Bulk, estimate CV', sel('bulk', 'estimate', 'permutation').auc_NeutIFN15.values, sel('bulk', 'estimate', 'observed').auc_NeutIFN15.iloc[0], RUST),
          ('Neutrophil, est. CV', sel('neutrophil', 'estimate', 'permutation').auc_NeutIFN15.values, sel('neutrophil', 'estimate', 'observed').auc_NeutIFN15.iloc[0], PLUM)]
rng = np.random.default_rng(3)
for i, (lab, v, obs, c) in enumerate(series):
    y = len(series) - 1 - i
    ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.5, color=c, alpha=0.75, lw=0)
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    ax.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec='black', lw=0.7))
    ax.plot([q2, q2], [y - 0.3, y + 0.3], color='black', lw=1.1)
    ax.scatter(obs, y, marker='D', s=22, color='#D62728', edgecolor='white', lw=0.5, zorder=4)
    ax.text(0.0, y + 0.36, lab, fontsize=6.2, color=c if c != '#D9A08F' else '#B5735F', va='bottom', fontweight='bold')
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1], xlabel='AUC, 199 permutations')
ax.spines['left'].set_visible(False)
ax.set_ylim(-0.5, len(series) - 0.1)
ax.set_title('  Random labels', loc='left')
# c ECDF
ax = fig.add_subplot(g1[0, 2]); tag(ax, 'c', x=-0.3, y=1.03)
for lab, v, obs, c in series:
    d = np.sort(np.abs(np.asarray(v) - 0.5)); ax.step(d, np.arange(1, len(d) + 1) / len(d), where='post', color=c, lw=1.1, label=lab)
ax.set(xlim=(0, 0.5), ylim=(0, 1.01), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1], xlabel='|AUC − 0.5|', ylabel='Cumulative fraction')
ax.set_title('Distance from 0.5', loc='left')
# d size sweep
ax = fig.add_subplot(g2[0, 0]); tag(ax, 'd', x=-0.42, y=1.04)
ns = [25, 50, 100, 200, 298]
for k, (lev, disp, c, lab, off) in enumerate([('measured', 'fixed', TEAL, 'Measured', -0.045), ('bulk', 'patient', '#D9A08F', 'Bulk, patient CV', 0.0), ('bulk', 'estimate', RUST, 'Bulk, est. CV', 0.045)]):
    z = size[(size.level == lev) & (size.dispersion == disp)].set_index('n').reindex(ns)
    xs = np.array(ns) * np.exp(off * 2)
    ok = np.isfinite(z.auc_median.values)
    ax.errorbar(xs[ok], z.auc_median.values[ok], yerr=[z.auc_median.values[ok] - z.auc_min.values[ok], z.auc_max.values[ok] - z.auc_median.values[ok]], fmt='o-', ms=3.5, lw=0.9, elinewidth=0.7, color=c, label=lab, capsize=0)
    if (~ok).any():
        for x in xs[~ok]: ax.text(x, 0.06, 'n.e.', ha='center', fontsize=5.6, color=c)
ax.axhline(0.5, color='#999', ls=':', lw=0.8)
ax.set_xscale('log'); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(0, 1.02), yticks=[0, 0.5, 1], xlabel='Patients', ylabel='AUC')
ax.minorticks_off(); ax.tick_params(axis='x', labelsize=6)
ax.legend(loc='lower right', fontsize=5.6, handlelength=1.0, borderaxespad=0.2)
ax.set_ylim(0, 1.02)
ax.set_title('Cohort size', loc='left')
# e CV vs n, relative to full cohort
ax = fig.add_subplot(g2[0, 1]); tag(ax, 'e', x=-0.42, y=1.04)
z = size[(size.level == 'bulk') & (size.dispersion == 'estimate')].set_index('n').reindex(ns)
nR = np.array([6, 11, 23, 46, 68])
ax.plot(ns, np.sqrt(68 / nR), '--', color='#999', lw=0.8, label='1/√n scaling')
ax.plot(ns, z.cv_R_median.values / z.cv_R_median.loc[298], 'o-', color=RUST, ms=4, lw=0.9, label='CV of group estimate')
ax.plot(ns, z.diff_median.values / z.diff_median.loc[298], 's-', color=GREY, ms=3.6, mfc='white', lw=0.9, label='Group difference')
ax.set_xscale('log'); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], xlabel='Patients', ylabel='Relative to 298 patients', ylim=(0, 3.6), yticks=[0, 1, 2, 3])
ax.minorticks_off(); ax.tick_params(axis='x', labelsize=6)
ax.legend(loc='upper right', fontsize=5.6, handlelength=1.2, borderaxespad=0.2)
ax.set_title('Precision, not effect', loc='left')
# f calibration
ax = fig.add_subplot(g2[0, 2]); tag(ax, 'f', x=-0.42, y=1.04)
for disp, fc, mk, lab, off in [('estimate', RUST, 'o', 'Bulk, est. CV', -0.008), ('patient', 'white', 'o', 'Bulk, patient CV', 0.008)]:
    q = sel('bulk', disp, 'assigned_bulk_AUC')
    for t in [0.55, 0.65, 0.75]:
        v = q[np.isclose(q.target_auc, t)].auc_NeutIFN15.values
        ax.scatter(np.full(len(v), t + off) + rng.uniform(-0.004, 0.004, len(v)), v, s=7, facecolor=fc, edgecolor=RUST, lw=0.6, alpha=0.85)
        ax.plot([t + off - 0.012, t + off + 0.012], [np.median(v)] * 2, color='black', lw=1.0)
    ob = sel('bulk', disp, 'observed').auc_NeutIFN15.iloc[0]
    ax.scatter(0.577 + off, ob, marker='D', s=14, facecolor=fc if disp == 'estimate' else 'white', edgecolor='#D62728', lw=0.9, zorder=4)
ax.scatter([], [], s=7, facecolor=RUST, edgecolor=RUST, label='Bulk, est. CV'); ax.scatter([], [], s=7, facecolor='white', edgecolor=RUST, label='Bulk, patient CV')
ax.plot([0.5, 1], [0.5, 1], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0.5, 0.8), ylim=(0.4, 1.02), xticks=[0.55, 0.65, 0.75], yticks=[0.5, 0.75, 1.0], xlabel='Known patient-level AUC', ylabel='Simulated AUC')
ax.legend(loc='lower right', fontsize=5.6, handlelength=0.8, borderaxespad=0.2)
ax.set_title('Known AUC', loc='left')
# g z vs AUC
ax = fig.add_subplot(g2[0, 3]); tag(ax, 'g', x=-0.42, y=1.04)
q = runs[(runs.level == 'bulk') & (runs.dispersion == 'estimate')]
cols = {'permutation': '#B9C1C4', 'size_scan': BLUE, 'assigned_bulk_AUC': GOLD, 'observed': '#D62728'}
labs = {'permutation': 'Permutation', 'size_scan': 'Subsample', 'assigned_bulk_AUC': 'Known AUC', 'observed': 'Observed'}
for an in ['permutation', 'size_scan', 'assigned_bulk_AUC', 'observed']:
    w = q[q.analysis == an]
    ax.scatter(w.z_fixed, w.auc_NeutIFN15, s=9 if an != 'observed' else 22, color=cols[an], marker='D' if an == 'observed' else 'o', lw=0, label=labs[an], zorder=3 if an == 'observed' else 2)
ax.axhline(0.5, color='#999', ls=':', lw=0.8); ax.axvline(0, color='#999', ls=':', lw=0.8)
rho = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy='omit')[0]
ax.text(0.3, 0.62, f'Spearman ρ = {rho:.2f}', transform=ax.transAxes, va='top', fontsize=6.3)
ax.set(ylim=(-0.02, 1.02), yticks=[0, 0.5, 1], xlabel='Standardized difference of\nmeasured group means', ylabel='Simulated AUC (bulk, est. CV)')
ax.legend(loc='lower right', fontsize=5.3, handlelength=0.6, borderaxespad=0.1, markerscale=0.8)
ax.set_title('What it tracks', loc='left')
save(fig, str(FIGURES / 'Figure_2'))
