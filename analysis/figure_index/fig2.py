"""Figure 2. Group simulation reports the precision of group means."""
import sys, os, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, figure
from style import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
runs = pd.read_csv(data('open_group_simulation/open_group_runs.tsv'), sep='\t')
size = pd.read_csv(data('open_group_simulation/open_group_size_summary.tsv'), sep='\t')
con = pd.read_csv(data('CIBERSORTx_manual_20261130/03_LOCAL_ONLY/contrasts.tsv', 'open_group_simulation/inputs/contrasts.tsv', 'clinical_and_mechanism_audit/replay_inputs/open_group_simulation/inputs/contrasts.tsv'), sep='\t')
pj = json.load(open(data('open_group_simulation/open_patient_neutrophil.json')))
dobs = pd.read_csv(data('clinical_and_mechanism_audit/mechanism/dependence_observed.tsv'), sep='\t')
dperm = pd.read_csv(data('clinical_and_mechanism_audit/mechanism/dependence_permutation.tsv'), sep='\t')
def sel(level, disp, analysis):
    return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]
LRUST = '#D9A08F'
fig = plt.figure(figsize=(W, 8.25))
g1 = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.2, 0.85], left=0.245, right=0.985, top=0.965, bottom=0.735, wspace=0.38)
g2 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.63, bottom=0.41, wspace=0.52)
g3 = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], left=0.085, right=0.985, top=0.30, bottom=0.065, wspace=0.52)

# a: observed labels
ax = fig.add_subplot(g1[0, 0]); tag(ax, 'a', x=-0.9, y=1.03)
rows = [('Published (vendor Group mode)', 0.9681, None, 'black', 'D', 'white'),
        ('Simulated: neutrophil, estimate CV', sel('neutrophil', 'estimate', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 'o', RUST),
        ('Simulated: neutrophil, patient CV', sel('neutrophil', 'patient', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 'o', 'white'),
        ('Simulated: bulk, estimate CV', sel('bulk', 'estimate', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 's', RUST),
        ('Simulated: bulk, patient CV', sel('bulk', 'patient', 'observed').auc_NeutIFN15.iloc[0], None, RUST, 's', 'white'),
        ('Patient level: open neutrophil estimate', pj['auc'], pj['ci'], TEAL, 'o', 'white'),
        ('Patient level: measured whole tumor', 0.5774, (0.504, 0.652), TEAL, 'o', TEAL)]
for i, (lab, v, ci, c, mk, fc) in enumerate(rows[::-1]):
    if ci is not None: ax.plot(ci, [i, i], color=c, lw=1.1)
    ax.scatter(v, i, marker=mk, s=24, facecolor=fc, edgecolor=c, lw=1.0, zorder=3)
    ax.text(v + (0.05 if v < 0.85 else -0.05), i + 0.32, f'{v:.3f}', va='center', ha='left' if v < 0.85 else 'right', fontsize=5.6, color='#333')
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.axhspan(1.5, 5.5, color='#F6E3DC', alpha=0.45, lw=0, zorder=0)
ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(-0.03, 1.03), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel='AUC, observed labels')
ax.set_ylim(-0.6, len(rows) - 0.4); ax.tick_params(axis='y', labelsize=6.3)
ax.set_title('IMvigor210', loc='left')

# b: permutations
ax = fig.add_subplot(g1[0, 1]); tag(ax, 'b', x=-0.1, y=1.03)
pm = con[con.analysis == 'permutation'].fixed_bulk_auc.values
series = [('Measured patients', pm, con[con.analysis == 'observed'].fixed_bulk_auc.iloc[0], TEAL),
          ('Bulk, patient CV', sel('bulk', 'patient', 'permutation').auc_NeutIFN15.values, sel('bulk', 'patient', 'observed').auc_NeutIFN15.iloc[0], LRUST),
          ('Bulk, estimate CV', sel('bulk', 'estimate', 'permutation').auc_NeutIFN15.values, sel('bulk', 'estimate', 'observed').auc_NeutIFN15.iloc[0], RUST),
          ('Neutrophil, estimate CV', sel('neutrophil', 'estimate', 'permutation').auc_NeutIFN15.values, sel('neutrophil', 'estimate', 'observed').auc_NeutIFN15.iloc[0], PLUM)]
rng = np.random.default_rng(3)
def strips(ax, series, lab_x=0.0):
    for i, (lab, v, obs, c) in enumerate(series):
        y = len(series) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.5, color=c, alpha=0.75, lw=0)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec='black', lw=0.7))
        ax.plot([q2, q2], [y - 0.3, y + 0.3], color='black', lw=1.1)
        if obs is not None: ax.scatter(obs, y, marker='D', s=20, color='#D62728', edgecolor='white', lw=0.5, zorder=4)
        ax.text(lab_x, y + 0.36, lab, fontsize=6, color=c if c != LRUST else '#B5735F', va='bottom', fontweight='bold')
    ax.axvline(0.5, color='#999', ls=':', lw=0.8)
    ax.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1]); ax.spines['left'].set_visible(False)
    ax.set_ylim(-0.5, len(series) - 0.1)
strips(ax, series); ax.set_xlabel('AUC, 199 label permutations')
ax.set_title('  Random labels', loc='left')

# c: ECDF
ax = fig.add_subplot(g1[0, 2]); tag(ax, 'c', x=-0.32, y=1.03)
for (lab, v, obs, c), ls in zip(series, ['-', (0, (1, 1)), (0, (4, 1.5)), (0, (4, 1, 1, 1))]):
    d = np.sort(np.abs(np.asarray(v) - 0.5)); ax.step(d, np.arange(1, len(d) + 1) / len(d), where='post', color=c, lw=1.1, ls=ls)
ax.set(xlim=(0, 0.5), ylim=(0, 1.01), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1], xlabel='|AUC − 0.5|', ylabel='Cumulative fraction')
ax.set_title('Distance from 0.5', loc='left')

# d: cohort size
ax = fig.add_subplot(g2[0, 0]); tag(ax, 'd', x=-0.26, y=1.05)
ns = [25, 50, 100, 200, 298]
for lev, disp, c, lab, off, mk in [('measured', 'fixed', TEAL, 'Measured patients', -0.045, 'o'), ('bulk', 'patient', LRUST, 'Bulk, patient CV', 0.0, 's'), ('bulk', 'estimate', RUST, 'Bulk, estimate CV', 0.045, 'D')]:
    z = size[(size.level == lev) & (size.dispersion == disp)].set_index('n').reindex(ns)
    xs = np.array(ns) * np.exp(off * 2)
    ax.errorbar(xs, z.auc_median.values, yerr=[z.auc_median.values - z.auc_min.values, z.auc_max.values - z.auc_median.values], fmt=mk + '-', ms=3.3, lw=0.9, elinewidth=0.7, color=c, label=lab, capsize=0)
ax.axhline(0.5, color='#999', ls=':', lw=0.8)
ax.set_xscale('log'); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(0, 1.02), yticks=[0, 0.5, 1], xlabel='Patients', ylabel='AUC')
ax.minorticks_off(); ax.legend(loc='lower right', fontsize=5.6, handlelength=1.4, borderaxespad=0.2)
ax.set_title('Cohort size', loc='left')

# e: precision of the group estimate against the group difference
ax = fig.add_subplot(g2[0, 1]); tag(ax, 'e', x=-0.26, y=1.05)
z = size[(size.level == 'bulk') & (size.dispersion == 'estimate')].set_index('n').reindex(ns)
nR = np.array([6, 11, 23, 46, 68])
ax.plot(ns, np.sqrt(68 / nR), '--', color='#999', lw=0.8, label='1/√n scaling')
ax.plot(ns, z.cv_R_median.values / z.cv_R_median.loc[298], 'o-', color=RUST, ms=3.8, lw=0.9, label='CV of group estimate')
ax.plot(ns, z.diff_median.values / z.diff_median.loc[298], 's-', color=GREY, ms=3.4, mfc='white', lw=0.9, label='Group difference')
ax.set_xscale('log'); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], xlabel='Patients', ylabel='Relative to 298 patients', ylim=(0, 3.6), yticks=[0, 1, 2, 3])
ax.minorticks_off(); ax.legend(loc='upper right', fontsize=5.6, handlelength=1.6, borderaxespad=0.2)
ax.set_title('Precision, not effect size', loc='left')

# f: label sets with a known patient-level AUC
ax = fig.add_subplot(g2[0, 2]); tag(ax, 'f', x=-0.26, y=1.05)
for disp, fc, off in [('estimate', RUST, -0.008), ('patient', 'white', 0.008)]:
    q = sel('bulk', disp, 'assigned_bulk_AUC')
    for t in [0.55, 0.65, 0.75]:
        v = q[np.isclose(q.target_auc, t)].auc_NeutIFN15.values
        ax.scatter(np.full(len(v), t + off) + rng.uniform(-0.004, 0.004, len(v)), v, s=7, facecolor=fc, edgecolor=RUST, lw=0.6, alpha=0.85)
        ax.plot([t + off - 0.012, t + off + 0.012], [np.median(v)] * 2, color='black', lw=1.0)
    ob = sel('bulk', disp, 'observed').auc_NeutIFN15.iloc[0]
    ax.scatter(0.577 + off, ob, marker='D', s=14, facecolor=fc, edgecolor='#D62728', lw=0.9, zorder=4)
ax.scatter([], [], s=7, facecolor=RUST, edgecolor=RUST, label='Bulk, estimate CV'); ax.scatter([], [], s=7, facecolor='white', edgecolor=RUST, label='Bulk, patient CV')
ax.scatter([], [], marker='D', s=14, facecolor='white', edgecolor='#D62728', lw=0.9, label='Observed labels')
ax.plot([0.5, 1], [0.5, 1], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0.5, 0.8), ylim=(0.4, 1.02), xticks=[0.55, 0.65, 0.75], yticks=[0.5, 0.75, 1.0], xlabel='Known patient-level AUC', ylabel='Simulated AUC')
ax.legend(loc='lower right', fontsize=5.6, handlelength=0.8, borderaxespad=0.2)
ax.set_title('Known patient-level AUC', loc='left')

# g: simulated AUC against the Welch statistic, with the Gaussian prediction
ax = fig.add_subplot(g3[0, 0]); tag(ax, 'g', x=-0.26, y=1.05)
q = runs[(runs.level == 'bulk') & (runs.dispersion == 'estimate')]
cols = {'permutation': '#B9C1C4', 'size_scan': BLUE, 'assigned_bulk_AUC': GOLD, 'observed': '#D62728'}
labs = {'permutation': 'Permutation', 'size_scan': 'Subsample', 'assigned_bulk_AUC': 'Known AUC', 'observed': 'Observed'}
mks = {'permutation': 'o', 'size_scan': '^', 'assigned_bulk_AUC': 's', 'observed': 'D'}
zz = np.linspace(-4, 9, 400); ax.plot(zz, norm.cdf(zz), color='black', lw=0.9, zorder=1, label='Φ(z)')
for an in ['permutation', 'size_scan', 'assigned_bulk_AUC', 'observed']:
    w = q[q.analysis == an]
    ax.scatter(w.z_fixed, w.auc_NeutIFN15, s=8 if an != 'observed' else 20, color=cols[an], marker=mks[an], lw=0, label=labs[an], zorder=4 if an == 'observed' else 2)
ax.axhline(0.5, color='#999', ls=':', lw=0.8); ax.axvline(0, color='#999', ls=':', lw=0.8)
rho = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy='omit')[0]
ax.text(0.97, 0.56, f'Spearman ρ = {rho:.2f}', transform=ax.transAxes, va='top', ha='right', fontsize=6)
ax.set(xlim=(-4, 9), ylim=(-0.02, 1.02), yticks=[0, 0.5, 1], xticks=[-4, 0, 4, 8], xlabel='Welch z of measured group means', ylabel='Simulated AUC (bulk, estimate CV)')
ax.legend(loc='lower right', fontsize=5.5, handlelength=1.0, borderaxespad=0.1, markerscale=0.9)
ax.set_title('Simulated AUC tracks z', loc='left')

# h: restoring dependence between genes, observed labels, 32 seeds
ax = fig.add_subplot(g3[0, 1]); tag(ax, 'h', x=-0.26, y=1.05)
pos = 0; ticks = []
for disp, c, name in [('patient', LRUST, 'Patient CV'), ('estimate', RUST, 'Estimate CV')]:
    for arm, fc in [('independent', c), ('all_gene_rank', 'white')]:
        v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values
        ax.scatter(np.full(len(v), pos) + rng.uniform(-0.16, 0.16, len(v)), v, s=8, facecolor=fc, edgecolor=c, lw=0.7, zorder=3)
        ax.plot([pos - 0.27, pos + 0.27], [np.median(v)] * 2, color='black', lw=1.1, zorder=4)
        ax.text(pos + 0.33, np.median(v) + (0.03 if arm == 'all_gene_rank' and disp == 'patient' else 0), f'{np.median(v):.3f}', ha='left', va='center', fontsize=5.6)
        ticks.append((pos, 'Indep.' if arm == 'independent' else 'Retained')); pos += 1
    pos += 0.45
ax.axhline(0.577, color=TEAL, lw=0.9, ls='--'); ax.text(4.2, 0.555, 'Measured patients, 0.577', color=TEAL, fontsize=5.6, ha='right', va='top')
ax.set(xticks=[t for t, _ in ticks], ylim=(0.4, 1.02), yticks=[0.5, 0.75, 1.0], ylabel='Simulated AUC, observed labels', xlim=(-0.55, 4.3))
ax.set_xticklabels([l for _, l in ticks], fontsize=6)
ax.text(0.5, 1.035, 'Patient CV', ha='center', fontsize=6, color='#B5735F', fontweight='bold'); ax.text(2.95, 1.035, 'Estimate CV', ha='center', fontsize=6, color=RUST, fontweight='bold')
ax.set_xlabel('Dependence between genes')
ax.set_title('Gene dependence', loc='left', pad=11)

# i: the permutation null with dependence retained
ax = fig.add_subplot(g3[0, 2]); tag(ax, 'i', x=-0.1, y=1.05)
def pv(disp, arm): return dperm[(dperm.dispersion == disp) & (dperm.arm == arm)].auc.values
ser = [('Estimate CV, independent genes', pv('estimate', 'independent'), None, RUST),
       ('Estimate CV, dependence retained', pv('estimate', 'all_gene_rank'), None, '#8A3F2B'),
       ('Patient CV, independent genes', pv('patient', 'independent'), None, LRUST),
       ('Patient CV, dependence retained', pv('patient', 'all_gene_rank'), None, '#B5735F'),
       ('Measured patients', pm, None, TEAL)]
strips(ax, ser); ax.set_xlabel('AUC, 199 label permutations')
ax.set_title('  Null, dependence retained', loc='left')
save(fig, figure('Figure_2'))
for disp in ['patient', 'estimate']:
    for arm in ['independent', 'all_gene_rank']:
        v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values; w = pv(disp, arm)
        print(disp, arm, 'obs median', round(np.median(v), 3), 'n', len(v), '| perm n', len(w), 'outside[0.1,0.9]', int(((w < 0.1) | (w > 0.9)).sum()), 'median|d|', round(np.median(np.abs(w - 0.5)), 3))
print('rho', round(rho, 3), 'arms', sorted(dperm.arm.unique()), sorted(dperm.dispersion.unique()))
