import sys, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from style import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from paths import INPUTS, OUT, FIGURES
O = str(OUT) + '/'
B = str(INPUTS) + '/'
runs = pd.read_csv(O + 'open_group_runs.tsv', sep='\t'); size = pd.read_csv(O + 'open_group_size_summary.tsv', sep='\t')
f11 = pd.read_csv(O + 'IM210_parent11_fractions_open.tsv', sep='\t', index_col=0)
des = pd.read_csv(B + 'design_membership.tsv', sep='\t'); fx = pd.read_csv(B + 'fixed_bulk_scores.tsv', sep='\t').set_index('blind')
pn = pd.read_csv(O + 'IM210_open_patient_neutrophil_scores.tsv', sep='\t', index_col=0)
def sel(level, disp, analysis):
    return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]
fig = plt.figure(figsize=(7.2, 5.2))
g1 = fig.add_gridspec(1, 3, width_ratios=[1.4, 0.9, 1.1], left=0.08, right=0.985, top=0.94, bottom=0.6, wspace=0.5)
g2 = fig.add_gridspec(1, 2, left=0.08, right=0.985, top=0.43, bottom=0.1, wspace=0.35)
ax = fig.add_subplot(g1[0, 0]); tag(ax, 'a', x=-0.17, y=1.03)
order = f11.median().sort_values(ascending=False).index
data = [100 * f11[c].values for c in order]
bp = ax.boxplot(data, vert=True, widths=0.6, whis=(2.5, 97.5), showfliers=False, patch_artist=True, medianprops=dict(color='black', lw=1))
for p, c in zip(bp['boxes'], order): p.set(facecolor=TEAL if c == 'Neutrophils' else '#DDE3E5', edgecolor='#555', lw=0.7)
ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([c.replace('Monocytes/macrophages', 'Mono/mac').replace(' cells', '').replace('gd T', 'γδ T') for c in order], rotation=45, ha='right', fontsize=6)
ax.set(ylabel='Fraction (%)'); ax.set_title('LM22-derived fractions, 298 tumors', loc='left')
ax = fig.add_subplot(g1[0, 1]); tag(ax, 'b', x=-0.32, y=1.03)
q = runs[(runs.level == 'neutrophil') & (runs.dispersion == 'estimate') & runs.analysis.isin(['permutation'])]
jit = np.random.default_rng(1).uniform(-0.25, 0.25, (len(q), 2))
ax.scatter(np.zeros(len(q)) + jit[:, 0], q.targets_positive_R + jit[:, 1] * 0.6, s=4, color=RUST, alpha=0.6, lw=0)
ax.scatter(np.ones(len(q)) + jit[:, 0], q.targets_positive_NR + jit[:, 1] * 0.6, s=4, color=BLUE, alpha=0.6, lw=0)
o = sel('neutrophil', 'estimate', 'observed').iloc[0]
ax.scatter([0, 1], [o.targets_positive_R, o.targets_positive_NR], marker='D', s=20, color='#D62728', zorder=3)
ax.set(xticks=[0, 1], xticklabels=['Responder\ngroup', 'Nonresponder\ngroup'], xlim=(-0.6, 1.6), ylim=(-0.5, 15.5), yticks=[0, 5, 10, 15], ylabel='Targets with nonzero estimate')
ax.set_title('Neutrophil estimates', loc='left')
ax = fig.add_subplot(g1[0, 2]); tag(ax, 'c', x=-0.25, y=1.03)
fixed_ifng = []
for d, g in des[des.draw.str.startswith('permutation')].groupby('draw'):
    fixed_ifng.append(roc_auc_score(g.label, fx.loc[g.blind, 'IFNg6']))
series = [('Measured', np.array(fixed_ifng), roc_auc_score(des[des.draw == 'observed'].label, fx.loc[des[des.draw == 'observed'].blind, 'IFNg6']), TEAL),
          ('Bulk, patient CV', sel('bulk', 'patient', 'permutation').auc_IFNg6.values, sel('bulk', 'patient', 'observed').auc_IFNg6.iloc[0], '#D9A08F'),
          ('Bulk, estimate CV', sel('bulk', 'estimate', 'permutation').auc_IFNg6.values, sel('bulk', 'estimate', 'observed').auc_IFNg6.iloc[0], RUST)]
rng = np.random.default_rng(5)
for i, (lab, v, obs, c) in enumerate(series):
    y = len(series) - 1 - i
    ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.5, color=c, alpha=0.75, lw=0)
    q1, q2, q3 = np.percentile(v, [25, 50, 75])
    ax.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec='black', lw=0.7)); ax.plot([q2, q2], [y - 0.3, y + 0.3], color='black', lw=1.1)
    ax.scatter(obs, y + 0.42, marker='D', s=16, color='#D62728', zorder=4, lw=0)
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.set(yticks=range(3), yticklabels=[s[0] for s in series][::-1], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1], xlabel='IFN-γ-6 AUC, 199 permutations'); ax.tick_params(axis='y', labelsize=6.3)
ax.set_title('Comparator signature', loc='left')
ax = fig.add_subplot(g2[0, 0]); tag(ax, 'd', x=-0.12, y=1.03)
y = pn.response.values == 1
ax.scatter(pn.bulk_NeutIFN15[~y], pn.NeutIFN15[~y], s=7, color='#B9C1C4', lw=0, label='Nonresponder (230)')
ax.scatter(pn.bulk_NeutIFN15[y], pn.NeutIFN15[y], s=9, color=TEAL, lw=0, label='Responder (68)')
ax.text(0.03, 0.97, f'ρ = {spearmanr(pn.bulk_NeutIFN15, pn.NeutIFN15)[0]:.2f}\nAUC whole tumor {roc_auc_score(y, pn.bulk_NeutIFN15):.3f}\nAUC neutrophil estimate {roc_auc_score(y, pn.NeutIFN15):.3f}', transform=ax.transAxes, va='top', fontsize=6.3)
ax.set(xlabel='Whole-tumor NeutIFN-15 (GSVA)', ylabel='Open neutrophil NeutIFN-15 (GSVA)')
ax.legend(loc='lower right', fontsize=6, markerscale=1.5)
ax.set_title('Outcome-blind patient-level neutrophil estimate', loc='left')
ax = fig.add_subplot(g2[0, 1]); tag(ax, 'e', x=-0.12, y=1.03)
ns = [25, 50, 100, 200, 298]
for lev, disp, c, mk, lab, off in [('measured', 'fixed', TEAL, 'o', 'Measured', -0.06), ('bulk', 'patient', '#D9A08F', 's', 'Bulk, patient CV', -0.02), ('neutrophil', 'estimate', PLUM, 'o', 'Neutrophil, estimate CV', 0.02), ('neutrophil', 'patient', PLUM, 's', 'Neutrophil, patient CV', 0.06)]:
    z = size[(size.level == lev) & (size.dispersion == disp)].set_index('n').reindex(ns)
    xs = np.array(ns) * np.exp(off * 2); ok = np.isfinite(z.auc_median.values)
    ax.errorbar(xs[ok], z.auc_median.values[ok], yerr=[z.auc_median.values[ok] - z.auc_min.values[ok], z.auc_max.values[ok] - z.auc_median.values[ok]], fmt=mk + '-', ms=3.5, lw=0.9, elinewidth=0.7, color=c, mfc=c if mk == 'o' else 'white', label=lab)
ax.axhline(0.5, color='#999', ls=':', lw=0.8)
ax.set_xscale('log'); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(-0.03, 1.3), yticks=[0, 0.5, 1], xlabel='Patients', ylabel='AUC'); ax.minorticks_off()
ax.legend(loc='upper center', fontsize=5.8, ncol=2, handlelength=1.2, borderaxespad=0.1)
ax.set_title('Cohort size, other branches', loc='left')
save(fig, str(FIGURES / 'Supplementary_Figure_8'))
