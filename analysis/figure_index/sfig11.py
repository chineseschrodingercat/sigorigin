"""Supplementary Figure 11. Lineage-resolved NeutIFN-15 and response in pretreatment melanoma."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, figure
from style import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr
r = pd.read_csv(data('clinical_and_mechanism_audit/melanoma/response_by_compartment.tsv'), sep='\t')
e = pd.read_csv(data('clinical_and_mechanism_audit/melanoma/equal_cell_sensitivity.tsv'), sep='\t').set_index('compartment')
p = pd.read_csv(data('clinical_and_mechanism_audit/melanoma/patient_compartment_scores.tsv'), sep='\t')
main = r[(r.assignment == 'author') & (r.design == 'matched') & (r.minimum_cells == 10)].set_index('compartment')
ids = [int(x) for x in main.loc['T/NK', 'patient_ids'].split('|')]
comp = ['All captured', 'Malignant', 'Myeloid', 'T/NK']; names = ['All cells', 'Malignant', 'Myeloid', 'T/NK']
fig = plt.figure(figsize=(W, 2.75))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.85, 1.0], left=0.075, right=0.985, top=0.86, bottom=0.2, wspace=0.5)
ax = fig.add_subplot(gs[0, 0]); tag(ax, 'a', x=-0.2, y=1.04)
for i, c in enumerate(comp):
    m = main.loc[c]
    ax.errorbar(i - 0.13, m.auc, yerr=[[m.auc - m.ci025], [m.ci975 - m.auc]], fmt='o', ms=4.5, color=TEAL, mec='white', mew=0.4, elinewidth=0.9, capsize=0)
    q = e.loc[c]
    ax.errorbar(i + 0.13, q.median_auc, yerr=[[q.median_auc - q.technical_q025], [q.technical_q975 - q.median_auc]], fmt='s', ms=4, mfc='white', color=RUST, elinewidth=0.9, capsize=0)
ax.axhline(0.5, color='#999', ls=':', lw=0.8)
ax.errorbar([], [], yerr=[], fmt='o', ms=4.5, color=TEAL, label='All captured cells (95% patient-bootstrap CI)')
ax.errorbar([], [], yerr=[], fmt='s', ms=4, mfc='white', color=RUST, label='Equal cell numbers (median, 2.5–97.5% of 200 draws)')
ax.set(xticks=range(4), xticklabels=names, ylim=(0.12, 1.04), yticks=[0.4, 0.6, 0.8, 1.0], ylabel='Response AUC', xlim=(-0.5, 3.5))
ax.legend(loc='lower left', fontsize=5.5, handletextpad=0.3, borderaxespad=0.2)
ax.set_title('NeutIFN-15 by compartment (17 patients)', loc='left')
t = p[(p.assignment == 'author') & (p.compartment == 'T/NK') & p.patient.isin(ids)]
rng = np.random.default_rng(5)
ax = fig.add_subplot(gs[0, 1]); tag(ax, 'b', x=-0.36, y=1.04)
for j, (resp, c, lab) in enumerate([(0, GREY, 'Nonresponders'), (1, TEAL, 'Responders')]):
    v = t[t.response == resp].n_cells.values
    ax.scatter(np.full(len(v), j) + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=c, edgecolor='white', lw=0.4, zorder=3)
    ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color='black', lw=1.2)
    ax.text(j + 0.3, np.median(v), f'{np.median(v):.0f}', va='center', fontsize=6)
    print(lab, 'n', len(v), 'median T/NK cells', np.median(v))
ax.set_yscale('log'); ax.set(xticks=[0, 1], xticklabels=['Non-\nresponders', 'Responders'], xlim=(-0.5, 1.7), ylabel='T/NK cells captured per patient')
ax.set_title('T/NK cell yield', loc='left')
ax = fig.add_subplot(gs[0, 2]); tag(ax, 'c', x=-0.3, y=1.04)
for resp, c, lab, mk in [(0, GREY, 'Nonresponders', 'o'), (1, TEAL, 'Responders', 's')]:
    z = t[t.response == resp]; ax.scatter(z.n_cells, z.score, s=18, color=c, marker=mk, edgecolor='white', lw=0.4, label=lab)
rho = spearmanr(t.n_cells, t.score)[0]
ax.text(0.05, 0.95, f'Spearman ρ = {rho:.3f}', transform=ax.transAxes, va='top', fontsize=6.3)
ax.set_xscale('log'); ax.set(xlabel='T/NK cells captured per patient', ylabel='T/NK NeutIFN-15 score')
ax.legend(loc='lower right', fontsize=5.8, handletextpad=0.2)
ax.set_title('Score follows yield', loc='left')
save(fig, figure('Supplementary_Figure_11'))
print(main[['n', 'n_R', 'n_NR', 'auc', 'ci025', 'ci975']].round(3).to_string()); print('rho', round(rho, 3), 'n', len(t))
