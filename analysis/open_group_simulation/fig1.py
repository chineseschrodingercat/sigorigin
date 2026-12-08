import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from style import *
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, roc_auc_score
from paths import FIG_SOURCE, FIGURES
S = str(FIG_SOURCE) + '/'
pv = pd.read_csv(S + 'clinical_reanalysis/published_vs_measured.tsv', sep='\t')
ps = pd.read_csv(S + 'clinical_reanalysis/patient_scores.tsv', sep='\t')
cor = pd.read_csv(S + 'IMvigor_correlations.tsv', sep='\t').set_index('comparator')

fig = plt.figure(figsize=(7.2, 7.3))
ga = fig.add_gridspec(1, 1, left=0.03, right=0.985, top=0.985, bottom=0.735)
gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1.0], left=0.165, right=0.975, top=0.675, bottom=0.075, hspace=0.62, wspace=0.62)

# a: schematic of the two estimands
ax = fig.add_subplot(ga[0, 0]); ax.set_xlim(-2, 100); ax.set_ylim(0, 36.5); ax.axis('off'); tag(ax, 'a', x=0.0, y=0.93)
def box(x, y, w, h, text, fc, ec='none', tc='black', bold=False, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc, fontweight='bold' if bold else 'normal', linespacing=1.15)
def arrow(x0, y0, x1, y1, c='#3B3B3B'):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.9, color=c, shrinkA=0, shrinkB=0))
ax.text(3, 34.6, 'Published response-group estimate', fontsize=7.5, fontweight='bold', color=RUST)
ax.text(3, 15.4, 'Patient-level estimate', fontsize=7.5, fontweight='bold', color=TEAL)
yt, yb, h = 20.5, 3.0, 9.0
lt, lb = '#F6E3DC', '#DDEFEC'
box(0.5, yt, 13, h, '298 pretreatment\ntumors', '#EEF1F2')
box(18, yt + 4.9, 15, 4.1, 'Responders (68)', lt)
box(18, yt, 15, 4.1, 'Nonresponders (230)', lt)
box(37.5, yt, 17, h, 'Group mode: one\nneutrophil profile and\nper-gene CV per group', lt)
box(59, yt, 15, h, 'Simulate profiles\nfrom each group\'s\nparameters', lt)
box(78.5, yt, 21, h, 'AUC over simulated\nprofiles: 0.968\n(scored unit: profile)', RUST, tc='white', bold=True)
arrow(13.9, yt + h / 2, 17.6, yt + 6.9); arrow(13.9, yt + h / 2, 17.6, yt + 2.0)
arrow(33.4, yt + h / 2, 37.1, yt + h / 2); arrow(54.9, yt + h / 2, 58.6, yt + h / 2); arrow(74.4, yt + h / 2, 78.1, yt + h / 2)
ax.text(25.5, yt + h + 1.0, 'outcome enters here', ha='center', fontsize=6, color=RUST, style='italic')
box(0.5, yb, 13, h, '298 pretreatment\ntumors', '#EEF1F2')
box(18, yb, 15, h, 'Score each tumor\n(GSVA, outcome\nhidden)', lb)
box(37.5, yb, 17, h, 'One NeutIFN-15\nscore per patient', lb)
box(59, yb, 15, h, 'Join observed\nresponse', lb)
box(78.5, yb, 21, h, 'AUC over patients:\n0.577\n(scored unit: patient)', TEAL, tc='white', bold=True)
for x0, x1 in [(13.9, 17.6), (33.4, 37.1), (54.9, 58.6), (74.4, 78.1)]:
    arrow(x0, yb + h / 2, x1, yb + h / 2)
ax.text(66.5, yb + h + 1.2, 'outcome enters here', ha='center', fontsize=6, color=TEAL, style='italic')

# b: published vs measured across pretreatment cohorts
ax = fig.add_subplot(gs[0, :2]); tag(ax, 'b', x=-0.27, y=1.02)
pre = pv[pv.timepoint.eq('PRE')].copy()
pre['label'] = pre.study.replace({'Mariathasan': 'IMvigor210'}) + ' (' + pre.cancer + ')'
pre = pre.sort_values(['measured_Neut_IFN15'], na_position='first')
y = np.arange(len(pre))
for i, (_, r) in enumerate(pre.iterrows()):
    if np.isfinite(r.measured_Neut_IFN15):
        ax.plot([r.measured_Neut_IFN15, r.published_Neut_IFN15], [i, i], color='#C9CFD1', lw=1.4, zorder=1)
        ax.errorbar(r.measured_Neut_IFN15, i, xerr=[[r.measured_Neut_IFN15 - r.ci_low_Neut_IFN15], [r.ci_high_Neut_IFN15 - r.measured_Neut_IFN15]],
                    fmt='o', ms=4.2, color=TEAL, mec='white', mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
        ax.text(1.115, i, f'{int(r.n_patients)}', va='center', ha='right', fontsize=6.2, color='#555')
    else:
        ax.text(r.published_Neut_IFN15 + 0.025, i, 'controlled access', va='center', fontsize=6.2, color='#777', style='italic')
    ax.scatter(r.published_Neut_IFN15, i, marker='D', s=17, facecolor='white', edgecolor='black', lw=0.9, zorder=4)
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.set(yticks=y, yticklabels=pre.label, xlim=(0.2, 1.12), xticks=[0.2, 0.4, 0.6, 0.8, 1.0], xlabel='NeutIFN-15 AUC (responder vs nonresponder)')
ax.set_ylim(-0.7, len(pre) - 0.3)
ax.text(1.115, len(pre) - 0.15, 'Patients', ha='right', va='bottom', fontsize=6.2, color='#555')
ax.set_title('Pretreatment cohorts of the original study', loc='left')
ax.scatter([], [], marker='D', s=17, facecolor='white', edgecolor='black', label='Published (response-group simulation)')
ax.errorbar([], [], xerr=[], fmt='o', ms=4.2, color=TEAL, label='Measured tumors (95% CI)')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=6.4, handletextpad=0.4, columnspacing=1.5)

# c: ROC in IMvigor210
ax = fig.add_subplot(gs[0, 2]); tag(ax, 'c', x=-0.30, y=1.02)
m = ps[ps.study.eq('Mariathasan')]
for col, c, lab, pub in [('Neut_IFN15', TEAL, 'NeutIFN-15', 0.9681), ('IFNg_6', BLUE, 'IFN-γ-6', 0.5011)]:
    fpr, tpr, _ = roc_curve(m.response_class, m[col]); a = roc_auc_score(m.response_class, m[col])
    ax.plot(fpr, tpr, color=c, lw=1.2, label=f'{lab}  {a:.3f}  ({pub:.3f})')
ax.plot([0, 1], [0, 1], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel='False-positive rate', ylabel='True-positive rate', aspect='equal')
ax.set_title('IMvigor210, 68 R / 230 NR', loc='left')
ax.legend(loc='lower right', fontsize=5.8, title='Measured (published)', title_fontsize=5.8, handlelength=1.2)

# d: correlations
ax = fig.add_subplot(gs[1, 0]); tag(ax, 'd', x=-0.85, y=1.04)
rows = [('ISG_RS', 'ISG.RS (38 genes)'), ('ISG_RS_disjoint', 'ISG.RS, shared\ngenes removed'), ('IFNG_GS_disjoint', 'IFNG.GS, shared\ngenes removed'), ('NeuAbundance', 'Neutrophil\nabundance')]
for i, (k, lab) in enumerate(rows[::-1]):
    r = cor.loc[k]
    ax.errorbar(r.rho_or_difference, i, xerr=[[r.rho_or_difference - r.low], [r.high - r.rho_or_difference]], fmt='o', ms=4, color=BLUE, elinewidth=0.9)
ax.set(yticks=range(len(rows)), yticklabels=[l for _, l in rows[::-1]], xlim=(0, 1), xticks=[0, .5, 1], xlabel='Spearman ρ with NeutIFN-15')
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_title('IMvigor210 correlates', loc='left')

# e: IFN-gamma-6 comparator, published vs measured (all pretreatment cohorts)
ax = fig.add_subplot(gs[1, 1]); tag(ax, 'e', x=-0.30, y=1.04)
q = pre[np.isfinite(pre.measured_Neut_IFN15)]
ax.scatter(q.published_Neut_IFN15, q.measured_Neut_IFN15, s=18, color=TEAL, edgecolor='white', lw=0.4, label='NeutIFN-15', zorder=3)
ax.scatter(q.published_IFNg_6, q.measured_IFNg_6, s=18, color=BLUE, marker='s', edgecolor='white', lw=0.4, label='IFN-γ-6', zorder=3)
ax.plot([0.3, 1.02], [0.3, 1.02], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0.3, 1.02), ylim=(0.3, 1.02), xticks=[0.4, 0.7, 1.0], yticks=[0.4, 0.7, 1.0], xlabel='Published AUC', ylabel='Measured AUC', aspect='equal')
ax.legend(loc='upper left', fontsize=6, handletextpad=0.2)
ax.set_title('Published vs measured', loc='left')

# f: paired difference distribution
ax = fig.add_subplot(gs[1, 2]); tag(ax, 'f', x=-0.30, y=1.04)
dN = (q.measured_Neut_IFN15 - q.published_Neut_IFN15).values; dG = (q.measured_IFNg_6 - q.published_IFNg_6).values
for j, (d, c) in enumerate([(dN, TEAL), (dG, BLUE)]):
    jit = np.linspace(-0.12, 0.12, len(d))
    ax.scatter(np.full(len(d), j) + jit, d, s=14, color=c, edgecolor='white', lw=0.4, zorder=3)
    ax.plot([j - 0.22, j + 0.22], [np.median(d)] * 2, color='black', lw=1.4)
ax.axhline(0, color='#999', ls=':', lw=0.8)
ax.set(xticks=[0, 1], xticklabels=['NeutIFN-15', 'IFN-γ-6'], xlim=(-0.5, 1.5), ylim=(-0.6, 0.4), ylabel='Measured − published AUC')
ax.set_title('Per-cohort difference', loc='left')
save(fig, str(FIGURES / 'Figure_1'))
print('NeutIFN diffs', np.round(np.sort(dN), 3), 'median', np.median(dN)); print('IFNg diffs', np.round(np.sort(dG), 3), 'median', np.median(dG))
