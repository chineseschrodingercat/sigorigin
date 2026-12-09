"""Figure 1. Published response-group estimates and measured patient-level discrimination."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, figure
from style import *
import numpy as np, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
pv = pd.read_csv(data('figure_source/clinical_reanalysis/published_vs_measured.tsv', 'clinical_reanalysis/published_vs_measured.tsv'), sep='\t')
ps = pd.read_csv(data('figure_source/clinical_reanalysis/patient_scores.tsv', 'clinical_reanalysis/patient_scores.tsv'), sep='\t')
cor = pd.read_csv(data('figure_source/IMvigor_correlations.tsv', 'IMvigor_correlations.tsv'), sep='\t').set_index('comparator')
pa = pd.read_csv(data('clinical_and_mechanism_audit/clinical/pretreatment_auc_and_paired_differences.tsv'), sep='\t')
re_ = pd.read_csv(data('clinical_and_mechanism_audit/clinical/pretreatment_random_effects.tsv'), sep='\t')
pool = re_[re_.omitted_study.eq('none')].set_index('measure')

def roc(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    thr = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    tpr = [(s[y == 1] >= t).mean() for t in thr]; fpr = [(s[y == 0] >= t).mean() for t in thr]
    pos, neg = s[y == 1], s[y == 0]
    auc = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
    return np.array(fpr), np.array(tpr), auc

fig = plt.figure(figsize=(W, 8.35))
ga = fig.add_gridspec(1, 1, left=0.02, right=0.99, top=0.992, bottom=0.785)
gb = fig.add_gridspec(1, 2, width_ratios=[0.85, 2.0], left=0.085, right=0.985, top=0.728, bottom=0.44, wspace=0.6)
gc = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.5, 0.95], left=0.085, right=0.975, top=0.305, bottom=0.058, wspace=0.8)

# a: the two estimands
ax = fig.add_subplot(ga[0, 0]); ax.set_xlim(-2, 100); ax.set_ylim(0, 36.5); ax.axis('off'); tag(ax, 'a', x=0.0, y=0.93)
def box(x, y, w, h, text, fc, tc='black', bold=False, fs=6.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec='none'))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=tc, fontweight='bold' if bold else 'normal', linespacing=1.15)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=7, lw=0.9, color='#3B3B3B', shrinkA=0, shrinkB=0))
ax.text(3, 34.6, 'Published response-group estimate', fontsize=7.3, fontweight='bold', color=RUST)
ax.text(3, 15.4, 'Patient-level estimate', fontsize=7.3, fontweight='bold', color=TEAL)
yt, yb, h = 20.5, 3.0, 9.0; lt, lb = '#F6E3DC', '#DDEFEC'
box(0.5, yt, 13, h, 'Published\nIMvigor210 cohort', '#EEF1F2')
box(18, yt + 4.9, 15, 4.1, 'Responders', lt); box(18, yt, 15, 4.1, 'Nonresponders', lt)
box(37.5, yt, 17, h, 'Group mode: one\nneutrophil profile and\nper-gene CV per group', lt)
box(59, yt, 15, h, 'Simulate profiles\nfrom each group\'s\nparameters', lt)
box(78.5, yt, 21, h, 'AUC over simulated\nprofiles: 0.968\n(scored unit: profile)', RUST, tc='white', bold=True)
arrow(13.9, yt + h / 2, 17.6, yt + 6.9); arrow(13.9, yt + h / 2, 17.6, yt + 2.0)
for x0, x1 in [(33.4, 37.1), (54.9, 58.6), (74.4, 78.1)]: arrow(x0, yt + h / 2, x1, yt + h / 2)
ax.text(25.5, yt + h + 1.0, 'outcome enters here', ha='center', fontsize=6, color=RUST, style='italic')
box(0.5, yb, 13, h, '298 pretreatment\ntumors', '#EEF1F2')
box(18, yb, 15, h, 'Score each tumor\n(GSVA, outcome\nhidden)', lb)
box(37.5, yb, 17, h, 'One NeutIFN-15\nscore per patient', lb)
box(59, yb, 15, h, 'Join observed\nresponse\n68 R, 230 NR', lb)
box(78.5, yb, 21, h, 'AUC over patients:\n0.577\n(scored unit: patient)', TEAL, tc='white', bold=True)
for x0, x1 in [(13.9, 17.6), (33.4, 37.1), (54.9, 58.6), (74.4, 78.1)]: arrow(x0, yb + h / 2, x1, yb + h / 2)
ax.text(66.5, yb + h + 1.2, 'outcome enters here', ha='center', fontsize=6, color=TEAL, style='italic')

# b: ROC curves of measured scores in IMvigor210
ax = fig.add_subplot(gb[0, 0]); tag(ax, 'b', x=-0.36, y=1.03)
m = ps[ps.study.eq('Mariathasan')]
aucs = {}
for col, c, lab in [('Neut_IFN15', TEAL, 'NeutIFN-15'), ('IFNg_6', BLUE, 'IFN-γ-6')]:
    fpr, tpr, a = roc(m.response_class, m[col]); aucs[col] = a
    ax.plot(fpr, tpr, color=c, lw=1.2, label=f'{lab}, AUC {a:.3f}', ls='-' if col == 'Neut_IFN15' else (0, (4, 1.5)))
ax.plot([0, 1], [0, 1], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel='False-positive rate', ylabel='True-positive rate', aspect='equal')
ax.set_title('IMvigor210 (68 R, 230 NR)', loc='left'); ax.set_anchor('N')
ax.legend(loc='lower right', fontsize=5.6, handlelength=1.6, borderaxespad=0.2, title='Measured patients', title_fontsize=5.6)

# c: published versus measured NeutIFN-15 in the pretreatment cohorts, with the random-effects summary
ax = fig.add_subplot(gb[0, 1]); tag(ax, 'c', x=-0.33, y=1.03)
pre = pv[pv.timepoint.eq('PRE')].copy()
pre['label'] = pre.study.replace({'Mariathasan': 'IMvigor210'}) + ' (' + pre.cancer + ')'
sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values('measured_Neut_IFN15')
na = pre[~np.isfinite(pre.measured_Neut_IFN15)].sort_values('published_Neut_IFN15')
order = pd.concat([na, sc])                      # bottom to top
ys = np.arange(len(order)) + 1.6
for yv, (_, r) in zip(ys, order.iterrows()):
    if np.isfinite(r.measured_Neut_IFN15):
        ax.plot([r.measured_Neut_IFN15, r.published_Neut_IFN15], [yv, yv], color='#D5DADC', lw=1.3, zorder=1)
        ax.errorbar(r.measured_Neut_IFN15, yv, xerr=[[r.measured_Neut_IFN15 - r.ci_low_Neut_IFN15], [r.ci_high_Neut_IFN15 - r.measured_Neut_IFN15]],
                    fmt='o', ms=4, color=TEAL, mec='white', mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
        ax.text(1.135, yv, f'{int(r.n_patients)}', va='center', ha='right', fontsize=6, color='#444')
    else:
        ax.text(r.published_Neut_IFN15 + 0.03, yv, 'access pending', va='center', fontsize=5.8, color='#777', style='italic')
        ax.text(1.135, yv, '–', va='center', ha='right', fontsize=6, color='#444')
    ax.scatter(r.published_Neut_IFN15, yv, marker='D', s=16, facecolor='white', edgecolor='black', lw=0.9, zorder=4)
p = pool.loc['Neut_IFN15']
ax.plot([p.pi_low, p.pi_high], [0, 0], color=TEAL, lw=0.8, zorder=2)
ax.add_patch(Polygon([[p.ci_low, 0], [p.pooled, 0.3], [p.ci_high, 0], [p.pooled, -0.3]], closed=True, fc=TEAL, ec='none', zorder=3))
ax.axhline(0.85, color='#B8BFC2', lw=0.6)
ax.text(1.135, 0, '819', va='center', ha='right', fontsize=6, color='#444')
ax.axvline(0.5, color='#999', ls=':', lw=0.8)
ax.set(yticks=[0] + list(ys), yticklabels=['Random-effects summary'] + list(order.label), xlim=(0.2, 1.14), xticks=[0.2, 0.4, 0.6, 0.8, 1.0],
       xlabel='NeutIFN-15 AUC, responders versus nonresponders')
ax.set_ylim(-0.75, ys[-1] + 0.7)
ax.get_yticklabels()[0].set_fontweight('bold')
ax.text(1.135, ys[-1] + 0.62, 'Patients', ha='right', va='bottom', fontsize=6, color='#444')
ax.set_title('Pretreatment cohorts of the original study', loc='left')
ax.scatter([], [], marker='D', s=16, facecolor='white', edgecolor='black', lw=0.9, label='Published, simulated profiles')
ax.errorbar([], [], xerr=[], fmt='o', ms=4, color=TEAL, label='Measured patients (95% CI)')
ax.scatter([], [], marker='D', s=20, color=TEAL, label='Summary (95% CI; line, 95% PI)')
ax.legend(loc='upper center', bbox_to_anchor=(0.40, -0.15), ncol=3, fontsize=5.9, handletextpad=0.3, columnspacing=1.1)

# d: published versus measured for both signatures
ax = fig.add_subplot(gc[0, 0]); tag(ax, 'd', x=-0.38, y=1.05)
q = sc
for pub, mea, lo, hi, c, mk, lab in [('published_Neut_IFN15', 'measured_Neut_IFN15', 'ci_low_Neut_IFN15', 'ci_high_Neut_IFN15', TEAL, 'o', 'NeutIFN-15'),
                                     ('published_IFNg_6', 'measured_IFNg_6', 'ci_low_IFNg_6', 'ci_high_IFNg_6', BLUE, 's', 'IFN-γ-6')]:
    ax.errorbar(q[pub], q[mea], yerr=[q[mea] - q[lo], q[hi] - q[mea]], fmt='none', ecolor=c, elinewidth=0.6, alpha=0.55, zorder=2)
    ax.scatter(q[pub], q[mea], s=17, color=c, marker=mk, edgecolor='white', lw=0.4, label=lab, zorder=3)
ax.plot([0.2, 1.03], [0.2, 1.03], ls=':', color='#999', lw=0.8)
ax.set(xlim=(0.2, 1.03), ylim=(0.2, 1.03), xticks=[0.25, 0.5, 0.75, 1.0], yticks=[0.25, 0.5, 0.75, 1.0], xlabel='Published AUC', ylabel='Measured patient AUC', aspect='equal')
ax.legend(loc='upper left', fontsize=5.8, handletextpad=0.1, borderaxespad=0.1)
ax.set_title('Nine scored cohorts', loc='left'); ax.set_anchor('N')

# e: paired difference between the two signatures in the same patients
ax = fig.add_subplot(gc[0, 1]); tag(ax, 'e', x=-0.42, y=1.05)
d = pa[pa.measure.eq('Neut_IFN15_minus_IFNg_6')].set_index('study')
lab = {r.study: r.label for _, r in sc.iterrows()}
yy = np.arange(len(sc)) + 1.6
for yv, st in zip(yy, sc.study):
    r = d.loc[st]
    ax.errorbar(r.value, yv, xerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt='o', ms=3.8, color='#3F4A4F', mec='white', mew=0.4, elinewidth=0.9, capsize=0)
p = pool.loc['Neut_IFN15_minus_IFNg_6']
ax.plot([p.pi_low, p.pi_high], [0, 0], color='#3F4A4F', lw=0.8)
ax.add_patch(Polygon([[p.ci_low, 0], [p.pooled, 0.3], [p.ci_high, 0], [p.pooled, -0.3]], closed=True, fc='#3F4A4F', ec='none', zorder=3))
ax.axhline(0.85, color='#B8BFC2', lw=0.6); ax.axvline(0, color='#999', ls=':', lw=0.8)
ax.set(yticks=[0] + list(yy), yticklabels=['Summary'] + [lab[s].split(' (')[0] for s in sc.study], xlim=(-0.4, 0.4), xticks=[-0.4, -0.2, 0, 0.2, 0.4],
       xlabel='AUC difference, NeutIFN-15 − IFN-γ-6')
ax.get_yticklabels()[0].set_fontweight('bold')
ax.set_ylim(-0.75, yy[-1] + 0.7)
ax.text(-0.39, yy[-1] + 0.55, 'IFN-γ-6 higher', fontsize=5.6, color='#666', ha='left', va='center')
ax.text(0.39, yy[-1] + 0.55, 'NeutIFN-15 higher', fontsize=5.6, color='#666', ha='right', va='center')
ax.set_title('Same patients, two signatures', loc='left')

# f: what the whole-tumor score correlates with in IMvigor210
ax = fig.add_subplot(gc[0, 2]); tag(ax, 'f', x=-0.78, y=1.05)
rows = [('ISG_RS', 'ISG.RS (38 genes)'), ('ISG_RS_disjoint', 'ISG.RS, shared\ngenes removed'), ('IFNG_GS_disjoint', 'IFNG.GS, shared\ngenes removed'), ('NeuAbundance', 'Neutrophil\nabundance')]
for i, (k, l) in enumerate(rows[::-1]):
    r = cor.loc[k]
    ax.errorbar(r.rho_or_difference, i, xerr=[[r.rho_or_difference - r.low], [r.high - r.rho_or_difference]], fmt='o', ms=4, color=BLUE, elinewidth=0.9)
ax.set(yticks=range(len(rows)), yticklabels=[l for _, l in rows[::-1]], xlim=(0, 1), xticks=[0, .5, 1], xlabel='Spearman ρ with NeutIFN-15')
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_title('IMvigor210 correlates', loc='left')
save(fig, figure('Figure_1'))
print('ROC AUCs', {k: round(v, 4) for k, v in aucs.items()})
print('pooled', pool[['pooled', 'ci_low', 'ci_high', 'pi_low', 'pi_high']].round(3).to_string())
print(d[['value', 'ci_low', 'ci_high']].round(3).to_string())
