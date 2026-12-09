"""Figure 6. Interferon induction and tumor-cell expression of the panel in models without neutrophils."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import data, figure
from style import *
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
rna = pd.read_csv(data('figure_source/Figure_4a_b_organoid_RNA.tsv', 'Figure_4a_b_organoid_RNA.tsv'), sep='\t')
pro = pd.read_csv(data('figure_source/Figure_4c_organoid_proteins.tsv', 'Figure_4c_organoid_proteins.tsv'), sep='\t')
dm = pd.read_csv(data('clinical_and_mechanism_audit/cell_lines/depmap_model_scores.tsv'), sep='\t')
px = pd.read_csv(data('clinical_and_mechanism_audit/cell_lines/pdx_model_scores.tsv'), sep='\t')
fig = plt.figure(figsize=(W, 5.2))
g1 = fig.add_gridspec(1, 3, width_ratios=[0.7, 0.7, 2.3], left=0.08, right=0.94, top=0.94, bottom=0.615, wspace=0.5)
g2 = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.44, bottom=0.095, wspace=0.42)
for k, (study, title, ylab, lim) in enumerate([('Colorectal 2019', 'Colorectal (4 models)', 'Mean log$_2$(1 + normalized expression)', (0, 12)),
                                              ('Lung squamous GSE233468', 'Lung squamous (2)', 'Mean log$_2$(1 + CPM)', (0, 8))]):
    ax = fig.add_subplot(g1[0, k]); tag(ax, 'ab'[k], x=-0.46, y=1.04)
    z = rna[rna.study.eq(study)]
    for _, r in z.iterrows(): ax.plot([0, 1], [r.baseline, r.stimulated], color='#A7B4B8', lw=0.9, zorder=1)
    ax.scatter(np.zeros(len(z)), z.baseline, s=20, color='white', edgecolor='#555', lw=0.8, zorder=2)
    ax.scatter(np.ones(len(z)), z.stimulated, s=20, color=TEAL, edgecolor='white', lw=0.5, zorder=2)
    ax.set(xlim=(-0.35, 1.35), ylim=lim, xticks=[0, 1], xticklabels=['Control', 'IFN-γ\n48 h'], ylabel=ylab)
    ax.yaxis.label.set_size(6.3); ax.set_title(title, loc='left', fontsize=7)
ax = fig.add_subplot(g1[0, 2]); tag(ax, 'c', x=-0.1, y=1.04)
genes = [g for g in 'IFIT1 MX1 HERC5 ISG15 IFIT3 RSAD2 GBP1 IFIT2 PARP9 UBE2L6 PARP14 APOL6'.split() if g in set(pro.gene)]
H = pro.pivot(index='model', columns='gene', values='protein_log2FC')[genes]
cmap = LinearSegmentedColormap.from_list('d', ['#3B6AA0', '#F7F7F7', '#B5452E'])
im = ax.imshow(H.values, cmap=cmap, norm=TwoSlopeNorm(0, -4, 4), aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]; ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=5.6, color='white' if abs(v) > 3 else 'black')
ax.set(xticks=range(len(genes)), yticks=range(H.shape[0]), yticklabels=H.index)
ax.set_xticklabels(genes, rotation=45, ha='right', fontsize=6.2, style='italic')
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0); ax.set_title('Colorectal organoid proteins after IFN-γ', loc='left', fontsize=7)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label('log$_2$ fold change', fontsize=6.3); cb.ax.tick_params(labelsize=6); cb.set_ticks([-4, -2, 0, 2, 4])

# d: number of panel genes detected per cancer cell line
ax = fig.add_subplot(g2[0, 0]); tag(ax, 'd', x=-0.26, y=1.05)
cnt = dm.panel_genes_ge_1.value_counts().reindex(range(0, 16), fill_value=0)
ax.bar(cnt.index, cnt.values, width=0.8, color=BLUE)
ax.axvline(dm.panel_genes_ge_1.median(), color='black', lw=0.9, ls='--')
ax.text(dm.panel_genes_ge_1.median() - 0.4, cnt.max() * 1.02, f'median {int(dm.panel_genes_ge_1.median())}', ha='right', va='top', fontsize=6)
ax.set(xlim=(-0.6, 15.6), xticks=[0, 5, 10, 15], xlabel='Panel genes at ≥1 TPM', ylabel='Cancer cell lines')
ax.set_title('Panel genes detected', loc='left')

# e, f: NeutIFN-15 against the tumor-cell interferon resistance signature
for k, (df, title, unit) in enumerate([(dm, f'Cancer cell lines (n = {len(dm):,})', 1.6), (px, f'Xenografts, human reads (n = {len(px)})', 9)]):
    ax = fig.add_subplot(g2[0, k + 1]); tag(ax, 'ef'[k], x=-0.26, y=1.05)
    rho = spearmanr(df.ISG_RS_disjoint, df.Neut_IFN15)[0]
    ax.scatter(df.ISG_RS_disjoint, df.Neut_IFN15, s=unit, color=TEAL, alpha=0.45 if k == 0 else 0.9, lw=0, rasterized=(k == 0))
    ax.plot([-1, 1], [-1, 1], ls=':', color='#999', lw=0.8)
    ax.text(0.05, 0.95, f'Spearman ρ = {rho:.3f}', transform=ax.transAxes, va='top', fontsize=6.3)
    ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], xlabel='ISG.RS score, shared genes removed', ylabel='NeutIFN-15 score', aspect='equal')
    ax.set_title(title, loc='left')
    print(title, round(rho, 4))
save(fig, figure('Figure_6'))
print('targets>=1 TPM quartiles', dm.panel_genes_ge_1.quantile([.25, .5, .75]).tolist(), 'all15', int((dm.panel_genes_ge_1 == 15).sum()))
