import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from style import *
import numpy as np, pandas as pd
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from paths import FIG_SOURCE, FIGURES
S = str(FIG_SOURCE) + '/'
rna = pd.read_csv(S + 'Figure_4a_b_organoid_RNA.tsv', sep='\t')
pro = pd.read_csv(S + 'Figure_4c_organoid_proteins.tsv', sep='\t')
fig = plt.figure(figsize=(7.2, 2.55))
gs = fig.add_gridspec(1, 3, width_ratios=[0.7, 0.7, 2.3], left=0.075, right=0.94, top=0.86, bottom=0.2, wspace=0.5)
for k, (study, title, ylab, lim) in enumerate([('Colorectal 2019', 'Colorectal (4 models)', 'Mean log$_2$(1 + normalized expression)', (0, 12)),
                                              ('Lung squamous GSE233468', 'Lung squamous (2)', 'Mean log$_2$(1 + CPM)', (0, 8))]):
    ax = fig.add_subplot(gs[0, k]); tag(ax, 'ab'[k], x=-0.42, y=1.04)
    z = rna[rna.study.eq(study)]
    for _, r in z.iterrows():
        ax.plot([0, 1], [r.baseline, r.stimulated], color='#A7B4B8', lw=0.9, zorder=1)
    ax.scatter(np.zeros(len(z)), z.baseline, s=22, color='white', edgecolor='#555', lw=0.8, zorder=2)
    ax.scatter(np.ones(len(z)), z.stimulated, s=22, color=TEAL, edgecolor='white', lw=0.5, zorder=2)
    ax.set(xlim=(-0.35, 1.35), ylim=lim, xticks=[0, 1], xticklabels=['Control', 'IFN-γ\n48 h'], ylabel=ylab)
    ax.set_title(title, loc='left', fontsize=7.5)
ax = fig.add_subplot(gs[0, 2]); tag(ax, 'c', x=-0.1, y=1.04)
genes = [g for g in 'IFIT1 MX1 HERC5 ISG15 IFIT3 RSAD2 GBP1 IFIT2 PARP9 UBE2L6 PARP14 APOL6'.split() if g in set(pro.gene)]
H = pro.pivot(index='model', columns='gene', values='protein_log2FC')[genes]
cmap = LinearSegmentedColormap.from_list('d', ['#3B6AA0', '#F7F7F7', '#B5452E'])
im = ax.imshow(H.values, cmap=cmap, norm=TwoSlopeNorm(0, -4, 4), aspect='auto')
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]
        ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=5.6, color='white' if abs(v) > 3 else 'black')
ax.set(xticks=range(len(genes)), yticks=range(H.shape[0]), yticklabels=H.index)
ax.set_xticklabels(genes, rotation=45, ha='right', fontsize=6.3)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_title('Colorectal organoid proteins after IFN-γ', loc='left', fontsize=7.5)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label('log$_2$ fold change', fontsize=6.5); cb.ax.tick_params(labelsize=6)
cb.set_ticks([-4, -2, 0, 2, 4])
save(fig, str(FIGURES / 'Figure_6'))
print(H.round(2))
