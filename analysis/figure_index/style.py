import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({'font.family': fam, 'font.size': 7, 'axes.titlesize': 7.5, 'axes.titleweight': 'bold',
    'axes.labelsize': 7, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False,
    'legend.fontsize': 6, 'figure.facecolor': 'white', 'axes.spines.top': False, 'axes.spines.right': False})
TEAL, RUST, BLUE, GREY, GOLD, PLUM = '#007C76', '#BD5940', '#426A96', '#8C979A', '#D9A441', '#7A5C99'
W = 7.08   # 180 mm, the double-column width
def tag(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')
def save(fig, path):
    fig.savefig(f'{path}.png', dpi=600)
    fig.savefig(f'{path}.svg')
    fig.savefig(f'{path}.pdf')
    t = open(f'{path}.svg', encoding='utf8').read().replace("'Liberation Sans'", "Arial").replace('Liberation Sans', 'Arial')
    open(f'{path}.svg', 'w', encoding='utf8').write(t)
    plt.close(fig)
