"""Main Figures 1-6 at print size (183 mm wide; text >= 7 pt), revision 3.

Reads the same result tables as make_final_6figures.py from <project>/data and writes
Figure_1..6.{png,svg}. Run:  python make_main_figures.py [output_dir]
Set NEUTIFN_ROOT to the project folder if the script is moved.
"""
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr, rankdata, wilcoxon, norm as _norm
warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[3]))
DATA = ROOT / "data"; PAN = DATA / "pan_literature_20261209" / "results"; FS = DATA / "figure_source"; P2 = DATA / "second_paradigm_20261207"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEAL, RUST, GOLD, BLUE, PLUM, GREY, DARK = "#00798C", "#D1495B", "#EDAE49", "#30638E", "#7B5EA7", "#6C757D", "#1E252B"
SLATE, SAGE, SILVER, LTEAL, LRUST = "#5C6B73", "#66A182", "#B8C0C8", "#A8DADC", "#E8B4BC"
TIER = {"GREEN": "#0B7A75", "AMBER": "#E3A21A", "RED": "#C8553D"}
DT_ORDER = ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other", "Composite_clinical"]
DT_COLORS = dict(zip(DT_ORDER, [TEAL, RUST, GOLD, SLATE, PLUM]))
DT_SHORT = dict(zip(DT_ORDER, ["Lineage identity", "Shared pathway state", "EcoTyper state list", "Other state list", "Composite clinical panel"]))
LIN_ORDER = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
LIN_COLORS = dict(zip(LIN_ORDER, [TEAL, GOLD, RUST, BLUE, PLUM, SAGE, SILVER]))
LIN_NAMES = dict(zip(LIN_ORDER, ["Neutrophil", "Other myeloid", "Epithelial/malignant", "T/NK", "B/plasma", "Stroma", "Other"]))
W = 7.2; S_BASE, S_NOTE, S_TICK = 8, 7, 7
PCK = r"PanCK$^{+}$ − PanCK$^{-}$"; AMBERC = "#D98C0A"; NOCORE = "#8A8F94"
RC = {
 "axes.labelpad": 2.5,
 "axes.labelsize": 8.0,
 "axes.linewidth": 0.6,
 "axes.spines.right": False,
 "axes.spines.top": False,
 "axes.titlelocation": "left",
 "axes.titlepad": 4.0,
 "axes.titlesize": 8.0,
 "font.family": [
  "sans-serif"
 ],
 "font.sans-serif": [
  "Liberation Sans",
  "DejaVu Sans"
 ],
 "font.size": 8.0,
 "legend.borderaxespad": 0.2,
 "legend.fontsize": 7.0,
 "legend.frameon": False,
 "legend.handletextpad": 0.4,
 "legend.labelspacing": 0.25,
 "lines.linewidth": 1.0,
 "mathtext.default": "regular",
 "patch.linewidth": 0.6,
 "pdf.fonttype": 42,
 "ps.fonttype": 42,
 "savefig.dpi": 600.0,
 "svg.fonttype": "none",
 "xtick.labelsize": 7.0,
 "xtick.major.size": 2.5,
 "xtick.major.width": 0.6,
 "ytick.labelsize": 7.0,
 "ytick.major.size": 2.5,
 "ytick.major.width": 0.6
}
def style():
    matplotlib.rcParams.update(matplotlib.rcParamsDefault); matplotlib.rcParams.update(RC)

def clear_reference_guides(fig):
    """Leave whitespace at labels on straight dashed reference guides. Never change measured data paths."""
    fig.canvas.draw()
    ren=fig.canvas.get_renderer()
    pad=1.45*fig.dpi/72.
    from matplotlib.text import Annotation
    for ax in fig.axes:
        boxes=[t.get_window_extent(ren).padded(pad) for t in ax.texts if t.get_text() and t.get_visible() and not isinstance(t,Annotation)]
        if ax.get_legend() is not None:
            boxes.append(ax.get_legend().get_window_extent(ren).padded(pad))
        if not boxes:continue
        for line in ax.lines:
            if line.get_linestyle() not in (":","--") or line.get_marker() not in (None,"None",""):continue
            uv=line.get_xydata()
            if len(uv)!=2:continue
            xy=line.get_transform().transform(uv)
            j=int(abs(xy[1,1]-xy[0,1])>abs(xy[1,0]-xy[0,0]))
            if abs(xy[1,j]-xy[0,j])<1e-5 or abs(xy[1,1-j]-xy[0,1-j])>1e-4:continue
            const=xy[0,1-j]
            spans=[tuple(sorted(xy[:,j]))]
            for b in boxes:
                if not b.min[1-j]<const<b.max[1-j]:continue
                pieces=[]
                for low,high in spans:
                    if low<b.min[j]:pieces.append((low,min(high,b.min[j])))
                    if high>b.max[j]:pieces.append((max(low,b.max[j]),high))
                spans=pieces
            if spans==[tuple(sorted(xy[:,j]))]:continue
            q=[]
            for a0,b0 in spans:
                if b0-a0<.5:continue
                for xx in [a0,b0,np.nan]:q.append((xx,const) if j==0 else (const,xx))
            if q:line.set_data(*line.get_transform().inverted().transform(q).T)


def math_size(fig):
    """Keep subscripts and superscripts above 5 pt at the final figure width."""
    from matplotlib.text import Text
    fig.canvas.draw()
    for t in fig.findobj(Text):
        text = t.get_text()
        if "$" in text and ("^" in text or "_" in text) and 6.99 <= t.get_fontsize() < 7.2:
            t.set_fontsize(7.2)


def finish(fig, stem, h=None):
    if stem in ('Figure_1', 'Figure_6'):math_size(fig)
    if stem=='Figure_3':
        fig.canvas.draw()
        ax=fig.axes[2]
        legend=ax.get_legend()
        if legend is not None:legend.set_bbox_to_anchor((1.,-.005))
        for line in ax.lines:
            if line.get_linestyle()==':' and len(line.get_xdata())==2:line.set_data([0,.165,np.nan,.31,1],[0,.165,np.nan,.31,1])
    fig.savefig(OUT / f"{stem}.png"); fig.savefig(OUT / f"{stem}.svg")
    if os.environ.get('SIGORIGIN_QA_PDF'):fig.savefig(OUT/(stem+'.pdf'))
    plt.close(fig); print('saved',stem)

def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p))); m = p / 10.0 ** e
        return rf"{m:.1f} \times 10^{{{e}}}"
    return f"{p:.3f}"


def to_pct(arr):
    a = np.asarray(arr, dtype=float); fin = a[np.isfinite(a)]
    return a * 100.0 if (len(fin) > 0 and np.nanmax(fin) <= 1.5) else a


def strip_h(ax, groups, colors, rng, log=False, height=0.5, ms=7):
    """Horizontal box + jittered points, one row per group (first group on top)."""
    n = len(groups)
    for i, (vals, col) in enumerate(zip(groups, colors)):
        y = n - 1 - i
        v = np.asarray(vals, float); v = v[np.isfinite(v)]
        bp = ax.boxplot([v], positions=[y], vert=False, widths=height, patch_artist=True, showfliers=False,
                        medianprops=dict(color=DARK, lw=1.3), whiskerprops=dict(color="#555555", lw=0.6),
                        capprops=dict(color="#555555", lw=0.6), boxprops=dict(linewidth=0.6, edgecolor="#444444"))
        bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(0.28)
        ax.scatter(v, y + rng.uniform(-0.17, 0.17, len(v)), s=ms, color=col, edgecolors="white", linewidths=0.25, alpha=0.9, zorder=4)
    ax.set_ylim(-0.6, n - 0.4)
    if log: ax.set_xscale("log")


def ftitle(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=S_BASE + 1, fontweight="bold", ha="left", va="bottom", color=DARK)
    fig.text(x + 0.19 / fig.get_figwidth(), y, title, fontsize=S_BASE, ha="left", va="bottom", color=DARK)


def callouts(ax, df, xcol, ycol, spec):
    for sig, (lbl, (xt, yt), ha) in spec.items():
        r = df[df["signature"] == sig]
        ax.annotate(lbl, xy=(float(r[xcol].iloc[0]), float(r[ycol].iloc[0])), xytext=(xt, yt), fontsize=S_NOTE, ha=ha, va="center", color=DARK,
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=2), zorder=7)


def roc_xy(y, s):
    y = np.asarray(y).astype(int); s = np.asarray(s, float); o = np.argsort(-s, kind="mergesort"); y, s = y[o], s[o]
    d = np.r_[np.where(np.diff(s))[0], len(s) - 1]; tps = np.cumsum(y)[d]; fps = (1 + d) - tps
    return np.r_[0, fps / fps[-1]], np.r_[0, tps / tps[-1]]


def auc_rank(y, s):
    y = np.asarray(y).astype(int); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


PRETTY = {'Bagaev_Neutrophil_signature': 'Bagaev neutrophil', 'Neutrophil abundance': 'Becht neutrophil', 'Danaher_Neutrophils': 'Danaher neutrophils', 'Zhang2022_NETs_neut31': 'Zhang NETs-neut31', 'Senbabaoglu_Neutrophils': 'Şenbabaoğlu neutrophils', 'Bagaev_Granulocyte_traffic': 'Bagaev granulocyte traffic', 'Zhang2022_NETs_19': 'Zhang NETs-19', 'Veglia2021_PMN_MDSC_50': 'Veglia PMN-MDSC', 'Rooney2015_Neutrophils': 'Rooney neutrophils', 'Bolli2026_NeutPred_pos37': 'Bolli NeutPred (positive list)', 'NeuMap_hImmunoSilent_top20': 'NeuMap hImmunoSilent', 'Zhang2022_NETs_lit38': 'Zhang NETs-lit38', 'NeuMap_hImmunosupp_CCL3_top20': 'NeuMap hImmunosupp-CCL3', 'NeutIFN-15': 'NeutIFN-15', 'NeuMap_hIFN_top20': 'NeuMap hIFN', 'NeuMap_hImmature_top20': 'NeuMap hImmature', 'NeuMap_hAPC_Ig_top20': 'NeuMap hAPC-Ig', 'NeuMap_hPreNeu_cycle_top20': 'NeuMap hPreNeu-cycle'}
HEAT = [('T/NK', [('Bagaev_T_cells', 'Bagaev T cells'), ('IMmotion150 Teff', 'IMmotion150 T-effector'), ('Chu2023_CD8_Tex', 'Chu CD8 Tex'), ('Chu2023_CD8_Tisg_IFN', 'Chu CD8 Tisg (IFN)'), ('Chu2023_CD8_Tstr_HSP', 'Chu CD8 Tstr (stress)'), ('Leader2021_Tcycle', 'Leader T cycling')]), ('B', [('TLS / B-cell', 'Curated TLS/B cell'), ('Patil2022_Plasma_B', 'Patil plasma B'), ('3CA_B_MP8_IFN', '3CA B cell IFN')]), ('Stroma', [('3CA_Fib_MP1_CAF1', '3CA Fib CAF1'), ('Bagaev_CAF', 'Bagaev CAF'), ('Kieffer2020_ecm_myCAF', 'Kieffer ecm-myCAF'), ('Fibroblast S03', 'EcoTyper Fib S03'), ('3CA_Fib_MP7_IFN', '3CA Fib IFN'), ('Fibroblast S05', 'EcoTyper Fib S05'), ('3CA_Fib_MP6_CellCycle', '3CA Fib cell cycle')]), ('Myeloid', [('Bagaev_Macrophages', 'Bagaev macrophages'), ('3CA_Mac_MP3_CellCycle', '3CA Mac cell cycle'), ('Jiang2018_TIDE_MDSC', 'Jiang TIDE MDSC')]), ('Neutrophil', [('Bagaev_Neutrophil_signature', 'Bagaev neutrophil'), ('Neutrophil abundance', 'Becht neutrophil'), ('Zhang2022_NETs_19', 'Zhang NETs-19'), ('NeutIFN-15', 'NeutIFN-15'), ('NeuMap_hPreNeu_cycle_top20', 'NeuMap hPreNeu-cycle')]), ('Epithelial', [('3CA_Cancer_MP12_EMTI', '3CA cancer EMT-I')]), ('Composite', [('Cabrita2020_TLS_Nature', 'Cabrita TLS')])]
COLS = [('CRC blood (11)', 'blood', 'CRC'), ('NSCLC blood (5)', 'blood', 'NSCLC'), ('CRC (11)', 'tumor', 'CRC'), ('NSCLC (22)', 'tumor', 'NSCLC'), ('PDAC (16)', 'tumor', 'PDAC'), ('HNSCC (23)', 'tumor', 'HNSCC'), ('Breast (26)', 'tumor', 'Breast'), ('Melanoma (22)', 'tumor', 'Melanoma'), ('Ovarian (11)', 'tumor', 'Ovarian'), ('Bladder (8)', 'tumor', 'Bladder'), ('ccRCC (6)', 'tumor', 'ccRCC')]
TAG = {'epithelial': 'E', 'myeloid': 'M', 'stroma': 'S', 'T_NK': 'T', 'B': 'B', 'Neutrophil': 'N', 'other': 'O'}
MIRROR = [('3CA_Fib_MP6_CellCycle', '3CA Fib cell cycle', '#D1495B'), ('NeuMap_hPreNeu_cycle_top20', 'NeuMap hPreNeu-cycle', '#D1495B'), ('3CA_CD8_MP2_CellCycle', '3CA CD8 cell cycle', '#D1495B'), ('3CA_Mac_MP3_CellCycle', '3CA Mac cell cycle', '#D1495B'), ('3CA_B_MP3_CellCycle', '3CA B cell cycle', '#D1495B'), ('Fibroblast S05', 'EcoTyper Fib S05', '#D1495B'), ('Leader2021_Tcycle', 'Leader T cycling', '#D1495B'), ('Monocyte/macrophage S08', 'EcoTyper Mac S08', '#D1495B'), ('Fibroblast S04', 'EcoTyper Fib S04', '#D1495B'), ('Fibroblast S03', 'EcoTyper Fib S03', '#00798C'), ('Bagaev_Macrophages', 'Bagaev macrophages', '#00798C'), ('Bagaev_CAF', 'Bagaev CAF', '#00798C'), ('Bagaev_EMT_signature', 'Bagaev EMT', '#7B5EA7'), ('Mariathasan2018_EMT2', 'Mariathasan EMT2', '#7B5EA7'), ('3CA_Cancer_MP12_EMTI', '3CA cancer EMT-I', '#7B5EA7')]
METH = [('univ', 'signature reference only', '#EDAE49', 'D'), ('nnls', '+ composition from bulk (NNLS)', '#7B5EA7', 's'), ('medratio', '+ composition from bulk (median ratio)', '#457B9D', '^'), ('exact', '+ composition from target scRNA-seq', '#00798C', 'o')]
HERO = [('Monocyte/macrophage S05', 'EcoTyper Mono/Mac S05', 'pass'), ('3CA_B_MP5_Bcells1', '3CA B cells 1', 'pass'), ('3CA_CD8_MP10_HSP', '3CA CD8 HSP', 'pass'), ('3CA_Mac_MP4_IFN', '3CA Mac IFN', 'pass'), ('3CA_Mac_MP7_StressHSP', '3CA Mac stress/HSP', 'pass'), ('3CA_Fib_MP8_Myofib', '3CA Fib myofibroblast', 'pass'), ('3CA_Fib_MP20_MHCII', '3CA Fib MHC-II†', 'pass'), ('Zhang2022_NETs_19', 'Zhang NETs-19', 'pass'), ('Senbabaoglu_NK_cells', 'Şenbabaoğlu NK', 'fail'), ('Jiang2018_TIDE_Tex', 'Jiang TIDE Tex', 'fail'), ('Fibroblast S01', 'EcoTyper Fib S01', 'fail'), ('Bagaev_Granulocyte_traffic', 'Bagaev granulocyte traffic', 'fail'), ('NeuMap_hIFN_top20', 'NeuMap hIFN', 'red'), ('NeutIFN-15', 'NeutIFN-15', 'none'), ('Fibroblast S05', 'EcoTyper Fib S05', 'none'), ('Chu2023_CD8_Tstr_HSP', 'Chu CD8 Tstr', 'none'), ('3CA_Fib_MP6_CellCycle', '3CA Fib cell cycle', 'none')]
CATC = {'pass': '#00798C', 'fail': '#D98C0A', 'red': '#D1495B', 'none': '#8A8F94'}
SIG3 = [('Fibroblast S05', 'EcoTyper Fib S05', '#D1495B', 'o'), ('Fibroblast S03', 'EcoTyper Fib S03', '#00798C', 's'), ('Pan-F-TBRS (CAF)', 'Pan-fibroblast TGF-β', '#30638E', '^')]
CANC = {'SKCM': 'melanoma', 'STAD': 'gastric', 'RCC': 'renal', 'BLCA': 'urothelial', 'GBM': 'glioblastoma'}

master = pd.read_csv(PAN / "master_141sigs_multimodal_audit.tsv", sep="\t"); pat = pd.read_csv(PAN / "pan_literature_9cancers_patients.tsv.gz", sep="\t"); tum = pat[pat["tissue"] == "tumor"].copy()
s140 = master[master["signature"] != "IFN-gamma-6"].copy(); s140["pct_leads_100"] = to_pct(s140["pct_parent_leads"].values); s140["cov_100"] = 100 * s140["med_crosspat_var_share"]
brca = pd.read_csv(PAN / "brca24_matched_bulk_vs_sc.tsv", sep="\t"); tcga = pd.read_csv(PAN / "tcga_141sigs_dual_dna_audit.tsv", sep="\t")
loco = pd.read_csv(PAN / "loco_with_bulk_fhat_and_medratio.tsv", sep="\t"); sens = pd.read_csv(PAN / "loco_sensitivity_matrix.tsv", sep="\t").set_index("subset")
l2_9 = pd.read_csv(PAN / "loco_l2co_pairwise_ranking.tsv", sep="\t"); br24 = pd.read_csv(PAN / "brca24_matched24_benchmark.tsv", sep="\t").set_index("method"); t30 = pd.read_csv(PAN / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t")
pr_sum = pd.read_csv(PAN / "pruning_strict_summary.tsv", sep="\t"); pr_val = pd.read_csv(PAN / "upgrade3_pruning_multimodal_validation.tsv", sep="\t"); pr_gmx = pd.read_csv(PAN / "upgrade3_geomx_pruning_validation.tsv", sep="\t")
dec_g = pd.read_csv(PAN / "granulocyte_tumors_deconv_bayesprism.tsv", sep="\t"); dec_b = pd.read_csv(PAN / "brca24_physical_bulk_deconv_bayesprism.tsv", sep="\t")
dec_g = dec_g.loc[~dec_g.reference_control].copy()
assert len(dec_g)==262 and dec_g.signature.nunique()==131
dm = pd.read_table(P2 / "module1_depmap_per_model.tsv"); pdx = pd.read_table(P2 / "module1_pdx_per_model.tsv"); geomx_pat = pd.read_table(P2 / "module2_geomx_patient_summary.tsv")
vis5 = pd.read_table(P2 / "module2_visium_hd_summary.tsv"); m3 = pd.read_table(P2 / "module3_clinical_bulk_fibro.tsv"); m3p = pd.read_table(P2 / "module3_imvigor210_phenotype.tsv")
pv6 = pd.read_csv(DATA / "clinical_reanalysis/published_vs_measured.tsv", sep="\t"); re6 = pd.read_csv(DATA / "review_20261204/clinical/pretreatment_random_effects.tsv", sep="\t")
pcor = pd.read_csv(DATA / "nc_upgrade_20261205/pancohort_correlations.tsv", sep="\t"); d1 = pd.read_excel(FS / "Figure_1.xlsx", sheet_name=None)
paired6 = pd.read_csv(FS / "Figure_3b_CRC_lineage_shares.tsv", sep="\t"); nuc6 = pd.read_csv(FS / "Figure_3b_nuclear.tsv", sep="\t")
vis6 = pd.read_csv(DATA / "spatial_validation/results/visium_section_summary.tsv", sep="\t").query('category == "epithelial singlet"').set_index("patient")
runs6 = pd.read_csv(DATA / "open_group_simulation/open_group_runs.tsv", sep="\t"); dobs6 = pd.read_csv(DATA / "review_20261204/mechanism/dependence_observed.tsv", sep="\t")

def make_fig1():
    fig = plt.figure(figsize=(W, 8.6)); OTH = "#C9CED3"; f_c = 0.05
    # ---- a ----
    axa = fig.add_axes([0.035, 0.722, 0.40, 0.222]); axa.set_xlim(0, 100); axa.set_ylim(0, 100); axa.axis("off")
    axa.text(0, 99, "Whole-tumor RNA", fontsize=S_NOTE, va="bottom", ha="left", color=DARK)
    axa.add_patch(Rectangle((0, 88), 100 * f_c, 9, facecolor=TEAL, edgecolor="none")); axa.add_patch(Rectangle((100 * f_c, 88), 100 * (1 - f_c), 9, facecolor=OTH, edgecolor="none"))
    axa.text(52, 92.5, "all other cells", fontsize=S_NOTE, va="center", ha="center", color=DARK)
    axa.annotate(r"named lineage $c$: RNA fraction $f_c$ = 5%", xy=(2.5, 88), xytext=(10, 79.8), fontsize=S_NOTE, color="black", va="center", ha="left",
                 arrowprops=dict(arrowstyle="-", color="black", lw=0.55, shrinkA=1.4, shrinkB=0.5))
    for x0, name, col, R in [(0, "Lineage-identity\nsignature", TEAL, 20.0), (54, "Shared-pathway\nstate signature", RUST, 1.0)]:
        axa.text(x0 + 23, 71, name, fontsize=S_BASE, color=col, ha="center", va="top", fontweight="bold", linespacing=1.05)
        base, hmax = 33.5, 19.0
        axa.add_patch(Rectangle((x0 + 5, base), 8, hmax, facecolor=TEAL, edgecolor="none")); axa.add_patch(Rectangle((x0 + 17, base), 8, max(hmax / R, 0.9), facecolor=OTH, edgecolor="none"))
        axa.plot([x0 + 3, x0 + 27], [base, base], color="#444444", lw=0.6)
        axa.text(x0 + 9, base - 1.8, r"$c$", fontsize=S_NOTE, ha="center", va="top", color=DARK); axa.text(x0 + 21, base - 1.8, "others", fontsize=S_NOTE, ha="center", va="top", color=DARK)
        axa.text(x0 + 30.5, base + 9.5, rf"$R_c$ = {R:.0f}×", fontsize=S_BASE, ha="left", va="center", color="black")
        share = f_c * R / (f_c * R + 1 - f_c)
        axa.add_patch(FancyArrowPatch((x0 + 23, 25.5), (x0 + 23, 20.8), arrowstyle="-|>", mutation_scale=6, lw=0.7, color="#444444"))
        axa.add_patch(Rectangle((x0, 11), 46 * share, 8, facecolor=TEAL, edgecolor="none")); axa.add_patch(Rectangle((x0 + 46 * share, 11), 46 * (1 - share), 8, facecolor=OTH, edgecolor="none"))
        axa.text(x0 + 23, 8.6, rf"$c$ supplies {100 * share:.0f}% of panel RNA", fontsize=S_NOTE, ha="center", va="top", color=DARK)
    axa.text(-1.5, 43, "expression per unit RNA", fontsize=S_NOTE, rotation=90, ha="right", va="center", color="#444444")
    axa.text(50, -7.5, r"$\mathrm{Share}_c = f_c R_c\,/\,(f_c R_c + 1 - f_c)$", fontsize=S_BASE, ha="center", va="top", color="black")
    ftitle(fig, 0.035, 0.965, "a", "Mixture rule for signature transcripts")
    # ---- b ----
    axb = fig.add_axes([0.565, 0.715, 0.42, 0.232])
    valid = tum[(tum["signature"] != "IFN-gamma-6") & (tum["parent_rna_fraction"] > 0) & np.isfinite(tum["parent_rel_density"]) & (tum["parent_rel_density"] > 0)]
    lead = valid["parent_leads"] == True
    axb.scatter(valid.loc[~lead, "parent_rna_fraction"], valid.loc[~lead, "parent_rel_density"], s=1.0, color=LRUST, alpha=0.22, rasterized=True, zorder=1, linewidths=0)
    axb.scatter(valid.loc[lead, "parent_rna_fraction"], valid.loc[lead, "parent_rel_density"], s=1.0, color=LTEAL, alpha=0.30, rasterized=True, zorder=1, linewidths=0)
    fg = np.logspace(-4.6, -0.02, 500); axb.plot(fg, (1 - fg) / fg, color=DARK, ls="--", lw=0.9, zorder=4)
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = s140[(s140["design_type"] == dt) & (s140["med_f"] > 0) & (s140["med_R"] > 0)]
        axb.scatter(sub["med_f"], sub["med_R"], s=13, c=DT_COLORS[dt], edgecolors="white", linewidths=0.35, zorder=5)
    callouts(axb, s140, "med_f", "med_R", {"Bagaev_T_cells": ("Bagaev T cells", (1.25, 1.5e4), "right"), "Bagaev_Neutrophil_signature": ("Bagaev neutrophil", (3.6e-5, 30), "left"),
             "NeutIFN-15": ("NeutIFN-15", (3.6e-5, 1.6), "left"), "Fibroblast S05": ("EcoTyper Fib S05", (0.006, 0.006), "left"), "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr", (1.25, 0.012), "right")})
    axb.set_xscale("log"); axb.set_yscale("log"); axb.set_xlim(2.6e-5, 1.4); axb.set_ylim(5e-4, 1.2e5)
    axb.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); axb.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "100%"]); axb.set_yticks([1e-2, 1, 1e2, 1e4]); axb.set_yticklabels(["0.01×", "1×", "100×", r"$10^4$×"])
    axb.set_xlabel(r"RNA fraction of named lineage in tumor, $f_c$"); axb.set_ylabel(r"Relative expression density, $R_c$")
    axb.text(3.6e-5, 1.2e3, "50% share\nboundary", fontsize=S_NOTE, ha="left", va="center", color=DARK, linespacing=1.0)
    lg = axb.legend(handles=[Line2D([0], [0], marker="o", ls="", markerfacecolor=LTEAL, markeredgecolor="none", markersize=3.5, label="named lineage leads"),
                             Line2D([0], [0], marker="o", ls="", markerfacecolor=LRUST, markeredgecolor="none", markersize=3.5, label="another lineage leads")],
                    loc="lower left", fontsize=S_NOTE, title="Tumor–signature pair", title_fontsize=S_NOTE, alignment="left", handlelength=0.8, frameon=True)
    lg.get_frame().set_facecolor("white"); lg.get_frame().set_alpha(0.9); lg.get_frame().set_linewidth(0)
    ftitle(fig, 0.49, 0.965, "b", "140 signatures across 145 tumors")
    # ---- c ----
    rng = np.random.default_rng(42); yb, yh = 0.468, 0.158
    ax1 = fig.add_axes([0.215, yb, 0.205, yh]); ax2 = fig.add_axes([0.435, yb, 0.205, yh]); ax3 = fig.add_axes([0.745, yb, 0.24, yh])
    colsdt = [DT_COLORS[dt] for dt in DT_ORDER]
    strip_h(ax1, [s140.loc[s140["design_type"] == dt, "med_R"].values for dt in DT_ORDER], colsdt, rng, log=True)
    strip_h(ax2, [s140.loc[s140["design_type"] == dt, "pct_leads_100"].values for dt in DT_ORDER], colsdt, rng)
    ax1.axvline(1, color="#888888", ls=":", lw=0.6, zorder=0); ax2.axvline(50, color="#888888", ls=":", lw=0.6, zorder=0)
    ax1.set_xlim(0.018, 320); ax1.set_xticks([0.1, 1, 10, 100]); ax1.set_xticklabels(["0.1×", "1×", "10×", "100×"]); ax2.set_xlim(-4, 104); ax2.set_xticks([0, 25, 50, 75, 100])
    ns = [int((s140["design_type"] == dt).sum()) for dt in DT_ORDER]
    ax1.set_yticks(range(len(DT_ORDER))[::-1]); ax1.set_yticklabels([f"{DT_SHORT[dt]} ({n})" for dt, n in zip(DT_ORDER, ns)], fontsize=S_BASE)
    for lab, dt in zip(ax1.get_yticklabels(), DT_ORDER): lab.set_color(DT_COLORS[dt] if dt != "EcoTyper_state" else "#B07B12")
    ax1.tick_params(axis="y", length=0); ax2.set_yticks([]); ax2.spines["left"].set_visible(False)
    ax1.set_xlabel(r"Median $R_c$"); ax2.set_xlabel("Tumors led by named lineage (%)")
    m = s140.copy(); m["share_100"] = 100 * m["med_mol_share"]
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = m[m["design_type"] == dt]; ax3.scatter(sub["share_100"], sub["cov_100"], s=9, c=DT_COLORS[dt], edgecolors="white", linewidths=0.3, zorder=4)
    rho = spearmanr(m["share_100"], m["cov_100"]).statistic
    ax3.plot([0, 100], [0, 100], color="#888888", ls=":", lw=0.6, zorder=1); ax3.set_xlim(-4, 104); ax3.set_ylim(-14, 120); ax3.set_xticks([0, 50, 100]); ax3.set_yticks([0, 50, 100])
    ax3.set_xlabel("Within-tumor share, eq. (1) (%)"); ax3.set_ylabel("Linear score: covariance\nfrom named lineage (%)")
    ax3.text(0.97, 0.06, rf"$\rho$ = {rho:.2f}", transform=ax3.transAxes, fontsize=S_NOTE, ha="right", va="bottom", color=DARK)
    ftitle(fig, 0.035, yb + yh + 0.012, "c", "Enrichment, leading lineage and between-patient variation by signature category")
    # ---- d ----
    axd = fig.add_axes([0.245, 0.075, 0.30, 0.305])
    tg = tum[tum["cohort"].isin({"CRC", "NSCLC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill"})]
    gn = tg[tg["signature"].isin(master[master["domain_group"] == "Neutrophil_and_NETs"]["signature"])]
    sh_cols = [f"sh_{l}" for l in LIN_ORDER]; nm = gn.groupby("signature")[sh_cols].mean(); nl = gn.groupby("signature")["parent_leads"].mean()
    order = nm["sh_Neutrophil"].sort_values(ascending=True).index.tolist(); nm = nm.loc[order]; yp = np.arange(len(order)); left = np.zeros(len(order))
    for lin, cn in zip(LIN_ORDER, sh_cols):
        v = 100 * nm[cn].values; axd.barh(yp, v, left=left, height=0.74, color=LIN_COLORS[lin], edgecolor="white", linewidth=0.25); left += v
    for i, sgn in enumerate(order): axd.text(102.5, i, f"{100 * nl.loc[sgn]:.0f}", va="center", ha="left", fontsize=S_NOTE, color=DARK)
    axd.text(102.5, len(order) - 0.25, "% tumors\nneutrophil-led", fontsize=S_NOTE, ha="left", va="bottom", color=DARK, linespacing=1.0)
    axd.set_yticks(yp); axd.set_yticklabels([PRETTY.get(s, s) for s in order], fontsize=S_NOTE)
    for lab, sgn in zip(axd.get_yticklabels(), order):
        if sgn == "NeutIFN-15": lab.set_fontweight("bold")
    axd.tick_params(axis="y", length=0); axd.set_xlim(0, 100); axd.set_ylim(-0.6, len(order) - 0.4); axd.set_xticks([0, 25, 50, 75, 100]); axd.set_xlabel("Mean share of rank score increase (%)")
    axd.legend(handles=[Patch(facecolor=LIN_COLORS[l], label=LIN_NAMES[l]) for l in LIN_ORDER], loc="upper left", bbox_to_anchor=(-0.72, -0.115), ncol=4, fontsize=S_NOTE, handlelength=0.9, handleheight=0.8, columnspacing=1.0)
    ftitle(fig, 0.035, 0.41, "d", "18 neutrophil signatures in 72 tumors")
    # ---- e ----
    axe = fig.add_axes([0.735, 0.075, 0.195, 0.305])
    ne = s140[s140["named_parent"] != "epithelial"].copy(); ne["pct_epi_100"] = to_pct(ne["pct_epi_leads"].values)
    sc = axe.scatter(ne["pct_epi_100"], ne["depmap_epi_med_mean_log2"], c=ne["diff_med_pct_pos_minus_neg"], cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=0.18), s=11, edgecolors="#333333", linewidths=0.3, zorder=4)
    cax = fig.add_axes([0.94, 0.095, 0.012, 0.19]); cb = fig.colorbar(sc, cax=cax); cb.set_ticks([-0.3, -0.15, 0, 0.15]); cb.set_ticklabels(["−0.3", "−.15", "0", ".15"]); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=S_TICK, length=2, width=0.5)
    fig.text(0.995, 0.295, "GeoMx\n" + r"PanCK$^{+}$ −" + "\n" + r"PanCK$^{-}$", fontsize=S_NOTE, ha="right", va="bottom", color=DARK, linespacing=1.05)
    callouts(axe, ne, "pct_epi_100", "depmap_epi_med_mean_log2", {"3CA_Fib_MP6_CellCycle": ("Fib cell cycle", (44, 7.9), "right"), "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr", (40, 6.9), "right"),
             "NeutIFN-15": ("NeutIFN-15", (90, 4.1), "right"), "Fibroblast S05": ("EcoTyper Fib S05", (90, 0.35), "right")})
    axe.set_xlim(-4, 92); axe.set_ylim(-0.35, 8.3); axe.set_xticks([0, 25, 50, 75])
    axe.set_xlabel("Tumors led by epithelial/\nmalignant cells, scRNA-seq (%)"); axe.set_ylabel("Expression in epithelial cancer\n" + r"cell lines, $\log_2$(1 + TPM)")
    ftitle(fig, 0.635, 0.41, "e", "Cell lines and intact tissue agree")
    return fig


def make_fig2():
    fig = plt.figure(figsize=(W, 8.4))
    # ---- a heatmap ----
    axh = fig.add_axes([0.185, 0.472, 0.265, 0.468])
    rows = [(g, s, l) for g, lst in HEAT for s, l in lst]
    mat = np.full((len(rows), len(COLS)), np.nan); tags = [["" for _ in COLS] for _ in rows]
    for ri, (_, sig, _) in enumerate(rows):
        ss = pat[pat["signature"] == sig]
        for ci, (_, tis, canc) in enumerate(COLS):
            g = ss[(ss["tissue"] == tis) & (ss["cancer"] == canc)]
            if len(g) == 0: continue
            mat[ri, ci] = 100 * g["parent_leads"].mean()
            if mat[ri, ci] < 50:
                npar = g[~g["parent_leads"].astype(bool)]["leading_lineage"]
                if len(npar): tags[ri][ci] = TAG.get(npar.mode().iloc[0], "")
    im = axh.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    for ri in range(len(rows)):
        for ci in range(len(COLS)):
            if tags[ri][ci]: axh.text(ci, ri, tags[ri][ci], ha="center", va="center", fontsize=S_NOTE, color="#333333")
    axh.axvline(1.5, color="white", lw=2.2); axh.axvline(5.5, color=DARK, ls=(0, (3, 2)), lw=0.7)
    r0 = 0
    for g, lst in HEAT:
        r1 = r0 + len(lst)
        if r1 < len(rows): axh.axhline(r1 - 0.5, color="white", lw=1.6)
        axh.text(len(COLS) - 0.35, (r0 + r1 - 1) / 2, g, fontsize=S_NOTE, ha="left", va="center", color=DARK, rotation=0 if len(lst) > 1 or True else 0)
        r0 = r1
    axh.set_xticks(range(len(COLS))); axh.set_xticklabels([c[0] for c in COLS], rotation=90, fontsize=S_TICK)
    axh.set_yticks(range(len(rows))); axh.set_yticklabels([r[2] for r in rows], fontsize=S_NOTE)
    for lab, r in zip(axh.get_yticklabels(), rows):
        if r[1] in ("NeutIFN-15", "Fibroblast S05"): lab.set_fontweight("bold")
    axh.tick_params(length=0); [sp.set_visible(False) for sp in axh.spines.values()]
    axh.text(0.5, -0.9, "Blood", fontsize=S_NOTE, ha="center", va="bottom", color=DARK); axh.text(6.5, -0.9, "Tumors", fontsize=S_NOTE, ha="center", va="bottom", color=DARK)
    cax = fig.add_axes([0.03, 0.352, 0.135, 0.011]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_ticks([0, 50, 100]); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=S_TICK, length=2, width=0.5); cax.set_title("Specimens led by\nnamed lineage (%)", fontsize=S_NOTE, loc="left", pad=3, linespacing=1.0)
    fig.text(0.185, 0.353, "Letter: most frequent leader where the named\nlineage leads in <50% of specimens. E, epithelial/\nmalignant; M, myeloid; S, stroma; T, T/NK;\nB, B/plasma; N, neutrophil; O, other", fontsize=S_NOTE, ha="left", va="center", color=DARK, linespacing=1.05)
    ftitle(fig, 0.02, 0.972, "a", "Leadership of 26 signatures across blood and nine cancers")
    print("heatmap sample: TLS/B bladder", round(mat[[r[1] for r in rows].index("TLS / B-cell"), 9], 1), "melanoma", round(mat[[r[1] for r in rows].index("TLS / B-cell"), 7], 1))
    # ---- b GeoMx ----
    axg = fig.add_axes([0.735, 0.722, 0.25, 0.218]); mm = master.set_index("signature"); yg = np.arange(len(MIRROR))[::-1]
    axg.axvline(0, color=DARK, lw=0.6)
    for i, (sk, lbl, col) in enumerate(MIRROR):
        val = float(mm.loc[sk, "diff_med_pct_pos_minus_neg"]); npos = int(mm.loc[sk, "n_patients_panck_pos_gt_neg_pct"])
        axg.barh(yg[i], val, height=0.72, color=col, edgecolor="none")
        axg.text(val + (0.008 if val >= 0 else -0.008), yg[i], f"{npos if val >= 0 else 10 - npos}/10", va="center", ha="left" if val >= 0 else "right", fontsize=S_NOTE, color=DARK)
    axg.set_yticks(yg); axg.set_yticklabels([m[1] for m in MIRROR], fontsize=S_NOTE); axg.tick_params(axis="y", length=0)
    axg.set_xlim(-0.50, 0.27); axg.set_xticks([-0.4, -0.2, 0, 0.2]); axg.set_xticklabels(["−0.4", "−0.2", "0", "0.2"]); axg.set_ylim(-0.7, len(MIRROR) - 0.3)
    axg.set_xlabel(PCK + " percentile")
    axg.text(-0.485, 10.5, "non-epithelial\nstate lists", fontsize=S_NOTE, color=RUST, ha="left", va="center", linespacing=1.0)
    axg.text(0.02, 4, "stromal/myeloid\nanchors", fontsize=S_NOTE, color=TEAL, ha="left", va="center", linespacing=1.0)
    axg.text(0.02, 1, "epithelial\nEMT lists", fontsize=S_NOTE, color=PLUM, ha="left", va="center", linespacing=1.0)
    ftitle(fig, 0.545, 0.972, "b", "Intact CRC tissue: enrichment flips both ways")
    # ---- c BRCA24 ----
    axc = fig.add_axes([0.64, 0.425, 0.215, 0.205]); axi = fig.add_axes([0.915, 0.425, 0.07, 0.205])
    b = brca[(brca["named_parent"] != "epithelial") & (brca["signature"] != "IFN-gamma-6")].copy()
    hsp = b["signature"].apply(lambda s: any(k in s for k in ("Tstr", "Stress", "HSP"))); ifn = b["signature"].apply(lambda s: ("IFN" in s or "Tisg" in s) and not any(k in s for k in ("Tstr", "Stress", "HSP"))); oth = ~hsp & ~ifn
    x = 100 * b["brca_sc_par_mol_share"]; y = b["rho_bulk_vs_parent_frac"]; rho_c = spearmanr(x, y, nan_policy="omit").statistic
    axc.axhline(0, color="#888888", ls=":", lw=0.6)
    axc.scatter(x[oth], y[oth], s=9, color="#8FA9BF", edgecolors="white", linewidths=0.3); axc.scatter(x[ifn], y[ifn], s=13, color=GOLD, edgecolors="#333333", linewidths=0.35, zorder=4)
    axc.scatter(x[hsp], y[hsp], s=15, marker="s", color=RUST, edgecolors="#333333", linewidths=0.35, zorder=5)
    axc.set_xlim(-4, 104); axc.set_ylim(-0.42, 0.72); axc.set_xticks([0, 50, 100]); axc.set_yticks([-0.4, 0, 0.4]); axc.set_yticklabels(["−0.4", "0", "0.4"])
    axc.set_xlabel("Named-lineage share in matched\nscRNA-seq, eq. (1) (%)"); axc.set_ylabel(r"$\rho$, bulk score vs" + "\nnamed-lineage fraction")
    axc.text(0.97, 0.05, rf"$\rho$ = {rho_c:.2f}", transform=axc.transAxes, fontsize=S_NOTE, ha="right", va="bottom", color=DARK)
    rngc = np.random.default_rng(3)
    for ii, (msk, col, mk) in enumerate([(oth, "#8FA9BF", "o"), (ifn, GOLD, "o"), (hsp, RUST, "s")]):
        v = b.loc[msk, "rho_bulk_vs_scAll"].dropna().values
        axi.scatter(ii + rngc.uniform(-0.2, 0.2, len(v)), v, s=6, color=col, marker=mk, edgecolors="white" if ii == 0 else "#333333", linewidths=0.25, zorder=3)
        axi.plot([ii - 0.3, ii + 0.3], [np.median(v)] * 2, color=DARK, lw=1.3, zorder=5)
    axi.axhline(0, color="#888888", ls=":", lw=0.6); axi.set_xticks([0, 1, 2]); axi.set_xticklabels(["other", "IFN", "stress"], rotation=90); axi.set_xlim(-0.6, 2.6); [t.set_color(c) for t, c in zip(axi.get_xticklabels(), ["#5F7F9B", "#B07B12", RUST])]
    axi.set_ylim(-0.25, 0.95); axi.set_yticks([0, 0.4, 0.8]); axi.set_ylabel(r"$\rho$, bulk vs scRNA score", labelpad=1); axi.tick_params(axis="y", pad=1.5)
    ftitle(fig, 0.545, 0.655, "c", "24 breast tumors with matched bulk RNA-seq")
    print("c: n", len(b), "rho", round(rho_c, 3), "| groups n:", int(oth.sum()), int(ifn.sum()), int(hsp.sum()), "| HSP median bulk-vs-sc rho", round(float(b.loc[hsp, "rho_bulk_vs_scAll"].median()), 2))
    # ---- d purity ----
    axd = fig.add_axes([0.085, 0.062, 0.385, 0.215]); tcga["sc_epi_100"] = to_pct(tcga["sc_pct_epi_leads"].values)
    tne = tcga[tcga["in_fig2d_single_lineage_nonepi"].astype(bool)]; tmap = tcga.set_index("signature")
    axd.axhline(0, color="#888888", ls=":", lw=0.6)
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = tne[tne["design_category"] == dt]; axd.scatter(sub["sc_epi_100"], sub["tcga22_rho_pur"], s=10, c=DT_COLORS[dt], edgecolors="white", linewidths=0.3, zorder=4)
    emt = tcga[tcga["signature"] == "3CA_Cancer_MP12_EMTI"]; axd.scatter(emt["sc_epi_100"], emt["tcga22_rho_pur"], s=22, marker="D", color="white", edgecolors=DARK, linewidths=0.8, zorder=6)
    rho_d = spearmanr(tne["sc_epi_100"], tne["tcga22_rho_pur"]).statistic
    for sk, (lbl, (xt, yt), ha) in {"Fibroblast S05": ("EcoTyper Fib S05", (86, 0.36), "right"), "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr", (86, -0.05), "right"), "3CA_Cancer_MP12_EMTI": ("3CA cancer EMT-I (epithelial list)", (16, -0.73), "left")}.items():
        axd.annotate(lbl, xy=(float(tmap.loc[sk, "sc_epi_100"]), float(tmap.loc[sk, "tcga22_rho_pur"])), xytext=(xt, yt), fontsize=S_NOTE, ha=ha, va="center", color=DARK,
                     arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=2), zorder=7)
    axd.set_xlim(-4, 90); axd.set_ylim(-0.80, 0.44); axd.set_yticks([-0.6, -0.3, 0, 0.3]); axd.set_yticklabels(["−0.6", "−0.3", "0", "0.3"])
    axd.set_xlabel("Tumors led by epithelial/malignant cells, scRNA-seq (%)"); axd.set_ylabel(r"$\rho$, score vs DNA tumor purity")
    axd.legend(handles=[Line2D([0], [0], marker="o", ls="", markerfacecolor=DT_COLORS[dt], markeredgecolor="white", markersize=4, label=DT_SHORT[dt]) for dt in DT_ORDER], loc="upper left", fontsize=S_NOTE, handlelength=0.8)
    axd.text(0.97, 0.05, rf"$\rho$ = {rho_d:.2f}", transform=axd.transAxes, fontsize=S_NOTE, ha="right", va="bottom", color=DARK)
    ftitle(fig, 0.02, 0.295, "d", "TCGA: epithelial-led lists track tumor purity")
    # ---- e leukocyte ----
    axe = fig.add_axes([0.60, 0.062, 0.385, 0.215]); tim = tcga[tcga["in_fig2e_single_lineage_immune"].astype(bool)]; imap = tim.set_index("signature")
    axe.axhline(0, color="#888888", ls=":", lw=0.6)
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = tim[tim["design_category"] == dt]; axe.scatter(sub["sc_epi_100"], sub["tcga22_rho_meth_leuk"], s=10, c=DT_COLORS[dt], edgecolors="white", linewidths=0.3, zorder=4)
    rho_e = spearmanr(tim["sc_epi_100"], tim["tcga22_rho_meth_leuk"]).statistic
    for sk, (lbl, (xt, yt), ha) in {"Bagaev_T_cells": ("Bagaev T cells", (44, 0.80), "left"), "NeutIFN-15": ("NeutIFN-15", (52, 0.52), "left"), "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr", (66, 0.20), "left"),
                                    "NeuMap_hPreNeu_cycle_top20": ("NeuMap hPreNeu-cycle", (46, -0.27), "right")}.items():
        axe.annotate(lbl, xy=(float(imap.loc[sk, "sc_epi_100"]), float(imap.loc[sk, "tcga22_rho_meth_leuk"])), xytext=(xt, yt), fontsize=S_NOTE, ha=ha, va="center", color=DARK,
                     arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=2), zorder=7)
    axe.set_xlim(-4, 90); axe.set_ylim(-0.36, 0.88); axe.set_yticks([-0.3, 0, 0.3, 0.6]); axe.set_yticklabels(["−0.3", "0", "0.3", "0.6"])
    axe.set_xlabel("Tumors led by epithelial/malignant cells, scRNA-seq (%)"); axe.set_ylabel(r"$\rho$, score vs DNA-methylation" + "\nleukocyte fraction")
    axe.text(0.97, 0.05, rf"$\rho$ = −{abs(rho_e):.2f}", transform=axe.transAxes, fontsize=S_NOTE, ha="right", va="bottom", color=DARK)
    ftitle(fig, 0.545, 0.295, "e", "TCGA: immune lists lose leukocyte tracking")
    print("d: n", len(tne), "rho", round(rho_d, 3), "| e: n", len(tim), "rho", round(rho_e, 3))
    return fig


def make_fig3():
    fig = plt.figure(figsize=(W, 5.9))
    # ---- a ----
    axa = fig.add_axes([0.255, 0.665, 0.225, 0.255])
    rows = [("All held-out pairs\n(n = 1,260; AUC)", [sens.loc["9c_all_1260", f"auc_{k}"] for k in ("univ", "nnls", "medratio", "exact")]),
            ("Signatures that switch\nbetween cancers (656; AUC)", [sens.loc["9c_prospective_train8_switchers", f"auc_{k}"] for k in ("univ", "nnls", "medratio", "exact")]),
            ("Matched breast bulk\n(24 tumors; AUC)", [float(br24.loc[k, "auc"]) for k in ("universal", "nnls", "medratio", "exact")]),
            ("Abundance ranking\n(77 switchers; accuracy)", [0.5, float(l2_9["acc_all_nnls"].mean()), float(l2_9["acc_all_medratio"].mean()), float(l2_9["acc_all_exact"].mean())])]
    axa.axvline(0.5, color="#888888", ls=":", lw=0.6)
    for i, (lab, vals) in enumerate(rows):
        y = len(rows) - 1 - i; axa.plot([min(vals), max(vals)], [y, y], color="#BBBBBB", lw=0.8, zorder=1)
        for (k, _, col, mk), v in zip(METH, vals):
            axa.scatter([v], [y], s=20, marker=mk, color="white" if (i == 3 and k == "univ") else col, edgecolors=col, linewidths=0.9, zorder=4)
    axa.set_yticks(range(len(rows))[::-1]); axa.set_yticklabels([r[0] for r in rows], fontsize=S_NOTE, linespacing=1.0); axa.tick_params(axis="y", length=0)
    axa.set_xlim(0.44, 1.01); axa.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); axa.set_ylim(-0.6, len(rows) - 0.4); axa.set_xlabel("Discrimination of cohort leadership")
    axa.legend(handles=[Line2D([0], [0], marker=mk, ls="", markerfacecolor=col, markeredgecolor=col, markersize=4, label=lab) for _, lab, col, mk in METH],
               loc="upper left", bbox_to_anchor=(-1.08, -0.27), ncol=2, fontsize=S_NOTE, handlelength=0.8, columnspacing=1.0)
    ftitle(fig, 0.02, 0.955, "a", "Predicting the leading lineage in held-out cancers")
    print("a:", [(r[0].split("\n")[0], [round(float(v), 3) for v in r[1]]) for r in rows])
    # ---- b ----
    axb = fig.add_axes([0.60, 0.69, 0.385, 0.23])
    tiers = ["GREEN","AMBER","RED"]
    outcomes = pd.read_table(DATA/"validation/Fig_3b_cohort_outcomes.tsv").set_index("tier").loc[tiers]
    for t in tiers:
        g=loco[loco.tl_exact == t]
        assert len(g)==outcomes.loc[t,"n"] and (g.true_pct_leads>=.5).sum()==outcomes.loc[t,"lead"]
    for j,(key,label,col) in enumerate([("lead","Leads",TEAL),("majority","Rank >50%",RUST),("molecule_majority","RNA >50%",BLUE)]):
        ctr=np.arange(3)+(j-1)*.247
        heights=100*outcomes[key]/outcomes.n
        axb.bar(ctr,heights,width=.229,color=col,edgecolor="none",label=label)
        for p,v,num in zip(ctr,heights,outcomes[key]):
            axb.text(p,v+1.4,str(num),ha="center",va="bottom",color=DARK,fontsize=S_NOTE)
    axb.set_xticks(range(3))
    axb.set_xticklabels([f"{name}\n{cond}\n(n = {n})" for name,cond,n in zip(tiers,["≥50%","20 to <50%","<20%"],outcomes.n)],fontsize=S_NOTE,linespacing=1.03)
    for lab,t in zip(axb.get_xticklabels(),tiers):lab.set_color({"GREEN":"#0B5F5B","AMBER":"#9A6B00","RED":"#A33E2A"}[t])
    axb.set(ylim=(0,108),yticks=[0,25,50,75,100],xlim=(-.5,2.5),ylabel="Predictions meeting criterion (%)")
    axb.legend(loc="upper center",bbox_to_anchor=(.5,-.358),ncol=3,fontsize=S_NOTE,columnspacing=1.25,handlelength=.95,handleheight=.75)
    ftitle(fig,0.535,0.955,"b","Leading and majority contributions by tier")
    print("b: outcomes by predicted tier",outcomes.to_dict("index"))
    # ---- c ----
    axc = fig.add_axes([0.085, 0.09, 0.34, 0.385]); yt = loco["true_faithful_ge50"].values
    CUR = [("share_hat_exact", TEAL, "-", 1.5, "target scRNA-seq composition"), ("tr_bal_leads_univ", GOLD, "-", 1.1, "signature reference only"), ("share_hat_nnls", PLUM, "--", 1.0, "bulk NNLS composition"), ("share_hat_medratio", "#457B9D", "-.", 1.0, "bulk median-ratio composition")]
    axc.plot([0, 1], [0, 1], color="#BBBBBB", ls=":", lw=0.6); hs = []
    for colname, col, ls, lw, lab in CUR:
        fx, ty = roc_xy(yt, loco[colname].values); a = auc_rank(yt, loco[colname].values)
        hs.append(axc.plot(fx, ty, color=col, ls=ls, lw=lw, label=f"{lab}: {a:.3f}", zorder=5 if colname == "share_hat_exact" else 4)[0])
    for thr, t, off, ha in [(0.50, "GREEN", (0.05, -0.05), "left"), (0.20, "AMBER", (0.05, -0.06), "left")]:
        pred = loco["share_hat_exact"].values >= thr; tp, fp = pred[yt == 1].mean(), pred[yt == 0].mean()
        axc.scatter([fp], [tp], s=22, color=TIER[t], edgecolors="white", linewidths=0.7, zorder=7)
        axc.annotate(f"share ≥{int(thr * 100)}%", xy=(fp, tp), xytext=(fp + off[0], tp + off[1]), fontsize=S_NOTE, ha=ha, va="top", color=DARK, arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=0, shrinkB=2))
    axc.set_xlim(-0.02, 1.01); axc.set_ylim(-0.02, 1.02); axc.set_xticks([0, 0.5, 1]); axc.set_yticks([0, 0.5, 1]); axc.set_xlabel("False-positive rate"); axc.set_ylabel("True-positive rate")
    axc.legend(handles=hs, loc="lower right", fontsize=S_NOTE, title="ROC-AUC, 1,260 held-out pairs", title_fontsize=S_NOTE, alignment="left", handlelength=1.6)
    ftitle(fig, 0.02, 0.51, "c", "Leave-one-cancer-out discrimination")
    # ---- d ----
    axd = fig.add_axes([0.60, 0.09, 0.385, 0.385])
    grp = [("10 carcinomas in\nthe scRNA atlas", t30[(t30["group"] == "Epithelial_carcinoma") & (t30["seen_in_9sc"])]), ("12 carcinomas\nnot in the atlas", t30[(t30["group"] == "Epithelial_carcinoma") & (~t30["seen_in_9sc"])]),
           ("7 non-epithelial\ncancers", t30[(t30["group"] != "Epithelial_carcinoma") & (~t30["seen_in_9sc"])])]
    MD = [("tpm_medr_excl_lk", "sigorigin median ratio", TEAL, "o"), ("tpm_qseq_lk", "quanTIseq", GOLD, "s"), ("tpm_epic_mrna_lk", "EPIC", RUST, "^")]
    rngd = np.random.default_rng(11); axd.axhline(0, color="#888888", ls=":", lw=0.6)
    for gi, (glab, sub) in enumerate(grp):
        for mi, (colname, mlab, col, mk) in enumerate(MD):
            xx = gi + (mi - 1) * 0.26; v = sub[colname].dropna().values
            axd.scatter(xx + rngd.uniform(-0.07, 0.07, len(v)), v, s=8, marker=mk, color=col, edgecolors="white", linewidths=0.25, alpha=0.9, zorder=3)
            axd.plot([xx - 0.1, xx + 0.1], [np.median(v)] * 2, color=DARK, lw=1.3, zorder=5)
    axd.set_xticks(range(3)); axd.set_xticklabels([g[0] for g in grp], fontsize=S_NOTE, linespacing=1.0); axd.set_xlim(-0.55, 2.55); axd.set_ylim(-0.35, 1.0); axd.set_yticks([0, 0.4, 0.8])
    axd.set_ylabel(r"$\rho$, estimated immune content vs" + "\nDNA-methylation leukocyte fraction")
    axd.legend(handles=[Line2D([0], [0], marker=mk, ls="", markerfacecolor=col, markeredgecolor="white", markersize=4.5, label=lab) for _, lab, col, mk in MD], loc="lower left", fontsize=S_NOTE, handlelength=0.8, ncol=3, columnspacing=0.9)
    ftitle(fig, 0.535, 0.51, "d", "Bulk-only composition estimates in TCGA")
    e22 = t30[t30["group"] == "Epithelial_carcinoma"]
    print("d medians (Len-TPM):", {g[0].replace("\n", " "): {m[1]: round(float(g[1][m[0]].median()), 3) for m in MD} for g in grp}, "| 22 carcinomas:", {m[1]: round(float(e22[m[0]].median()), 3) for m in MD}, "| n per group", [len(g[1]) for g in grp])
    print("d min value:", round(float(t30[[m[0] for m in MD]].min().min()), 3))
    return fig


def make_fig4():
    fig = plt.figure(figsize=(W, 6.7))
    # ---- a: counts + dumbbell ----
    axn = fig.add_axes([0.225, 0.905, 0.29, 0.028]); cls = pr_sum["strict_class"].value_counts()
    segs = [("Pass_within_parent_corr_screen", TEAL), ("Fail_within_parent_corr_screen", AMBERC), ("Still_RED_rare_lineage", RUST), ("Already_pure_rare_anchor", "#4F5B62"), ("Unrescuable_no_core", "#C9CED3")]
    left = 0
    for k, col in segs:
        n = int(cls.get(k, 0)); axn.barh([0], [n], left=left, color=col, edgecolor="white", linewidth=0.6, height=0.9)
        axn.text(left + n / 2, 0, str(n), ha="center", va="center", fontsize=S_NOTE, color="white" if col != "#C9CED3" else DARK); left += n
    axn.set_xlim(0, left); axn.axis("off"); axn.text(-1.0, 0, f"{left} failing signatures", ha="right", va="center", fontsize=S_NOTE, color=DARK)
    print("a counts:", {k: int(cls.get(k, 0)) for k, _ in segs}, "total", left)
    axa = fig.add_axes([0.225, 0.515, 0.29, 0.355]); pm = pr_sum.set_index("signature"); yp = np.arange(len(HERO))[::-1]
    axa.axvline(50, color="#888888", ls=":", lw=0.6)
    for i, (sk, lbl, cat) in enumerate(HERO):
        r = pm.loc[sk]; o = 100 * float(r["orig_pct_leads_paired"]); p = 100 * float(r["pruned_pct_leads_paired"]) if pd.notna(r["pruned_pct_leads_paired"]) else np.nan
        if cat != "none" and np.isfinite(p):
            axa.annotate("", xy=(p, yp[i]), xytext=(o, yp[i]), arrowprops=dict(arrowstyle="-|>", color=CATC[cat], lw=1.0, shrinkA=2, shrinkB=0, mutation_scale=6))
            axa.scatter([o], [yp[i]], s=13, facecolors="white", edgecolors="#555555", linewidths=0.7, zorder=5)
        else:
            axa.scatter([o], [yp[i]], s=13, facecolors="white", edgecolors="#555555", linewidths=0.7, zorder=5); axa.scatter([o], [yp[i]], s=14, marker="x", color="#555555", linewidths=0.7, zorder=6)
    axa.set_yticks(yp); axa.set_yticklabels([h[1] for h in HERO], fontsize=S_NOTE); axa.tick_params(axis="y", length=0)
    for lab, h in zip(axa.get_yticklabels(), HERO):
        if h[0] in ("NeutIFN-15", "Fibroblast S05"): lab.set_fontweight("bold")
    for ysep in (8.5, 4.5, 3.5): axa.axhline(ysep, color="#DDDDDD", lw=0.5)
    for ytxt, txt, col in [(9, "screen passed", TEAL), (5, "screen failed", AMBERC), (4, "share still <20%", RUST), (1.5, "no core of ≥5\nspecific genes", "#555555")]:
        axa.text(101, ytxt, txt, fontsize=S_NOTE, color=col, ha="right", va="center", linespacing=1.0)
    axa.set_xlim(-2, 102); axa.set_ylim(-0.7, len(HERO) - 0.3); axa.set_xticks([0, 25, 50, 75, 100]); axa.set_xlabel("Held-out tumors led by named lineage (%)\nbefore (○) and after pruning")
    ftitle(fig, 0.02, 0.958, "a", "Gene pruning in the initial 65-list screen")
    # ---- b: paired purification ----
    nev = pr_val[pr_val["named_parent"] != "epithelial"]; neg = pr_gmx[pr_gmx["named_parent"] != "epithelial"]
    PAN4 = [([0.645, 0.745, 0.125, 0.165], nev["depmap_orig_log2"].values, nev["depmap_pruned_log2"].values, "Expression in epithelial\ncell lines", "down"),
            ([0.86, 0.745, 0.125, 0.165], neg["orig_panck_diff_pct"].values, neg["pruned_panck_diff_pct"].values, "Epithelial enrichment,\nCRC GeoMx", "down"),
            ([0.645, 0.515, 0.125, 0.165], pr_val["imv_anchor_orig_rho"].values, pr_val["imv_anchor_pruned_rho"].values, r"$\rho$ with lineage anchor," + "\nIMvigor210", "up"),
            ([0.86, 0.515, 0.125, 0.165], pr_val["brca24_bulk_orig_rho"].values, pr_val["brca24_bulk_pruned_rho"].values, r"$\rho$ with lineage fraction," + "\nbreast bulk", "up")]
    for rect, ov, pv, ttl, good in PAN4:
        ax = fig.add_axes(rect); mk = np.isfinite(ov) & np.isfinite(pv); ov, pv = ov[mk], pv[mk]; pw = wilcoxon(ov, pv).pvalue
        for a_, b_ in zip(ov, pv):
            ok = (b_ > a_) if good == "up" else (b_ < a_); ax.plot([0, 1], [a_, b_], color=TEAL if ok else "#B8C0C8", lw=0.5, alpha=0.75, zorder=2)
        ax.scatter(np.zeros(len(ov)), ov, s=5, facecolors="white", edgecolors="#555555", linewidths=0.5, zorder=3); ax.scatter(np.ones(len(pv)), pv, s=5, color=TEAL, zorder=4)
        ax.plot([0, 1], [np.median(ov), np.median(pv)], color=DARK, lw=1.4, zorder=6)
        ax.set_xlim(-0.25, 1.25); ax.set_xticks([0, 1]); ax.set_xticklabels(["before", "after"]); ax.set_title(ttl, fontsize=S_NOTE, loc="left", pad=3, linespacing=1.0)
        lo, hi = min(ov.min(), pv.min()), max(ov.max(), pv.max()); pad = 0.08 * (hi - lo); ax.set_ylim(lo - pad, hi + pad); ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        print(f"b {ttl.splitlines()[0]}: n={len(ov)} median {np.median(ov):.3f} -> {np.median(pv):.3f}, Wilcoxon P={pw:.2g}")
    ftitle(fig, 0.56, 0.958, "b", "Selected cores in four assays")
    # ---- c: deconvolution by tier ----
    tiers = ["GREEN", "AMBER", "RED"]; TLAB = {"GREEN": "#0B5F5B", "AMBER": "#9A6B00", "RED": "#A33E2A"}
    for rect, (c0, c1), ylab, yl in [([0.085, 0.10, 0.185, 0.265], ("par_epi_direct", "par_epi_bp_gibbs"), "Recovery of named-lineage\n" + r"signal, partial $\rho$", (-0.78, 1.05)),
                                     ([0.345, 0.10, 0.185, 0.265], ("abs_bleed_direct", "abs_bleed_bp_gibbs"), "Residual epithelial signal,\n" + r"|partial $\rho$|", (-0.03, 1.0))]:
        ax = fig.add_axes(rect)
        for ti, t in enumerate(tiers):
            g = dec_g[dec_g["tl"] == t]
            for mi, (colname, fc) in enumerate([(c0, "white"), (c1, TIER[t])]):
                v = g[colname].dropna().values; x0 = ti + (mi - 0.5) * 0.36
                bp = ax.boxplot([v], positions=[x0], widths=0.28, patch_artist=True, showfliers=True, flierprops=dict(marker="o", markersize=1.6, markerfacecolor="#777777", markeredgecolor="none"), medianprops=dict(color=DARK, lw=1.2), whiskerprops=dict(color="#555555", lw=0.6),
                                capprops=dict(color="#555555", lw=0.6), boxprops=dict(linewidth=0.7, edgecolor=TIER[t], facecolor=fc))
                if fc != "white": bp["boxes"][0].set_alpha(0.75)
            if "par_epi" in c0: print(f"c {t}: n={len(g)} recovery {g[c0].median():.3f}->{g[c1].median():.3f}; |bleed| {g['abs_bleed_direct'].median():.3f}->{g['abs_bleed_bp_gibbs'].median():.3f}")
        if yl[0] < 0: ax.axhline(0, color="#888888", ls=":", lw=0.6)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n(n = {int((dec_g['tl'] == t).sum())})" for t in tiers], fontsize=S_NOTE, linespacing=1.0)
        for lab, t in zip(ax.get_xticklabels(), tiers): lab.set_color(TLAB[t])
        ax.set_xlim(-0.55, 2.55); ax.set_ylim(*yl); ax.set_ylabel(ylab); ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
        if "par_epi" in c0:
            fig.legend(handles=[Patch(facecolor="white", edgecolor="#555555", label="direct bulk score"), Patch(facecolor="#777777", edgecolor="#555555", label="BayesPrism (native)")], loc="lower left", bbox_to_anchor=(0.08, 0.366), fontsize=S_NOTE, handlelength=0.9, handleheight=0.8, ncol=2, columnspacing=1.2)
    ftitle(fig, 0.02, 0.41, "c", "Recovery and residual signal by measured share")
    # ---- d: neutrophil signatures ----
    axd = fig.add_axes([0.635, 0.10, 0.35, 0.265])
    nd = dec_g[dec_g["named_parent"] == "Neutrophil"].groupby("signature")[["med_mol_share", "par_epi_direct", "par_epi_bp_gibbs", "abs_bleed_direct", "abs_bleed_bp_gibbs"]].median().reset_index()
    axd.axhline(0, color="#888888", ls=":", lw=0.6)
    for _, r in nd.iterrows():
        xm = 100 * r["med_mol_share"]; t = "GREEN" if xm >= 50 else ("AMBER" if xm >= 20 else "RED")
        axd.plot([xm, xm], [r["par_epi_direct"], r["par_epi_bp_gibbs"]], color=TIER[t], lw=0.9, zorder=3)
        axd.scatter([xm], [r["par_epi_direct"]], s=11, facecolors="white", edgecolors="#555555", linewidths=0.6, zorder=4); axd.scatter([xm], [r["par_epi_bp_gibbs"]], s=14, color=TIER[t], edgecolors="white", linewidths=0.3, zorder=5)
    nmp = nd.set_index("signature")
    for sk, (lbl, (xt, yt), ha) in {"Bagaev_Neutrophil_signature": ("Bagaev neutrophil", (80, 0.95), "right"), "NeutIFN-15": ("NeutIFN-15", (15, 0.97), "left"), "NeuMap_hPreNeu_cycle_top20": ("NeuMap hPreNeu-cycle", (4, -0.52), "left")}.items():
        axd.annotate(lbl, xy=(100 * float(nmp.loc[sk, "med_mol_share"]), float(nmp.loc[sk, "par_epi_bp_gibbs"])), xytext=(xt, yt), fontsize=S_NOTE, ha=ha, va="center", color=DARK, arrowprops=dict(arrowstyle="-", color="#444444", lw=0.5, shrinkA=1, shrinkB=2), zorder=7)
    axd.set_xlim(-3, 92); axd.set_ylim(-0.65, 1.05); axd.set_xticks([0, 20, 50, 80]); axd.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    axd.set_xlabel("Neutrophil share of signature transcripts, eq. (1) (%)"); axd.set_ylabel("Recovery of neutrophil signal,\n" + r"partial $\rho$ (○ direct, ● BayesPrism)")
    ftitle(fig, 0.56, 0.41, "d", "18 neutrophil signatures")
    print("d: n sigs", len(nd), "| NeutIFN-15 share", round(100 * float(nmp.loc["NeutIFN-15", "med_mol_share"]), 1), "bleed", round(float(nmp.loc["NeutIFN-15", "abs_bleed_direct"]), 2), "->", round(float(nmp.loc["NeutIFN-15", "abs_bleed_bp_gibbs"]), 2),
          "| Bagaev", round(float(nmp.loc["Bagaev_Neutrophil_signature", "par_epi_direct"]), 2), "->", round(float(nmp.loc["Bagaev_Neutrophil_signature", "par_epi_bp_gibbs"]), 2))
    return fig


def make_fig5():
    fig = plt.figure(figsize=(W, 5.75)); rng = np.random.default_rng(5)
    # ---- a ----
    axa = fig.add_axes([0.075, 0.655, 0.25, 0.245])
    mes = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other"}; melg = {"Skin", "Eye", "Testis"}
    de = dm[~dm["OncotreeLineage"].isin(mes | melg)]; dmes = dm[dm["OncotreeLineage"].isin(mes)]
    ga = [(f"Epithelial\nlines\n(n = {len(de)})", de), (f"Breast\nxenografts\n(n = {len(pdx)})", pdx), (f"Sarcoma/CNS\nlines\n(n = {len(dmes)})", dmes)]
    for i, (_, d) in enumerate(ga):
        for j, (sk, _, col, _) in enumerate(SIG3[:2]):
            v = d[f"{sk}__mean_log2p1"].values
            bp = axa.boxplot([v], positions=[i + (j - 0.5) * 0.36], widths=0.3, patch_artist=True, showfliers=True, flierprops=dict(marker="o", markersize=1.2, markerfacecolor=col, markeredgecolor="none", alpha=0.5),
                             medianprops=dict(color=DARK, lw=1.2), whiskerprops=dict(color="#555555", lw=0.6), capprops=dict(color="#555555", lw=0.6), boxprops=dict(linewidth=0.6, edgecolor="#444444", facecolor=col))
            bp["boxes"][0].set_alpha(0.8)
        print(f"a {ga[i][0].splitlines()[0]}: S05>S03 in {100 * (d['Fibroblast S05__mean_log2p1'].values > d['Fibroblast S03__mean_log2p1'].values).mean():.1f}% (n={len(d)})")
    axa.set_xticks(range(3)); axa.set_xticklabels([g[0] for g in ga], fontsize=S_NOTE, linespacing=1.0); axa.set_xlim(-0.55, 2.55); axa.set_ylim(0, None); axa.set_ylabel(r"Mean expression, $\log_2$(1 + TPM)")
    axa.legend(handles=[Patch(facecolor=RUST, alpha=0.8, label="EcoTyper Fib S05"), Patch(facecolor=TEAL, alpha=0.8, label="EcoTyper Fib S03")], loc="upper left", fontsize=S_NOTE, handlelength=0.9, handleheight=0.8, ncol=2, columnspacing=0.9, bbox_to_anchor=(-0.02, 1.16))
    ftitle(fig, 0.02, 0.958, "a", "Cancer models without fibroblasts")
    # ---- b ----
    axb = fig.add_axes([0.42, 0.655, 0.215, 0.245]); gp = geomx_pat[geomx_pat.mapping_mode == "strict_frozen"]; axb.axhline(0, color="#888888", ls=":", lw=0.6)
    for i, (sk, lab, col, mk) in enumerate(SIG3):
        pv = gp[gp.signature == sk].pivot(index="patient", columns="mask", values="median_midrank_pct"); d_ = (pv["PanCK+"] - pv["PanCK-"]).to_numpy()
        axb.scatter(i + rng.uniform(-0.16, 0.16, len(d_)), d_, s=11, marker=mk, color=col, edgecolors="white", linewidths=0.3, zorder=4); axb.plot([i - 0.26, i + 0.26], [np.median(d_)] * 2, color=DARK, lw=1.3, zorder=5)
        print(f"b {lab}: {int((d_ > 0).sum())}/{len(d_)} patients PanCK+ > PanCK-; median {np.median(d_):+.3f}")
    axb.set_xticks(range(3)); axb.set_xticklabels(["Fib S05", "Fib S03", "Pan-F-\nTBRS"], fontsize=S_NOTE, linespacing=1.0); [t.set_color(c) for t, c in zip(axb.get_xticklabels(), [RUST, TEAL, BLUE])]; axb.set_xlim(-0.55, 2.55)
    axb.set_ylim(-0.36, 0.12); axb.set_yticks([-0.3, -0.2, -0.1, 0, 0.1]); axb.set_yticklabels(["−0.3", "−0.2", "−0.1", "0", "0.1"]); axb.set_ylabel(PCK + " percentile")
    ftitle(fig, 0.355, 0.958, "b", "Intact CRC, 10 patients")
    # ---- c ----
    axc = fig.add_axes([0.745, 0.655, 0.24, 0.245]); pats = ["P1CRC", "P2CRC", "P5CRC"]
    for sk, lab, col, mk in SIG3:
        pv = vis5[vis5.signature == sk].pivot(index="patient", columns="category", values="mol_share").loc[pats] * 100
        for p in pats: axc.plot([0, 1], [pv.loc[p, "epithelial_singlet"], pv.loc[p, "fibroblast_singlet"]], color=col, lw=0.9, marker=mk, markersize=3.2, markeredgecolor="white", markeredgewidth=0.3, zorder=4)
        print(f"c {lab}: epithelial {pv['epithelial_singlet'].min():.1f}-{pv['epithelial_singlet'].max():.1f}%, fibroblast {pv['fibroblast_singlet'].min():.1f}-{pv['fibroblast_singlet'].max():.1f}%")
    axc.set_xticks([0, 1]); axc.set_xticklabels(["epithelial\nbins", "fibroblast\nbins"], fontsize=S_NOTE, linespacing=1.0); axc.set_xlim(-0.95, 1.3); axc.set_ylim(0, 90); [axc.text(-0.1, yy, tt, fontsize=S_NOTE, color=cc, ha="right", va="center") for yy, tt, cc in [(70, "Fib S05", RUST), (21, "Pan-F-TBRS", BLUE), (6, "Fib S03", TEAL)]]; axc.set_yticks([0, 25, 50, 75]); axc.set_ylabel("Share of signature UMIs (%)")
    ftitle(fig, 0.665, 0.958, "c", "Visium HD, 3 CRC sections")
    # ---- d ----
    axd = fig.add_axes([0.205, 0.20, 0.30, 0.31]); studies = ["Mariathasan", "Kim", "Braun", "Zhao", "Gide", "Liu", "Hugo", "Van Allen", "Riaz"]
    lab_ct = {"Mariathasan": "IMvigor210 (urothelial)", "Kim": "Kim (gastric)", "Braun": "Braun (renal)", "Zhao": "Zhao (glioblastoma)", "Gide": "Gide (melanoma)", "Liu": "Liu (melanoma)", "Hugo": "Hugo (melanoma)", "Van Allen": "Van Allen (melanoma)", "Riaz": "Riaz (melanoma)"}
    sp = m3[m3.scoring == "pct"].set_index("study").loc[studies]; yd = np.arange(len(studies))[::-1]; axd.axvline(0, color="#888888", ls=":", lw=0.6)
    for y in yd: axd.plot([-0.7, 1.0], [y, y], color="#EEEEEE", lw=0.5, zorder=0)
    axd.scatter(sp["rho_S03_vs_PanFTBRS"], yd, s=16, marker="s", color=TEAL, edgecolors="white", linewidths=0.3, zorder=4, label="Fib S03 vs Pan-F-TBRS")
    axd.scatter(sp["rho_S05_vs_S03"], yd, s=16, marker="o", color=RUST, edgecolors="white", linewidths=0.3, zorder=4, label="Fib S05 vs Fib S03")
    axd.scatter(sp.iloc[:3]["rho_S05_vs_Epi4"], yd[:3], s=17, marker="D", facecolors="white", edgecolors=RUST, linewidths=0.9, zorder=5, label="Fib S05 vs epithelial keratins (carcinomas)")
    axd.set_yticks(yd); axd.set_yticklabels([lab_ct[s] for s in studies], fontsize=S_NOTE); axd.tick_params(axis="y", length=0); axd.set_xlim(-0.7, 1.0); axd.set_ylim(-0.6, len(studies) - 0.4)
    axd.set_xticks([-0.5, 0, 0.5, 1.0]); axd.set_xticklabels(["−0.5", "0", "0.5", "1"]); axd.set_xlabel(r"Within-cohort Spearman $\rho$ between bulk scores")
    axd.legend(loc="upper left", bbox_to_anchor=(-0.66, -0.2), fontsize=S_NOTE, handlelength=0.8, ncol=1)
    ftitle(fig, 0.02, 0.54, "d", "Nine pretreatment bulk cohorts (n = 819)")
    print("d medians: S03-PanF", round(float(sp["rho_S03_vs_PanFTBRS"].median()), 3), "S05-S03", round(float(sp["rho_S05_vs_S03"].median()), 3), "S05-Epi4 carcinomas", [round(float(v), 3) for v in sp.iloc[:3]["rho_S05_vs_Epi4"]])
    # ---- e ----
    axe = fig.add_axes([0.65, 0.145, 0.335, 0.35])
    lcm = pd.read_table(DATA/"validation/Fig_5e_microdissection.tsv")
    assert lcm.patient_id.is_unique and len(lcm)==123
    axe.axhline(0,color="#888888",ls=":",lw=.65)
    jitter=np.random.default_rng(123)
    for i,(sk,lab,col,mk) in enumerate(SIG3):
        v=lcm[sk].to_numpy()
        assert np.isfinite(v).all() and (v>0).sum()==[123,0,1][i]
        # Fixed local jitter separates patients, with no displacement of their score.
        axe.scatter(i+jitter.uniform(-.215,.215,len(v)),v,s=8.6,marker=mk,color=col,alpha=.82,linewidths=.28,edgecolor="white",zorder=4)
        axe.plot([i-.265,i+.265],[np.median(v)]*2,color=DARK,lw=1.3,zorder=6)
        axe.text(i,.201,f"{(v>0).sum()}/{len(v)}",ha="center",va="bottom",fontsize=S_NOTE,color=DARK)
        print(f"e {lab} positive {(v>0).sum()} / {len(v)} median {np.median(v):+.5f}")
    axe.set_xticks(range(3))
    axe.set_xticklabels(["Fib S05","Fib S03","Pan-F-TBRS"],fontsize=S_NOTE)
    for lab,c in zip(axe.get_xticklabels(),[RUST,TEAL,BLUE]):lab.set_color(c)
    axe.set(xlim=(-.5,2.5),ylim=(-.39,.262),yticks=[-.3,-.2,-.1,0,.1,.2],ylabel="Epithelial − stromal percentile")
    ftitle(fig,.56,.54,"e","Microdissected pancreatic tumors (n = 123)")
    return fig


def make_fig6():
    fig = plt.figure(figsize=(W, 7.5)); INK = "#37474F"
    # ---- a ----
    ax = fig.add_axes([0.082, 0.74, 0.225, 0.195])
    gb = [("Colorectal\n(n = 11)", d1["b CRC source"].iloc[:, 1:3].to_numpy() * 100), ("Lung\n(n = 5)", d1["c NSCLC source"].iloc[:, 1:3].to_numpy() * 100), ("Bladder, CD45$^{+}$\n(n = 15)", d1["d bladder source"].iloc[:, 1:3].to_numpy() * 100)]
    for i, (lbl, arr) in enumerate(gb):
        x0, x1 = i - 0.17, i + 0.17
        for r in arr: ax.plot([x0, x1], [r[0], r[1]], color="#B0BEC5", lw=0.5, zorder=1)
        ax.scatter(np.full(len(arr), x0), arr[:, 0], s=9, facecolors="white", edgecolors=INK, linewidths=0.6, zorder=3); ax.scatter(np.full(len(arr), x1), arr[:, 1], s=9, color=INK, edgecolors="white", linewidths=0.25, zorder=3)
        ax.plot([x0 - 0.1, x0 + 0.1], [np.median(arr[:, 0])] * 2, color=DARK, lw=1.3, zorder=4); ax.plot([x1 - 0.1, x1 + 0.1], [np.median(arr[:, 1])] * 2, color=DARK, lw=1.3, zorder=4)
        print(f"a {lbl.splitlines()[0]}: median blood {np.median(arr[:, 0]):.1f}% -> tissue {np.median(arr[:, 1]):.1f}%; pairs falling {int((arr[:, 1] < arr[:, 0]).sum())}/{len(arr)}")
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in gb], fontsize=S_NOTE, linespacing=1.0); ax.set_xlim(-0.55, 2.55); ax.set_ylim(-3, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Neutrophil share of\nNeutIFN-15 transcripts (%)")
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, markersize=3.5, label="blood"), Line2D([0], [0], marker="o", ls="", markerfacecolor=INK, markeredgecolor=INK, markersize=3.5, label="tumor or tissue")],
              loc="upper left", bbox_to_anchor=(-0.02, 1.14), fontsize=S_NOTE, ncol=2, handlelength=0.8, columnspacing=1.0)
    ax2 = fig.add_axes([0.375, 0.74, 0.115, 0.195]); ax2.axhline(0, color="#888888", ls=":", lw=0.6)
    for j, (grp, fc) in enumerate([("Observed", INK), ("RNA matched", "white")]):
        z = d1["e median and intervals"].query("quantity==@grp").set_index("cohort").loc[["CRC", "NSCLC"]]; med = z.median_difference_pp
        ax2.errorbar(np.arange(2) + [-0.15, 0.15][j], med, yerr=[med - z.lower_95_percentile_pp, z.upper_95_percentile_pp - med], fmt="o", color=INK, mfc=fc, mec=INK, ms=3.6, lw=0.7, capsize=0, zorder=3)
        print(f"a2 {grp}:", {c: round(float(v), 1) for c, v in med.items()})
    ax2.set_xlim(-0.55, 1.55); ax2.set_xticks([0, 1]); ax2.set_xticklabels(["CRC", "lung"]); ax2.set_ylim(-52, 88); ax2.set_yticks([0, 25, 50, 75]); ax2.set_ylabel("Blood − tumor (pp)", labelpad=1)
    ax2.text(0.5, 86, "observed", fontsize=S_NOTE, ha="center", va="top", color=DARK); ax2.text(0.5, -50, "paired logit\nmidpoint", fontsize=S_NOTE, ha="center", va="bottom", color=DARK, linespacing=1.0)
    ftitle(fig, 0.02, 0.965, "a", "NeutIFN-15 in paired blood and tissue")
    # ---- b ----
    axb = fig.add_axes([0.585, 0.74, 0.205, 0.195]); auth = paired6[paired6.label_rule == "author"]
    for lin, col, off, lab in [("epithelium", RUST, -0.05, "epithelial"), ("neutrophil", TEAL, 0.05, "neutrophil")]:
        vals = auth.pivot(index="patient", columns="assay", values="fraction_from_" + lin)[["Xenium", "BD_Rhapsody"]] * 100
        sel = nuc6[(nuc6.compartment == "nuclear") & (nuc6.probe == "four_probes") & (nuc6.assignment == ("author_epithelium" if lin == "epithelium" else "author_neutrophil"))].set_index("patient")
        vals.insert(0, "Nuclear", 100 * sel.share)
        for _, row in vals.iterrows(): axb.plot(np.arange(3) + off, row, color=col, lw=0.45, alpha=0.5, marker="o", markersize=1.8, markeredgewidth=0)
        axb.plot(np.arange(3) + off, vals.median(), color=col, lw=1.5, marker="s", ms=3.4, mec="white", mew=0.4, zorder=5)
        print(f"b {lab}: medians nuclear/all/digest {[round(float(v), 1) for v in vals.median()]} (n={len(vals)})")
    axb.text(0.03, 91, "epithelial", fontsize=S_NOTE, color=RUST, ha="left", va="center"); axb.text(0.03, 9, "neutrophil", fontsize=S_NOTE, color=TEAL, ha="left", va="center")
    axb.set_xlim(-0.3, 2.3); axb.set_ylim(-3, 100); axb.set_yticks([0, 25, 50, 75, 100]); axb.set_xticks([0, 1, 2]); axb.set_xticklabels(["Xenium,\nnuclear", "Xenium,\nall", "dissociated\ncells"], fontsize=S_NOTE, linespacing=1.0)
    axb.set_ylabel("Share of four-probe\nsignal (%)")
    axv = fig.add_axes([0.875, 0.74, 0.11, 0.195])
    for p in vis6.index:
        v = 100 * vis6.loc[p, ["share_xenium4", "share_other11", "share_panel15"]].astype(float); axv.plot(np.arange(3), v, marker="o", ms=3.0, lw=0.8, color=RUST, mec="white", mew=0.3)
    print("b Visium HD epithelial share all 15:", [round(100 * float(v), 1) for v in vis6["share_panel15"]])
    axv.set_xticks([0, 1, 2]); axv.set_xticklabels(["4", "11", "15"]); axv.set_xlim(-0.4, 2.4); axv.set_ylim(-3, 100); axv.set_yticks([0, 25, 50, 75, 100]); axv.set_xlabel("panel genes"); axv.set_ylabel("Epithelial share,\nVisium HD (%)", labelpad=1)
    ftitle(fig, 0.515, 0.965, "b", "Xenium (4 genes) and Visium HD (15 genes)")
    # ---- c ----
    axc = fig.add_axes([0.215, 0.44, 0.255, 0.20]); pre = pv6[pv6.timepoint.eq("PRE")].copy()
    pre["label"] = pre.study.replace({"Mariathasan": "IMvigor210"}) + " (" + pre.cancer.map(CANC) + ")"
    sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values("measured_Neut_IFN15"); ys = np.arange(len(sc)) + 1.6; pool = re6[re6.omitted_study.eq("none")].set_index("measure").loc["Neut_IFN15"]
    axc.axvline(0.5, color="#888888", ls=":", lw=0.6)
    for yv, (_, r) in zip(ys, sc.iterrows()):
        axc.plot([r.ci_low_Neut_IFN15, r.ci_high_Neut_IFN15], [yv, yv], color=TEAL, lw=0.8, zorder=2); axc.scatter([r.measured_Neut_IFN15], [yv], s=13, color=TEAL, edgecolors="white", linewidths=0.3, zorder=3)
        axc.scatter([r.published_Neut_IFN15], [yv], marker="D", s=13, facecolors="white", edgecolors=DARK, linewidths=0.8, zorder=4)
        axc.text(1.24, yv, f"{int(r.n_patients)}", fontsize=S_NOTE, ha="right", va="center", color=DARK)
    axc.plot([pool.pi_low, pool.pi_high], [0, 0], color=TEAL, lw=0.8, zorder=2)
    axc.add_patch(matplotlib.patches.Polygon([[pool.ci_low, 0], [pool.pooled, 0.36], [pool.ci_high, 0], [pool.pooled, -0.36]], closed=True, fc=TEAL, ec="none", zorder=3))
    axc.axhline(0.8, color="#CCCCCC", lw=0.5); axc.text(1.24, 0, f"{int(sc.n_patients.sum())}", fontsize=S_NOTE, ha="right", va="center", color=DARK); axc.text(1.24, ys[-1] + 0.95, "n", fontsize=S_NOTE, ha="right", va="center", color=DARK, style="italic")
    axc.set_yticks([0] + list(ys)); axc.set_yticklabels(["Random-effects summary"] + list(sc.label), fontsize=S_NOTE); axc.tick_params(axis="y", length=0)
    axc.set_xlim(0.18, 1.26); axc.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0]); axc.set_ylim(-0.7, ys[-1] + 1.3); axc.set_xlabel("NeutIFN-15 AUC, response vs non-response")
    axc.legend(handles=[Line2D([0], [0], marker="o", color=TEAL, lw=0.8, markersize=3.5, markeredgecolor="white", label="measured per patient (95% CI)"), Line2D([0], [0], marker="D", ls="", markerfacecolor="white", markeredgecolor=DARK, markersize=3.5, label="published, simulated profiles")],
               loc="upper left", bbox_to_anchor=(-0.84, -0.21), fontsize=S_NOTE, ncol=2, handlelength=1.2, columnspacing=1.0)
    ftitle(fig, 0.02, 0.676, "c", "Patient-level scoring in nine cohorts")
    gap = (sc.published_Neut_IFN15 - sc.measured_Neut_IFN15)
    print(f"c: k={len(sc)} n={int(sc.n_patients.sum())} pooled {pool.pooled:.3f} ({pool.ci_low:.3f}-{pool.ci_high:.3f}); published range {sc.published_Neut_IFN15.min():.3f}-{sc.published_Neut_IFN15.max():.3f}; median gap {gap.median():.3f} range {gap.min():.3f}-{gap.max():.3f}; published mean {sc.published_Neut_IFN15.mean():.3f}")
    # ---- d ----
    axd = fig.add_axes([0.705, 0.44, 0.28, 0.20]); rngd = np.random.default_rng(7); axd.axvline(0, color="#888888", ls=":", lw=0.6)
    RC = [("ISG_RS", "ISG.RS"), ("ISG_RS_disjoint", "ISG.RS, no shared genes"), ("IFNG_GS_disjoint", "IFNG.GS, no shared genes"), ("IFNg_6", "IFN-γ-6"), ("NeuAbundance", "Neutrophil abundance")]
    for i, (k, l) in enumerate(RC[::-1]):
        sub = pcor[pcor.comparator.eq(k)]; axd.scatter(sub.rho, i + rngd.uniform(-0.16, 0.16, len(sub)), s=10, color=BLUE, edgecolors="white", linewidths=0.3, zorder=3)
        axd.plot([sub.rho.median()] * 2, [i - 0.3, i + 0.3], color=DARK, lw=1.3, zorder=5); print(f"d {l}: median rho {sub.rho.median():.3f} (k={len(sub)})")
    axd.set_yticks(range(len(RC))); axd.set_yticklabels([l for _, l in RC[::-1]], fontsize=S_NOTE); axd.tick_params(axis="y", length=0); axd.set_xlim(-0.3, 1.02); axd.set_xticks([0, 0.5, 1.0]); axd.set_xticklabels(["0", "0.5", "1"])
    axd.set_ylim(-0.6, len(RC) - 0.4); axd.set_xlabel(r"Spearman $\rho$ with bulk NeutIFN-15")
    ftitle(fig, 0.515, 0.676, "d", "The bulk score tracks interferon programs")
    # ---- e ----
    axe = fig.add_axes([0.085, 0.07, 0.40, 0.225]); q = runs6[(runs6.level == "bulk") & (runs6.dispersion == "estimate")]
    zz = np.linspace(-4, 9, 400); axe.plot(zz, _norm.cdf(zz), color=DARK, lw=1.0, zorder=1); axe.axhline(0.5, color="#888888", ls=":", lw=0.6)
    SP = [("permutation", "#9AA5AB", "o", 6, "label permutations"), ("size_scan", BLUE, "^", 9, "subsamples"), ("assigned_bulk_AUC", GOLD, "s", 9, "designs with set AUC"), ("observed", RUST, "D", 20, "observed labels")]
    for an, col, mk, s_, lab in SP:
        w = q[q.analysis == an]; axe.scatter(w.z_fixed, w.auc_NeutIFN15, s=s_, color=col, marker=mk, linewidths=0.3, edgecolors="white", label=f"{lab} ({len(w)})" if an != "observed" else lab, zorder=5 if an == "observed" else 3)
    rho_z = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy="omit")[0]
    axe.set_xlim(-4, 9); axe.set_ylim(-0.03, 1.05); axe.set_yticks([0, 0.5, 1]); axe.set_xticks([-4, 0, 4, 8]); axe.set_xticklabels(["−4", "0", "4", "8"]); axe.set_xlabel(r"Welch $z$ of measured group means"); axe.set_ylabel("AUC on simulated profiles")
    axe.text(5.0, 0.91, r"$\Phi(z)$, eq. (2)", fontsize=S_NOTE, ha="left", va="top", color="black")
    axe.legend(loc="lower right", fontsize=S_NOTE, handlelength=0.8, title="IMvigor210 designs", title_fontsize=S_NOTE, alignment="left")
    print(f"e: designs {len(q)} rho {rho_z:.2f}; permutations span {q[q.analysis == 'permutation'].auc_NeutIFN15.min():.3f}-{q[q.analysis == 'permutation'].auc_NeutIFN15.max():.3f}; counts", q.analysis.value_counts().to_dict())
    axf = fig.add_axes([0.60, 0.07, 0.385, 0.225]); rng3 = np.random.default_rng(3); pos = 0; ticks = []
    for disp, dl in [("estimate", "group-estimate\nvariance"), ("patient", "patient\nvariance")]:
        for arm, fc in [("independent", RUST), ("all_gene_rank", "white")]:
            v = dobs6[(dobs6.dispersion == disp) & (dobs6.arm == arm)].auc.values
            axf.scatter(pos + rng3.uniform(-0.15, 0.15, len(v)), v, s=7, facecolors=fc, edgecolors=RUST, linewidths=0.5, zorder=3); axf.plot([pos - 0.27, pos + 0.27], [np.median(v)] * 2, color=DARK, lw=1.3, zorder=4)
            print(f"e2 {disp}/{arm}: median {np.median(v):.3f} (n={len(v)})"); pos += 1
        ticks.append((pos - 1.5, dl)); pos += 0.5
    axf.axhline(0.577, color=TEAL, lw=0.9, ls="--"); axf.text(-0.55, 0.585, "measured, 0.58", fontsize=S_NOTE, color=TEAL, ha="left", va="bottom")
    axf.set_xticks([t for t, _ in ticks]); axf.set_xticklabels([l for _, l in ticks], fontsize=S_NOTE, linespacing=1.0); axf.set_xlim(-0.6, 4.0); axf.set_ylim(0.45, 1.03); axf.set_yticks([0.5, 0.75, 1.0]); axf.set_ylabel("AUC on simulated profiles")
    axf.legend(handles=[Line2D([0], [0], marker="o", ls="", markerfacecolor=RUST, markeredgecolor=RUST, markersize=3.2, label="genes sampled independently"), Line2D([0], [0], marker="o", ls="", markerfacecolor="white", markeredgecolor=RUST, markersize=3.2, label="gene dependence restored")],
               loc="upper right", fontsize=S_NOTE, handlelength=0.8)
    ftitle(fig, 0.02, 0.322, "e", "Simulations from bulk group means in IMvigor210")
    return fig

if __name__ == "__main__":
    style()
    for stem, fn in [("Figure_1", make_fig1), ("Figure_2", make_fig2), ("Figure_3", make_fig3), ("Figure_4", make_fig4), ("Figure_5", make_fig5), ("Figure_6", make_fig6)]:
        finish(fn(), stem)
