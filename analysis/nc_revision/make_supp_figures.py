"""Supplementary Figures 1-20 at print size (183 mm wide; text >= 7 pt), revision 3.

Two kinds of figure:
  * Supplementary Figs. 1, 3, 4, 5 and 11-15 are drawn by the project's own functions
    (source code/nc_upgrade_20261205 and source code/second_paradigm_20261207), so the plotted values
    follow exactly the same code path as before; this script only intercepts the figure before it is
    written, applies the main-figure house style (fonts, sizes, palette, panel letters) and repairs the layout.
  * Supplementary Figs. 2, 6-10 and 16-20 are drawn here from the result tables under <project>/data.

Run:  python make_supp_figures.py [output_dir] [figure numbers ...]
Set NEUTIFN_ROOT to the project folder if the script is moved. Nothing outside output_dir is written.
"""
import importlib.util
import os
import sys
import warnings
from zipfile import ZipFile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.text import Text
from scipy.stats import mannwhitneyu, rankdata, spearmanr, wilcoxon

warnings.filterwarnings("ignore")

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[3]))
DATA = ROOT / "data"
SRC = ROOT / "source code"
PAN = DATA / "pan_literature_20261209" / "results"
FS = DATA / "figure_source"
P2 = DATA / "second_paradigm_20261207"
NCU = DATA / "nc_upgrade_20261205"
REV = DATA / "review_20261204"
OGS = DATA / "open_group_simulation"
_args = [a for a in sys.argv[1:] if not a.isdigit()] if Path(sys.argv[0]).name == Path(__file__).name else []
OUT = Path(os.environ.get("NEUTIFN_SUPP_OUT", _args[0] if _args else Path(__file__).resolve().parents[1] / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ house style (same as make_main_figures.py)
TEAL, RUST, GOLD, BLUE, PLUM, GREY, DARK = "#00798C", "#D1495B", "#EDAE49", "#30638E", "#7B5EA7", "#6C757D", "#1E252B"
SLATE, SAGE, SILVER, LTEAL, LRUST, MID = "#5C6B73", "#66A182", "#B8C0C8", "#A8DADC", "#E8B4BC", "#8A8F94"
TIER = {"GREEN": "#0B7A75", "AMBER": "#E3A21A", "RED": "#C8553D"}
LIN_ORDER = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
LIN_COLORS = dict(zip(LIN_ORDER, [TEAL, GOLD, RUST, BLUE, PLUM, SAGE, SILVER]))
W = 7.2
S_BASE, S_NOTE, S_TICK, S_LETTER = 8, 7, 7, 9
RC = {
    "font.family": ["sans-serif"], "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7.0,
    "axes.labelsize": 8.0, "axes.titlesize": 8.0, "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 4.0,
    "axes.labelpad": 2.5, "axes.linewidth": 0.6, "axes.spines.right": False, "axes.spines.top": False,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "legend.fontsize": 7.0, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.labelspacing": 0.25, "legend.borderaxespad": 0.2,
    "lines.linewidth": 1.0, "patch.linewidth": 0.6, "mathtext.default": "regular", "figure.facecolor": "white",
    "savefig.dpi": 600.0, "savefig.bbox": "standard", "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
}


def style():
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    matplotlib.rcParams.update(RC)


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


def finish(fig, n):
    stem = f"Supplementary_Figure_{n}"
    if n in (9,12,14,16):math_size(fig)
    if n == 14:
        for ax in fig.axes:
            if ax.get_xlabel().startswith("ISG.RS score") and ax.get_position().x1 > 0.9:
                ax.xaxis.label.set_x(0.47)
    if n in (5,15,18):
        for ax in fig.axes:
            legend=ax.get_legend()
            if legend is not None:
                for t in legend.get_texts():
                    if "Φ(z)" in t.get_text() or "1/√n" in t.get_text():
                        t.set_color("black")
    if n in [5,15,17,18,20]:clear_reference_guides(fig)
    fig.savefig(OUT / f"{stem}.png")
    fig.savefig(OUT / f"{stem}.svg")
    if os.environ.get('SIGORIGIN_QA_PDF'):fig.savefig(OUT/(stem+'.pdf'))
    print("saved", stem, "%.2f x %.2f in" % tuple(fig.get_size_inches()))
    return fig


def ptitle(ax, letter, title="", dx=None, dy=5.0):
    """Bold panel letter and regular-weight title on one line above the axes; dx (points) is the letter's offset from the axes' left edge."""
    dx = -30.0 if dx is None else dx
    a = ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                    fontsize=S_LETTER, fontweight="bold", ha="left", va="bottom", color=DARK, annotation_clip=False)
    a._is_letter = True
    if title:
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(dx + 13.0, dy + 0.4), textcoords="offset points",
                    fontsize=S_BASE, ha="left", va="bottom", color=DARK, annotation_clip=False)


def fmt_p(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return rf"{p / 10.0 ** e:.1f} \times 10^{{{e}}}"
    return f"{p:.3f}"


def mn(text):
    """Typographic minus for numbers placed in text."""
    return str(text).replace("-", "−")


def auc_rank(y, s):
    y = np.asarray(y).astype(int)
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------------ restyling of figures drawn by the original functions
OLD_TO_NEW = {"TEAL": TEAL, "RUST": RUST, "BLUE": BLUE, "GREY": MID, "GOLD": GOLD, "PLUM": PLUM, "LRUST": LRUST}
_MODS = {}


def _load(rel):
    """Import an original figure script without letting it write anything."""
    if rel in _MODS:
        return _MODS[rel]
    os.environ["NEUTIFN_ROOT"] = str(ROOT)
    os.environ["NEUTIFN_FIG_OUT"] = str(OUT)
    path = SRC / rel
    spec = importlib.util.spec_from_file_location("orig_" + path.stem + "_" + path.parent.name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in OLD_TO_NEW.items():
        if hasattr(mod, k):
            setattr(mod, k, v)
    _MODS[rel] = mod
    return mod


def draw_original(rel, func):
    """Call an original make_* function under the house style; return (figure, [(axes, letter), ...])."""
    mod = _load(rel)
    style()
    got, tags = [], []
    mod.save_fig = lambda fig, stem: got.append(fig)
    mod.tag = lambda ax, letter, *a, **k: tags.append((ax, letter))
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        getattr(mod, func)()
    assert len(got) == 1, f"{func} produced {len(got)} figures"
    return got[0], tags


def restyle(fig, tags, width=W, height=None, letter_dx=None, title_pad=7.0):
    """House style for a figure drawn by an original function: size, type ladder, panel letter and title on one line."""
    w, h = fig.get_size_inches()
    fig.set_size_inches(width, height if height else h * width / w)
    for t in fig.findobj(Text):
        fs = t.get_fontsize()
        if fs < 7.0:
            t.set_fontsize(7.0)
        elif 7.0 < fs < 7.75:
            t.set_fontsize(7.0)
        elif 7.75 <= fs < 8.6:
            t.set_fontsize(8.0)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax, letter in tags:
        tl = ax._left_title if ax._left_title.get_text() else ax.title
        for other in (ax.title, ax._left_title, ax._right_title):
            other.set_fontweight("normal")
            other.set_fontsize(S_BASE)
            other.set_color(DARK)
        left = min(ax.get_tightbbox(rend, bbox_extra_artists=[]).x0, ax.bbox.x0) if letter_dx is None else ax.bbox.x0 + letter_dx * fig.dpi / 72.0
        if tl.get_text():
            txt = tl.get_text()
            ax.title.set_text("")
            tl = ax.set_title(txt, loc="left", pad=title_pad, fontsize=S_BASE, fontweight="normal", color=DARK)
            fig.canvas.draw()
            x_ax = (left + 13.0 * fig.dpi / 72.0 - ax.bbox.x0) / ax.bbox.width
            tl.set_x(x_ax)
            fig.canvas.draw()
            x_disp, y_disp = tl.get_window_extent(rend).x0, tl.get_transform().transform(tl.get_position())[1]
            fx, fy = fig.transFigure.inverted().transform((left, y_disp))
        else:
            fx, fy = fig.transFigure.inverted().transform((left, ax.bbox.y1 + 5.0 * fig.dpi / 72.0))
        a = fig.text(fx, fy, letter, fontsize=S_LETTER, fontweight="bold", ha="left", va="baseline", color=DARK)
        a._is_letter = True
    return fig


def grids(fig):
    """Top-level GridSpecs of a figure in order of creation."""
    out = []
    for ax in fig.axes:
        ss = ax.get_subplotspec()
        if ss is None:
            continue
        gs = ss.get_topmost_subplotspec().get_gridspec()
        if all(gs is not g for g in out):
            out.append(gs)
    return out


def regrid(fig, i=0, **kw):
    """Move the i-th GridSpec (left, right, top, bottom, wspace, hspace in figure fractions)."""
    grids(fig)[i].update(**kw)


NCU_SUPP = "nc_upgrade_20261205/make_supp_figures.py"
NCU_MAIN = "nc_upgrade_20261205/make_main_figures.py"
P2_FIGS = "second_paradigm_20261207/make_fig8_and_sfigs.py"


# ------------------------------------------------------------------ Supplementary Figure 1
def sfig1():
    fig, tags = draw_original(NCU_SUPP, "make_sfig1")
    a, b, c, d = [ax for ax, _ in tags]
    regrid(fig, left=0.15, right=0.98, top=0.94, bottom=0.085, wspace=0.42, hspace=0.38)
    c.set_ylim(-0.2, 1.38)
    c.set_yticks([0, 0.5, 1.0])
    c.legend(loc="upper left", handlelength=1.0, borderaxespad=0.1)
    restyle(fig, tags, height=6.0)
    return finish(fig, 1)


def _wrapped(n, rel, func, **kw):
    fig, tags = draw_original(rel, func)
    restyle(fig, tags, **kw)
    return finish(fig, n)


# ------------------------------------------------------------------ Supplementary Figure 3
def sfig3():
    fig, tags = draw_original(NCU_SUPP, "make_sfig3")
    a, b, c, d, e, f = [ax for ax, _ in tags]
    lin = [TEAL, SILVER, SAGE, GOLD, PLUM, RUST, BLUE]  # drawn bottom-up: neutrophils, ILCs, stroma, other myeloid, B cells, epithelium, T cells
    pts = [c_ for c_ in a.collections if len(c_.get_offsets()) > 1]
    if len(pts) == len(lin):
        for coll, col in zip(pts, lin):
            coll.set_facecolor(col)
    e.set_xlim(e.get_xlim()[0], 10.4)
    e.legend(loc="center right", ncol=1, handletextpad=0.2, borderaxespad=0.1)
    restyle(fig, tags)
    return finish(fig, 3)


# ------------------------------------------------------------------ Supplementary Figure 4
def sfig4():
    fig, tags = draw_original(NCU_SUPP, "make_sfig4")
    d = tags[3][0]
    d.set_ylabel("Outcome-blind neutrophil estimate,\nNeutIFN-15 (GSVA)")
    for txt in d.texts:
        if "AUC neutrophil estimate" in txt.get_text():
            txt.set_text(txt.get_text().replace("AUC whole tumor", "Bulk AUC").replace("AUC neutrophil estimate", "Neutrophil AUC"))
    p = d.get_position()
    d.set_position([p.x0 + .007, p.y0, p.width - .007, p.height])
    restyle(fig, tags)
    return finish(fig, 4)


# ------------------------------------------------------------------ Supplementary Figure 5
def sfig5():
    fig, tags = draw_original(P2_FIGS, "make_upgraded_sfig5")
    a, b, c, d, e, f = [ax for ax, _ in tags]
    regrid(fig, top=0.965, bottom=0.055, hspace=0.50)
    a.legend(loc="upper left", bbox_to_anchor=(-0.378, -0.17), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0)
    e.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    restyle(fig, tags, height=9.0)
    e.set_xlim(-3,4.38)
    for tx in e.texts:
        if tx.get_text()=="IFN-γ-6":
            tx.set_position((3.20,.903)); tx.set_ha("left")
    for line in e.lines:
        xx,yy=map(np.asarray,line.get_data())
        if len(xx)>65 and np.isfinite(xx).all() and xx.min()<-3:
            keep=(xx>=-3)&(xx<=4.38)
            line.set_data(xx[keep],yy[keep])
    return finish(fig, 5)


# ------------------------------------------------------------------ Supplementary Figure 11
def sfig11():
    return _wrapped(11, NCU_SUPP, "make_sfig11")


# ------------------------------------------------------------------ Supplementary Figure 12
def sfig12():
    fig, tags = draw_original(P2_FIGS, "make_sfig12")
    c, d = tags[2][0], tags[3][0]
    y0, y1 = d.get_ylim()
    d.set_ylim(y0, y1 + 1.25 * np.sign(y1 - y0))
    d.legend(loc="upper right", handletextpad=0.2, borderaxespad=0.1)
    lo, hi = c.get_ylim()
    c.set_ylim(lo - 0.10 * (hi - lo), hi)
    restyle(fig, tags)
    return finish(fig, 12)


# ------------------------------------------------------------------ Supplementary Figure 13
def sfig13():
    fig, tags = draw_original(NCU_MAIN, "make_fig4")
    fig.subplots_adjust(left=0.125, right=0.98, bottom=0.07, top=0.95, wspace=0.68, hspace=0.88)
    restyle(fig, tags, height=6.7)
    return finish(fig, 13)


# ------------------------------------------------------------------ Supplementary Figure 14
def sfig14():
    return _wrapped(14, NCU_MAIN, "make_fig6")


# ------------------------------------------------------------------ Supplementary Figure 15
def _strips(ax, series, rng, obs_color=DARK):
    """Horizontal jittered strips with quartile box and median; one labelled row per series, first on top."""
    n = len(series)
    for i, (lab, v, obs, c, tc) in enumerate(series):
        y = n - 1 - i
        ax.scatter(v, y + rng.uniform(-0.16, 0.16, len(v)), s=2.5, color=c, alpha=0.8, lw=0, zorder=2)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(Rectangle((q1, y - 0.22), q3 - q1, 0.44, fill=False, ec=DARK, lw=0.7, zorder=3))
        ax.plot([q2, q2], [y - 0.22, y + 0.22], color=DARK, lw=1.2, zorder=3)
        if obs is not None:
            ax.scatter(obs, y, marker="D", s=20, color=obs_color, edgecolor="white", lw=0.5, zorder=4)
        ax.text(0.0, y + 0.37, lab, fontsize=S_NOTE, color=tc, va="bottom", ha="left")
    ax.axvline(0.5, color="#999999", ls=":", lw=0.8, zorder=1)
    ax.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.38, n - 1 + 0.74)


OG_PAT, OG_PAT_T, OG_EST_RET, OG_PAT_RET = LRUST, "#B4697A", "#8E2C3B", "#C98694"


def _og_load():
    """Tables of the open response-group simulation in IMvigor210 (298 patients, 270 label designs)."""
    import json
    return dict(runs=pd.read_csv(OGS / "open_group_runs.tsv", sep="\t"), size=pd.read_csv(OGS / "open_group_size_summary.tsv", sep="\t"),
                con=pd.read_csv(OGS / "inputs" / "contrasts.tsv", sep="\t"), pj=json.loads((OGS / "open_patient_neutrophil.json").read_text()),
                dobs=pd.read_csv(REV / "mechanism" / "dependence_observed.tsv", sep="\t"), dperm=pd.read_csv(REV / "mechanism" / "dependence_permutation.tsv", sep="\t"))


def _og_sel(runs, level, disp, analysis):
    return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]


def _og_perm(ax, d, rng):
    """NeutIFN-15 AUC over 199 label permutations for measured patients and three simulations; returns the series and the measured permutations."""
    runs, con = d["runs"], d["con"]
    pm = con[con.analysis == "permutation"].fixed_bulk_auc.values
    series = [("Measured patients", pm, con[con.analysis == "observed"].fixed_bulk_auc.iloc[0], TEAL, TEAL)]
    for lab, lev, disp, c, tc in [("Bulk, patient CV", "bulk", "patient", OG_PAT, OG_PAT_T), ("Bulk, estimate CV", "bulk", "estimate", RUST, RUST),
                                  ("Neutrophil, estimate CV", "neutrophil", "estimate", PLUM, PLUM)]:
        series.append((lab, _og_sel(runs, lev, disp, "permutation").auc_NeutIFN15.values, _og_sel(runs, lev, disp, "observed").auc_NeutIFN15.iloc[0], c, tc))
    _strips(ax, series, rng)
    ax.set_xlabel("AUC, 199 label permutations")
    ax.scatter([], [], marker="D", s=20, color=DARK, edgecolor="white", lw=0.5, label="observed")
    ax.legend(loc="upper right", bbox_to_anchor=(1.04, 1.0), handletextpad=0.1, borderaxespad=0.0)
    return series, pm


def _og_precision(ax, d, top=3.9):
    """CV of the responder-group estimate and group difference, relative to n = 298, against 1/sqrt(n)."""
    ns = [25, 50, 100, 200, 298]
    size = d["size"]
    z = size[(size.level == "bulk") & (size.dispersion == "estimate")].set_index("n").reindex(ns)
    nR = np.array([6, 11, 23, 46, 68])
    ax.plot(ns, np.sqrt(68 / nR), "--", color="#999999", lw=0.8, label="1/√n scaling")
    ax.plot(ns, z.cv_R_median.values / z.cv_R_median.loc[298], "o-", color=RUST, ms=3.8, lw=0.9, label="CV of group estimate")
    ax.plot(ns, z.diff_median.values / z.diff_median.loc[298], "s-", color=MID, ms=3.4, mfc="white", lw=0.9, label="Group difference")
    ax.set_xscale("log")
    ax.set(xticks=ns, xticklabels=[str(n) for n in ns], xlabel="Patients", ylabel="Relative to 298 patients", ylim=(0, top), yticks=[0, 1, 2, 3])
    ax.minorticks_off()
    ax.legend(loc="upper right", handlelength=1.6, borderaxespad=0.1)


def _og_phi(ax, d):
    """Simulated AUC (bulk, estimate CV) against the Welch z of the measured group means for all 270 designs, with the normal CDF."""
    from scipy.stats import norm
    runs = d["runs"]
    q = runs[(runs.level == "bulk") & (runs.dispersion == "estimate")]
    cols = {"permutation": SILVER, "size_scan": BLUE, "assigned_bulk_AUC": GOLD, "observed": DARK}
    labs = {"permutation": "Permutation", "size_scan": "Subsample", "assigned_bulk_AUC": "Known AUC", "observed": "Observed"}
    mks = {"permutation": "o", "size_scan": "^", "assigned_bulk_AUC": "s", "observed": "D"}
    zz = np.linspace(-4, 9, 400)
    ax.plot(zz, norm.cdf(zz), color=DARK, lw=0.9, zorder=1, label="Φ(z)")
    for an in ["permutation", "size_scan", "assigned_bulk_AUC", "observed"]:
        w = q[q.analysis == an]
        ax.scatter(w.z_fixed, w.auc_NeutIFN15, s=8 if an != "observed" else 20, color=cols[an], marker=mks[an], lw=0, label=labs[an], zorder=4 if an == "observed" else 2)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
    ax.axvline(0, color="#999999", ls=":", lw=0.8)
    rho = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy="omit")[0]
    ax.text(0.97, 0.62, f"ρ = {rho:.2f}", transform=ax.transAxes, va="center", ha="right", fontsize=S_NOTE)
    ax.set(xlim=(-4, 9), ylim=(-0.03, 1.03), yticks=[0, 0.5, 1], xticks=[-4, 0, 4, 8], xlabel="Welch z of measured group means", ylabel="Simulated AUC (bulk, estimate CV)")
    ax.legend(loc="lower right", handlelength=1.0, borderaxespad=0.1)


def _og_dependence(ax, d, rng):
    """Observed-label simulated AUC over 32 seeds with genes simulated independently or with their dependence retained."""
    dobs = d["dobs"]
    pos, centres = 0.0, []
    for disp, c, name in [("patient", OG_PAT, "Patient CV"), ("estimate", RUST, "Estimate CV")]:
        for arm, fc in [("independent", c), ("all_gene_rank", "white")]:
            v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values
            ec = OG_PAT_T if disp == "patient" else RUST
            ax.scatter(np.full(len(v), pos) + rng.uniform(-0.16, 0.16, len(v)), v, s=8, facecolor=fc, edgecolor=ec, lw=0.7, zorder=3)
            ax.plot([pos - 0.27, pos + 0.27], [np.median(v)] * 2, color=DARK, lw=1.1, zorder=4)
            ax.text(pos + 0.405, np.median(v) + (0.03 if arm == "all_gene_rank" and disp == "patient" else 0), f"{np.median(v):.3f}", ha="left", va="center", fontsize=S_NOTE)
            pos += 1
        centres.append((pos - 1.5, name))
        pos += 0.45
    ax.axhline(0.577, color=TEAL, lw=0.9, ls="--")
    ax.text(4.4, 0.56, "measured, 0.577", color=TEAL, fontsize=S_NOTE, ha="right", va="top")
    ax.scatter([], [], s=8, facecolor=GREY, edgecolor=GREY, lw=0.7, label="independent genes")
    ax.scatter([], [], s=8, facecolor="white", edgecolor=GREY, lw=0.7, label="dependence retained")
    ax.set(xticks=[c for c, _ in centres], xticklabels=[n for _, n in centres], ylim=(0.33, 1.03), yticks=[0.5, 0.75, 1.0], ylabel="Simulated AUC, observed labels", xlim=(-0.55, 4.9))
    ax.legend(loc="lower left", handletextpad=0.1, borderaxespad=0.1)


def sfig15():
    """Open response-group simulation in IMvigor210 (270 designs): same tables and statistics as the original make_fig2."""
    import json
    from scipy.stats import norm
    style()
    runs = pd.read_csv(OGS / "open_group_runs.tsv", sep="\t")
    size = pd.read_csv(OGS / "open_group_size_summary.tsv", sep="\t")
    con = pd.read_csv(OGS / "inputs" / "contrasts.tsv", sep="\t")
    pj = json.loads((OGS / "open_patient_neutrophil.json").read_text())
    dobs = pd.read_csv(REV / "mechanism" / "dependence_observed.tsv", sep="\t")
    dperm = pd.read_csv(REV / "mechanism" / "dependence_permutation.tsv", sep="\t")

    def sel(level, disp, analysis):
        return _og_sel(runs, level, disp, analysis)

    d_og = dict(runs=runs, size=size, con=con, pj=pj, dobs=dobs, dperm=dperm)
    PAT, PAT_T, EST_RET, PAT_RET = OG_PAT, OG_PAT_T, OG_EST_RET, OG_PAT_RET
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(W, 8.7))
    g1 = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.25, 0.95], left=0.285, right=0.985, top=0.957, bottom=0.735, wspace=0.42)
    g2 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.625, bottom=0.405, wspace=0.50)
    g3 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.295, bottom=0.062, wspace=0.50)

    # a: AUC with the observed response labels
    ax = fig.add_subplot(g1[0, 0])
    rows = [("Published (vendor Group mode)", 0.9681, None, DARK, "D", "white"),
            ("Simulated: neutrophil, estimate CV", sel("neutrophil", "estimate", "observed").auc_NeutIFN15.iloc[0], None, RUST, "o", RUST),
            ("Simulated: neutrophil, patient CV", sel("neutrophil", "patient", "observed").auc_NeutIFN15.iloc[0], None, RUST, "o", "white"),
            ("Simulated: bulk, estimate CV", sel("bulk", "estimate", "observed").auc_NeutIFN15.iloc[0], None, RUST, "s", RUST),
            ("Simulated: bulk, patient CV", sel("bulk", "patient", "observed").auc_NeutIFN15.iloc[0], None, RUST, "s", "white"),
            ("Patient level: open neutrophil estimate", pj["auc"], pj["ci"], TEAL, "o", "white"),
            ("Patient level: measured whole tumor", 0.5774, (0.504, 0.652), TEAL, "o", TEAL)]
    ax.axhspan(1.5, 5.5, color="#F7E1E4", alpha=0.6, lw=0, zorder=0)
    for i, (lab, v, ci, c, mk, fc) in enumerate(rows[::-1]):
        if ci is not None:
            ax.plot(ci, [i, i], color=c, lw=1.1)
        ax.scatter(v, i, marker=mk, s=24, facecolor=fc, edgecolor=c, lw=1.0, zorder=3)
        ax.text(v + (0.05 if v < 0.85 else -0.05), i + (0.238 if i in (1, 5) else 0.34), f"{v:.3f}", va="center", ha="left" if v < 0.85 else "right", fontsize=S_NOTE, color=DARK)
    ax.axvline(0.5, color="#999999", ls=":", lw=0.8)
    ax.text(0.63, 4.5, "NNLS zero-fit sign flip\n(|AUC − 0.5| ≈ 0.5)", va="center", ha="center", fontsize=S_NOTE, color="black", linespacing=1.15)
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(-0.03, 1.03), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel="AUC, observed labels")
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ptitle(ax, "a", "IMvigor210, observed labels", dx=-136)

    # b: label permutations
    ax = fig.add_subplot(g1[0, 1])
    series, pm = _og_perm(ax, d_og, rng)
    ptitle(ax, "b", "Random labels", dx=-6)

    # c: distance from 0.5
    ax = fig.add_subplot(g1[0, 2])
    for (lab, v, obs, c, tc), ls in zip(series, ["-", (0, (1, 1)), (0, (4, 1.5)), (0, (4, 1, 1, 1))]):
        d = np.sort(np.abs(np.asarray(v) - 0.5))
        ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=tc, lw=1.1, ls=ls)
    ax.set(xlim=(0, 0.5), ylim=(0, 1.01), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1], xlabel="|AUC − 0.5|", ylabel="Cumulative fraction")
    ax.set_xticklabels(["0", "0.25", "0.5"])
    ax.text(0.97, 0.05, "colours\nas in b", transform=ax.transAxes, ha="right", va="bottom", fontsize=S_NOTE, color=GREY)
    ptitle(ax, "c", "Distance from 0.5", dx=-30)

    # d: cohort size
    ns = [25, 50, 100, 200, 298]
    ax = fig.add_subplot(g2[0, 0])
    for lev, disp, c, lab, off, mk in [("measured", "fixed", TEAL, "Measured patients", -0.045, "o"), ("bulk", "patient", PAT, "Bulk, patient CV", 0.0, "s"),
                                       ("bulk", "estimate", RUST, "Bulk, estimate CV", 0.045, "D")]:
        z = size[(size.level == lev) & (size.dispersion == disp)].set_index("n").reindex(ns)
        xs = np.array(ns) * np.exp(off * 2)
        ax.errorbar(xs, z.auc_median.values, yerr=[z.auc_median.values - z.auc_min.values, z.auc_max.values - z.auc_median.values],
                    fmt=mk + "-", ms=3.3, lw=0.9, elinewidth=0.7, color=c, label=lab, capsize=0)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(-0.02, 1.03), yticks=[0, 0.5, 1], xlabel="Patients", ylabel="AUC (median, range)")
    ax.minorticks_off()
    ax.legend(loc="lower right", handlelength=0.9, handletextpad=0.3, borderaxespad=0.0, borderpad=0.1)
    ptitle(ax, "d", "Cohort size")

    # e: precision of the group estimate
    ax = fig.add_subplot(g2[0, 1])
    _og_precision(ax, d_og)
    ptitle(ax, "e", "Precision, not effect size")

    # f: profiles with a known patient-level AUC
    ax = fig.add_subplot(g2[0, 2])
    for disp, fc, off in [("estimate", RUST, -0.008), ("patient", "white", 0.008)]:
        q = sel("bulk", disp, "assigned_bulk_AUC")
        for t in [0.55, 0.65, 0.75]:
            v = q[np.isclose(q.target_auc, t)].auc_NeutIFN15.values
            ax.scatter(np.full(len(v), t + off) + rng.uniform(-0.004, 0.004, len(v)), v, s=7, facecolor=fc, edgecolor=RUST, lw=0.6, alpha=0.85)
            ax.plot([t + off - 0.012, t + off + 0.012], [np.median(v)] * 2, color=DARK, lw=1.0)
        ob = sel("bulk", disp, "observed").auc_NeutIFN15.iloc[0]
        ax.scatter(0.577 + off, ob, marker="D", s=14, facecolor=fc if fc == "white" else DARK, edgecolor=DARK, lw=0.9, zorder=4)
    ax.scatter([], [], s=7, facecolor=RUST, edgecolor=RUST, label="Bulk, estimate CV")
    ax.scatter([], [], s=7, facecolor="white", edgecolor=RUST, label="Bulk, patient CV")
    ax.scatter([], [], marker="D", s=14, facecolor="white", edgecolor=DARK, lw=0.9, label="Observed labels")
    ax.plot([0.5, 1], [0.5, 1], ls=":", color="#999999", lw=0.8)
    ax.set(xlim=(0.5, 0.8), ylim=(0.30, 1.03), xticks=[0.55, 0.65, 0.75], yticks=[0.4, 0.6, 0.8, 1.0], xlabel="Known patient-level AUC", ylabel="Simulated AUC")
    ax.legend(loc="lower right", handlelength=0.8, borderaxespad=0.1)
    ptitle(ax, "f", "Known patient-level AUC")

    # g: simulated AUC against the z statistic of the group means
    ax = fig.add_subplot(g3[0, 0])
    _og_phi(ax, d_og)
    ptitle(ax, "g", "Simulated AUC tracks z")

    # h: dependence between genes
    ax = fig.add_subplot(g3[0, 1])
    _og_dependence(ax, d_og, rng)
    ptitle(ax, "h", "Gene dependence")

    # i: permutation null with dependence retained
    ax = fig.add_subplot(g3[0, 2])

    def pv(disp, arm):
        return dperm[(dperm.dispersion == disp) & (dperm.arm == arm)].auc.values

    ser = [("Estimate CV, independent genes", pv("estimate", "independent"), None, RUST, RUST),
           ("Estimate CV, dependence retained", pv("estimate", "all_gene_rank"), None, EST_RET, EST_RET),
           ("Patient CV, independent genes", pv("patient", "independent"), None, PAT, PAT_T),
           ("Patient CV, dependence retained", pv("patient", "all_gene_rank"), None, PAT_RET, "#A9596A"),
           ("Measured patients", pm, None, TEAL, TEAL)]
    _strips(ax, ser, rng)
    ax.set_xlabel("AUC, 199 label permutations")
    ptitle(ax, "i", "Null, dependence retained", dx=-6)
    return finish(fig, 15)


# ------------------------------------------------------------------ shared drawing helpers for the redrawn figures
def paired_groups(ax, groups, c0=TEAL, c1=RUST, gap=0.44, ms=11):
    """Paired values for several groups: groups = [(label, left_values, right_values)], pairs in the same order.
    Thin lines join each pair, points are coloured by side, dark bars mark the medians."""
    for g, (lab, a, b) in enumerate(groups):
        a, b = np.asarray(a, float), np.asarray(b, float)
        x0, x1 = g - gap / 2, g + gap / 2
        for u, v in zip(a, b):
            ax.plot([x0, x1], [u, v], color=SILVER, lw=0.6, zorder=1)
        ax.scatter(np.full(len(a), x0), a, s=ms, color=c0, edgecolor="white", lw=0.3, zorder=3)
        ax.scatter(np.full(len(b), x1), b, s=ms, color=c1, edgecolor="white", lw=0.3, zorder=3)
        for x, v in ((x0, a), (x1, b)):
            ax.plot([x - 0.12, x + 0.12], [np.median(v)] * 2, color=DARK, lw=1.4, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)


def side_legend(ax, labels=("Blood", "Tumor"), colors=(TEAL, RUST), **kw):
    h = [Line2D([], [], marker="o", ls="", ms=4.5, mfc=c, mec="white", mew=0.3, label=l) for l, c in zip(labels, colors)]
    kw.setdefault("loc", "upper right")
    return ax.legend(handles=h, handletextpad=0.1, borderaxespad=0.1, **kw)


def forest(ax, y, est, lo, hi, color, marker="o", filled=True, ms=5):
    ax.plot([lo, hi], [y, y], color=color, lw=1.1, zorder=2, solid_capstyle="butt")
    ax.plot([est], [y], marker=marker, ms=ms, mfc=color if filled else "white", mec=color, mew=1.0, ls="", zorder=3)


# ------------------------------------------------------------------ Supplementary Figure 2
def sfig2():
    """Specimen and scoring sensitivities in additional clinical cohorts (source tables Supplementary_Figure_5a-f.tsv)."""
    style()
    rd = lambda k: pd.read_csv(FS / f"Supplementary_Figure_5{k}.tsv", sep="\t")
    A, B, C, D, E, F_ = (rd(k) for k in "abcdef")
    fig = plt.figure(figsize=(W, 6.9))
    gs = fig.add_gridspec(3, 2, left=0.17, right=0.975, top=0.955, bottom=0.072, wspace=0.62, hspace=0.56)

    ax = fig.add_subplot(gs[0, 0])
    for h, c, mk, lab in [("LUAD", BLUE, "o", "Adenocarcinoma"), ("LUSC", RUST, "^", "Squamous")]:
        z = A[A.histology == h]
        ax.scatter(z.whole_blood_rank, z.tumor_rank, s=16, color=c, marker=mk, edgecolor="white", lw=0.3, label=lab, zorder=3)
    ax.plot([1, 28], [1, 28], color="#999999", ls="--", lw=0.8, zorder=1)
    rho = spearmanr(A.whole_blood_rank, A.tumor_rank)[0]
    ax.text(0.97, 0.04, f"ρ = {rho:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=S_NOTE)
    ax.set(xlim=(-0.5, 29.5), ylim=(-0.5, 34.5), xticks=[1, 10, 20, 28], yticks=[1, 10, 20, 28], xlabel="Whole-blood NeutIFN-15 rank", ylabel="Tumor NeutIFN-15 rank")
    ax.legend(loc="upper left", ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    ptitle(ax, "a", f"NSCLC, paired blood and tumor (n = {len(A)})")

    ax = fig.add_subplot(gs[0, 1])
    names = {"NeutIFN15": "NeutIFN-15", "IFNalpha": "IFN-α response", "IFNg6": "IFN-γ-6", "NeuAbundance": "Neutrophil markers"}
    cols = {"NeutIFN15": TEAL, "IFNalpha": MID, "IFNg6": MID, "NeuAbundance": BLUE}
    for i, r in enumerate(B.itertuples()):
        forest(ax, len(B) - 1 - i, r.rho, r.low, r.high, cols[r.marker])
    ax.axvline(0, color="#999999", ls="--", lw=0.8, zorder=1)
    ax.set(yticks=range(len(B)), yticklabels=[names[m] for m in B.marker][::-1], ylim=(-0.6, len(B) - 0.4), xlim=(-0.5, 0.85), xticks=[-0.4, 0, 0.4, 0.8], xlabel="Correlation with measured ANC (ρ)")
    ptitle(ax, "b", f"PRIMERO, whole blood (n = {int(B.n.iloc[0])})", dx=-84)

    ax = fig.add_subplot(gs[1, 0])
    z = C[C.restored_RNA_fraction <= 0.1]
    x = 100 * z.restored_RNA_fraction
    ax.fill_between(x, z.AUC_q025, z.AUC_q975, color=TEAL, alpha=0.18, lw=0)
    ax.plot(x, z.AUC_median, "o-", color=TEAL, ms=3.5, lw=1.1)
    ax.axhline(z.baseline_AUC.iloc[0], color="#999999", ls=":", lw=0.8)
    ax.set(xlim=(-0.3, 10.3), ylim=(0.55, 0.95), yticks=[0.6, 0.7, 0.8, 0.9], xlabel="Added neutrophil RNA (%)", ylabel="Pathological response AUC")
    ptitle(ax, "c", "CRC, donor neutrophil RNA restored")

    def grouped(ax, T, series, xlab, log=False, ref=0.5):
        groups = list(dict.fromkeys(T.group))
        for gi, g in enumerate(groups):
            y0 = len(groups) - 1 - gi
            for (sname, c, mk, filled), off in zip(series, (0.15, -0.15)):
                r = T[(T.group == g) & (T.series == sname)]
                if len(r):
                    r = r.iloc[0]
                    forest(ax, y0 + off, r.effect, r.low, r.high, c, marker=mk, filled=filled, ms=4.5)
        ax.plot([ref, ref], [-0.6, len(groups) - 0.45], color="#999999", ls="--", lw=0.8, zorder=1)
        if log:
            ax.set_xscale("log")
        ax.set(yticks=range(len(groups)), yticklabels=groups[::-1], xlabel=xlab)
        ax.set_ylim(-0.6, len(groups) - 0.4 + 0.55)
        h = [Line2D([], [], marker=mk, ls="-", lw=1.1, color=c, ms=4.5, mfc=c if filled else "white", mec=c, label=sname) for sname, c, mk, filled in series]
        ax.legend(handles=h, loc="upper left", ncol=2, handlelength=1.4, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.0, bbox_to_anchor=(0.03, 1.0))

    ax = fig.add_subplot(gs[1, 1])
    grouped(ax, D, [("NeutIFN-15", TEAL, "o", True), ("IFN-γ-6", MID, "s", False)], "Objective response AUC")
    ax.set(xlim=(0.3, 0.9), xticks=[0.3, 0.5, 0.7, 0.9])
    ptitle(ax, "d", "Urothelial and renal cancer, response", dx=-84)

    ax = fig.add_subplot(gs[2, 0])
    grouped(ax, E, [("Single score", TEAL, "o", True), ("With reference scores", MID, "s", False)], "Ratio of PFS hazard ratios", log=True, ref=1.0)
    ax.set_xlim(0.28, 3.3)
    ax.set_xticks([0.3, 0.5, 1, 2, 3])
    ax.set_xticklabels(["0.3", "0.5", "1", "2", "3"])
    ax.minorticks_off()
    ptitle(ax, "e", "Renal cancer, regimen interaction", dx=-84)

    ax = fig.add_subplot(gs[2, 1])
    for i, r in enumerate(F_.itertuples()):
        forest(ax, len(F_) - 1 - i, r.effect, r.low, r.high, TEAL if i == 0 else MID)
    ax.axvline(1, color="#999999", ls="--", lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set(yticks=range(len(F_)), yticklabels=[f"{g} ({n})" for g, n in zip(F_.group, F_.n)][::-1], ylim=(-0.6, len(F_) - 0.4), xlabel="Ratio of pCR odds ratios")
    ax.set_xlim(0.07, 12)
    ax.set_xticks([0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    ptitle(ax, "f", "I-SPY2, pembrolizumab interaction", dx=-84)
    return finish(fig, 2)


# ------------------------------------------------------------------ Supplementary Figure 6
def sfig6():
    """Immune-denominator shares and within-neutrophil blood-tumor concordance (source workbook Supplementary_Figure_1.xlsx)."""
    style()
    book = FS / "Supplementary_Figure_1.xlsx"
    ab = pd.read_excel(book, sheet_name="ab common immune denominator")
    cs = pd.read_excel(book, sheet_name="c sorted patient scores")
    ds = pd.read_excel(book, sheet_name="d repeated sampling")
    fig = plt.figure(figsize=(W, 5.5))
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.98, top=0.935, bottom=0.095, wspace=0.34, hspace=0.52)
    comps = [("NeutIFN15", "NeutIFN-15"), ("IFNalpha_without_15", "IFN-α (85 genes)"), ("IFNgamma6", "IFN-γ-6")]
    for k, (cohort, title, letter) in enumerate([("CRC", "CRC immune cells (n = 11)", "a"), ("NSCLC", "Lung immune cells (n = 5)", "b")]):
        ax = fig.add_subplot(gs[0, k])
        groups = []
        for key, lab in comps:
            w = ab[(ab.cohort == cohort) & (ab.comparison == key)].pivot(index="patient", columns="tissue", values="value")
            groups.append((lab, 100 * w["blood"].values, 100 * w["tumor"].values))
        paired_groups(ax, groups)
        ax.set(ylim=(-3, 104), yticks=[0, 25, 50, 75, 100])
        if k == 0:
            ax.set_ylabel("Neutrophil share of panel UMIs (%)")
            side_legend(ax)
        ptitle(ax, letter, title)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot([1, 10], [1, 10], color="#999999", ls="--", lw=0.8, zorder=1)
    ax.scatter(cs.IFN15_blood, cs.IFN15_tumor, s=22, color=TEAL, edgecolor="white", lw=0.4, zorder=3)
    rho = spearmanr(cs.IFN15_blood, cs.IFN15_tumor)[0]
    ax.text(0.04, 0.95, f"ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=S_NOTE)
    ax.set(xlim=(1.2, 9.8), ylim=(1.2, 9.8), xticks=[2, 4, 6, 8], yticks=[2, 4, 6, 8], xlabel="Blood panel score", ylabel="Tumor panel score")
    ptitle(ax, "c", f"CD66b-enriched neutrophils (n = {len(cs)})")
    ax = fig.add_subplot(gs[1, 1])
    modes = [("equal_cells", "Equal cells", TEAL, True, -0.13), ("equal_cells_and_UMI", "Equal cells and UMIs", TEAL, False, 0.13)]
    sizes = sorted(ds.cells_each.unique())
    for gi, n in enumerate(sizes):
        for key, lab, c, filled, off in modes:
            r = ds[(ds.cells_each == n) & (ds["mode"] == key)].iloc[0]
            ax.plot([gi + off] * 2, [r.rho_q025, r.rho_q975], color=c, lw=1.1, zorder=2)
            ax.plot([gi + off], [r.rho_median], marker="o" if filled else "s", ms=5.5, mfc=c if filled else "white", mec=c, mew=1.0, ls="", zorder=3)
    ax.set(xticks=range(len(sizes)), xticklabels=[f"{n} cells\n(n = {int(ds[ds.cells_each == n].patients.iloc[0])})" for n in sizes], xlim=(-0.6, len(sizes) - 0.4),
           ylim=(0.2, 1.0), yticks=[0.2, 0.4, 0.6, 0.8, 1.0], ylabel="Blood–tumor Spearman ρ")
    h = [Line2D([], [], marker="o" if f else "s", ls="", ms=5.5, mfc=c if f else "white", mec=c, mew=1.0, label=lab) for _, lab, c, f, _ in modes]
    ax.legend(handles=h, loc="lower left", handletextpad=0.1, borderaxespad=0.1)
    ptitle(ax, "d", "Equal sampling budgets")
    return finish(fig, 6)


# ------------------------------------------------------------------ Supplementary Figure 7
def sfig7():
    """Sensitivity of the Shapley score attribution (source workbook Supplementary_Figure_2.xlsx)."""
    style()
    d = pd.read_excel(FS / "Supplementary_Figure_2.xlsx", sheet_name="patient contributions")
    fig = plt.figure(figsize=(W, 5.3))
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.98, top=0.935, bottom=0.085, wspace=0.34, hspace=0.50, width_ratios=[1.0, 1.0])
    rows = [([("Full", "Common genes\n(15,530)"), ("Detected", "Detected genes\n(9,414)"), ("Pooled", "Two groups")], ["CRC (n = 11)", "Lung cancer (n = 5)"], "ab"),
            ([("IFNalpha_without_15", "IFN-α (85 genes)"), ("IFNgamma6", "IFN-γ-6")], ["CRC, comparator signatures", "Lung cancer, comparator signatures"], "cd")]
    for ri, (comps, titles, letters) in enumerate(rows):
        for k, cohort in enumerate(["CRC", "NSCLC"]):
            ax = fig.add_subplot(gs[ri, k])
            groups = []
            for key, lab in comps:
                w = d[(d.cohort == cohort) & (d.comparison == key)].pivot(index="patient", columns="tissue", values="value")
                groups.append((lab, 100 * w["blood"].values, 100 * w["tumor"].values))
            paired_groups(ax, groups)
            ax.set(ylim=(-3, 104), yticks=[0, 25, 50, 75, 100])
            if k == 0:
                ax.set_ylabel("Neutrophil share of\nscore increment (%)")
            if ri == 0 and k == 0:
                side_legend(ax)
            ptitle(ax, letters[k], titles[k])
    return finish(fig, 7)


# ------------------------------------------------------------------ Supplementary Figure 10
def sfig10():
    """Spatial label, barcode-filter and regional-proteomics sensitivities (source tables Supplementary_Figure_3a-d)."""
    style()
    A = pd.read_csv(FS / "Supplementary_Figure_3a_identity_retention.tsv", sep="\t")
    B = pd.read_csv(FS / "Supplementary_Figure_3b_HNSCC_denominators.tsv", sep="\t")
    C = pd.read_csv(FS / "Supplementary_Figure_3c_breast_region_proteins.tsv", sep="\t")
    D = pd.read_csv(FS / "Supplementary_Figure_3d_CRC_region_proteins.tsv", sep="\t")
    fig = plt.figure(figsize=(W, 5.6))
    gs = fig.add_gridspec(2, 2, left=0.105, right=0.98, top=0.935, bottom=0.095, wspace=0.34, hspace=0.50)

    def lines(ax, M, labels, color=TEAL, medians=True):
        x = np.arange(M.shape[1])
        for row in M:
            ax.plot(x, row, color=SILVER, lw=0.6, zorder=1)
        for j in x:
            ax.scatter(np.full(M.shape[0], j), M[:, j], s=13, color=color, edgecolor="white", lw=0.3, zorder=3)
            if medians:
                ax.plot([j - 0.14, j + 0.14], [np.nanmedian(M[:, j])] * 2, color=DARK, lw=1.4, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.5, M.shape[1] - 0.5)

    ax = fig.add_subplot(gs[0, 0])
    lines(ax, A[["epithelial_cells", "neutrophil_cells"]].values, ["Epithelial", "Neutrophil"])
    ax.set(ylim=(-4, 104), yticks=[0, 25, 50, 75, 100], ylabel="Published labels retained (%)")
    ptitle(ax, "a", f"Colorectal Xenium, label agreement (n = {len(A)})")
    ax = fig.add_subplot(gs[0, 1])
    lines(ax, B[["all_matched_minimal", "published_annotated_minimal", "Bolli_Fig1D"]].values, ["Paired\nbarcodes", "Bill et al.\ncell table", "Bolli et al.\nclassifier"])
    ax.set(ylim=(0, 21), yticks=[0, 5, 10, 15, 20], ylabel="Share of NeutIFN-15 UMIs (%)")
    ptitle(ax, "b", f"HNSCC, CD66b-high barcodes (n = {len(B)})")
    ax = fig.add_subplot(gs[1, 0])
    order = ["CEACAM8", "MPO", "ELANE", "MPO_ELANE"]
    M = C.pivot(index="patient", columns="marker", values="rho")[order].values
    lines(ax, M, ["CD66b", "MPO", "ELANE", "MPO + ELANE"])
    ax.axhline(0, color="#999999", ls="--", lw=0.8, zorder=0)
    ax.set(ylim=(-1.05, 1.05), yticks=[-1, -0.5, 0, 0.5, 1], ylabel="Within-patient Spearman ρ")
    ptitle(ax, "c", f"Breast cancer regions, protein (n = {M.shape[0]})")
    ax = fig.add_subplot(gs[1, 1])
    order = ["MPO", "ELANE", "MPO_ELANE"]
    P = D.pivot(index="patient", columns="identity", values="rho")[order]
    for (pt, row), c, mk in zip(P.iterrows(), [MID, BLUE, TEAL], ["o", "s", "^"]):
        ax.plot(range(3), row.values, color=c, lw=1.0, marker=mk, ms=4.5, mec="white", mew=0.3, label=pt)
    ax.axhline(0, color="#999999", ls="--", lw=0.8, zorder=0)
    ax.set(xticks=range(3), xticklabels=["MPO", "ELANE", "MPO + ELANE"], xlim=(-0.4, 2.4), ylim=(-1.05, 1.05), yticks=[-1, -0.5, 0, 0.5, 1], ylabel="Within-patient Spearman ρ")
    ax.legend(loc="lower right", ncol=3, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
    ptitle(ax, "d", f"Colorectal carcinoma punches, protein (n = {len(P)})")
    return finish(fig, 10)


# ------------------------------------------------------------------ Supplementary Figure 8
def sfig8():
    """Leading captured source of NeutIFN-15 transcripts: patients per cohort and cell category (60 patients, five series)."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter
    style()
    t = pd.read_csv(REV / "resource" / "leading_source_by_cohort.tsv", sep="\t").set_index("source")
    names = {"Salcher UKIM-V": "Lung, Salcher", "Tran bladder": "Bladder, Tran", "Zhang ccRCC": "Kidney, Zhang",
             "Vilnius ccRCC": "Kidney, Vilnius", "Pozniak melanoma": "Melanoma, Pozniak"}
    t = t.reindex(list(names))
    den = t.pop("patients")
    cols = list(t.columns)
    pct = t.div(den, axis=0)
    assert int(den.sum()) == 60 and np.allclose(t.sum(axis=1), den)
    fig = plt.figure(figsize=(W, 2.95))
    ax = fig.add_axes([0.225, 0.37, 0.755, 0.585])
    cmap = LinearSegmentedColormap.from_list("source", ["#FFFFFF", LTEAL, TEAL])
    cmap.set_bad("#ECEEF0")
    im = ax.imshow(np.ma.masked_invalid(pct.values), aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", rotation_mode="anchor", fontsize=S_BASE)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{names[k]} (n = {int(v)})" for k, v in den.items()], fontsize=S_BASE)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(which="major", length=0, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i, row in enumerate(t.values):
        for j, v in enumerate(row):
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", fontsize=S_BASE, color=MID)
            else:
                ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=S_BASE, color="white" if pct.values[i, j] > 0.55 else DARK)
    cax = fig.add_axes([0.225, 0.085, 0.30, 0.035])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    bar.ax.tick_params(length=2, pad=1.5)
    bar.outline.set_linewidth(0.5)
    fig.text(0.54, 0.102, "Share of the cohort's patients with this leading source",
             fontsize=S_NOTE, color=DARK, va="center", ha="left")
    return finish(fig, 8)


# ------------------------------------------------------------------ Supplementary Figure 9
def sfig9():
    """NeutIFN-15 response AUC by cell compartment in 17 pretreatment melanoma patients, and T/NK cell yield (same tables as sfig11.py)."""
    style()
    r = pd.read_csv(REV / "melanoma" / "response_by_compartment.tsv", sep="\t")
    e = pd.read_csv(REV / "melanoma" / "equal_cell_sensitivity.tsv", sep="\t").set_index("compartment")
    p = pd.read_csv(REV / "melanoma" / "patient_compartment_scores.tsv", sep="\t")
    main = r[(r.assignment == "author") & (r.design == "matched") & (r.minimum_cells == 10)].set_index("compartment")
    ids = [int(x) for x in main.loc["T/NK", "patient_ids"].split("|")]
    comp = ["All captured", "Malignant", "Myeloid", "T/NK"]
    fig = plt.figure(figsize=(W, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.8, 1.0], left=0.075, right=0.985, top=0.885, bottom=0.185, wspace=0.52)
    ax = fig.add_subplot(gs[0, 0])
    for i, c in enumerate(comp):
        m = main.loc[c]
        ax.errorbar(i - 0.13, m.auc, yerr=[[m.auc - m.ci025], [m.ci975 - m.auc]], fmt="o", ms=5, color=TEAL, mec="white", mew=0.4, elinewidth=1.0, capsize=0)
        q = e.loc[c]
        ax.errorbar(i + 0.13, q.median_auc, yerr=[[q.median_auc - q.technical_q025], [q.technical_q975 - q.median_auc]], fmt="s", ms=4.5, mfc="white", color=RUST, elinewidth=1.0, capsize=0)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
    ax.errorbar([], [], yerr=[], fmt="o", ms=5, color=TEAL, label="All captured cells")
    ax.errorbar([], [], yerr=[], fmt="s", ms=4.5, mfc="white", color=RUST, label="Equal cell numbers")
    ax.set(xticks=range(4), xticklabels=["All cells", "Malignant", "Myeloid", "T/NK"], ylim=(0.2, 1.04), yticks=[0.4, 0.6, 0.8, 1.0], ylabel="Response AUC", xlim=(-0.5, 3.5))
    ax.legend(loc="lower left", handletextpad=0.2, borderaxespad=0.1)
    ptitle(ax, "a", "NeutIFN-15 by compartment (17 patients)")
    t = p[(p.assignment == "author") & (p.compartment == "T/NK") & p.patient.isin(ids)]
    rng = np.random.default_rng(5)
    ax = fig.add_subplot(gs[0, 1])
    for j, (resp, c) in enumerate([(0, MID), (1, TEAL)]):
        v = t[t.response == resp].n_cells.values
        ax.scatter(np.full(len(v), j) + rng.uniform(-0.12, 0.12, len(v)), v, s=18, color=c, edgecolor="white", lw=0.4, zorder=3)
        ax.plot([j - 0.25, j + 0.25], [np.median(v)] * 2, color=DARK, lw=1.3)
        ax.text(j + 0.3, np.median(v), f"{np.median(v):.0f}", va="center", fontsize=S_NOTE)
    ax.set_yscale("log")
    ax.set(xticks=[0, 1], xticklabels=["Non-\nresponders", "Responders"], xlim=(-0.5, 1.75), ylabel="T/NK cells captured per patient")
    ptitle(ax, "b", "T/NK cell yield", dx=-36)
    ax = fig.add_subplot(gs[0, 2])
    for resp, c, lab, mk in [(0, MID, "Nonresponders", "o"), (1, TEAL, "Responders", "s")]:
        z = t[t.response == resp]
        ax.scatter(z.n_cells, z.score, s=20, color=c, marker=mk, edgecolor="white", lw=0.4, label=lab)
    rho = spearmanr(t.n_cells, t.score)[0]
    ax.text(0.04, 0.96, f"Spearman ρ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=S_NOTE)
    ax.set_xscale("log")
    ax.set(xlabel="T/NK cells captured per patient", ylabel="T/NK NeutIFN-15 score")
    ax.margins(0.07)
    ax.legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1)
    ptitle(ax, "c", "Score follows yield", dx=-32)
    return finish(fig, 9)


# ------------------------------------------------------------------ Supplementary Figure 16
def _pair_panel(ax, ov, pv, good, ylim, ylabel):
    """Unpruned versus pruned values of the same cores; teal lines move in the intended direction, rust lines do not."""
    ov, pv = np.asarray(ov, float), np.asarray(pv, float)
    for a, b in zip(ov, pv):
        ok = (b > a) if good == "up" else (b < a)
        ax.plot([0, 1], [a, b], color=TEAL if ok else RUST, alpha=0.45, lw=0.8, zorder=2)
    ax.scatter(np.zeros(len(ov)), ov, s=11, color=MID, edgecolor="white", lw=0.3, zorder=3)
    ax.scatter(np.ones(len(pv)), pv, s=11, color=TEAL, edgecolor="white", lw=0.3, zorder=4)
    m0, m1 = np.median(ov), np.median(pv)
    ax.plot([0, 1], [m0, m1], color=DARK, lw=1.8, marker="D", ms=4, zorder=6)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Unpruned", "Pruned"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)


def sfig16():
    """Pan-TCGA composition estimates without scRNA-seq (30 cancers) and the non-overlapping pruning audit (22 cores)."""
    style()
    cal = pd.read_csv(PAN / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t")
    pr = pd.read_csv(PAN / "tcga_pruning_nonoverlapping.tsv", sep="\t")
    epi = cal["group"] == "Epithelial_carcinoma"
    cal["cls"] = np.where(epi & cal["seen_in_9sc"], "seen", np.where(epi, "unseen", "nonepi"))
    CC = {"seen": TEAL, "unseen": BLUE, "nonepi": PLUM}
    MARK = {"seen": "", "unseen": "*", "nonepi": "†"}
    e22, ne8 = cal[epi], cal[~epi]
    fig = plt.figure(figsize=(W, 8.9))

    # a: within-cancer correlation of each immune-fraction estimate with DNA-methylation leukocyte fraction
    ax = fig.add_axes([0.128, 0.492, 0.335, 0.468])
    z = cal.sort_values("tpm_medr_excl_lk").reset_index(drop=True)
    ax.axvline(0, color="#999999", ls=":", lw=0.8, zorder=0)
    for i, r in z.iterrows():
        if np.isfinite(r.rsem_nnls_excl_lk) and np.isfinite(r.tpm_medr_excl_lk):
            ax.plot([r.rsem_nnls_excl_lk, r.tpm_medr_excl_lk], [i, i], color="#D5D9DD", lw=0.8, zorder=1)
        ax.scatter([r.tpm_epic_mrna_lk], [i], s=11, marker="^", color=RUST, lw=0, alpha=0.85, zorder=2)
        ax.scatter([r.rsem_nnls_excl_lk], [i], s=10, facecolors="white", edgecolors=GREY, lw=0.7, zorder=3)
        ax.scatter([r.tpm_qseq_lk], [i], s=12, marker="D", color=GOLD, edgecolors="#555555", lw=0.3, zorder=4)
        ax.scatter([r.tpm_medr_excl_lk], [i], s=17, color=CC[r.cls], edgecolors="white", lw=0.4, zorder=5)
    ax.set_yticks(range(len(z)))
    ax.set_yticklabels([f"{r.cancer} ({int(r.n_tumors)}){MARK[r.cls]}" for r in z.itertuples()])
    ax.set_ylim(-0.7, len(z) - 0.3)
    ax.set(xlim=(-0.2, 0.86), xticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8], xlabel="Within-cancer ρ with DNA-methylation\nleukocyte fraction")
    ax.set_xticklabels(["−0.2", "0", "0.2", "0.4", "0.6", "0.8"])
    ptitle(ax, "a", "Immune fraction estimated from bulk, 30 TCGA cancers", dx=-61)
    h = [Line2D([], [], marker="o", ls="", ms=4.6, mfc=TEAL, mec="white", mew=0.4, label="median ratio, carcinoma in atlas (10)"),
         Line2D([], [], marker="o", ls="", ms=4.6, mfc=BLUE, mec="white", mew=0.4, label="median ratio, carcinoma not in atlas (12)*"),
         Line2D([], [], marker="o", ls="", ms=4.6, mfc=PLUM, mec="white", mew=0.4, label="median ratio, non-epithelial cancer (8)†"),
         Line2D([], [], marker="D", ls="", ms=3.8, mfc=GOLD, mec="#555555", mew=0.3, label="quanTIseq"),
         Line2D([], [], marker="^", ls="", ms=4.2, mfc=RUST, mec=RUST, mew=0, label="EPIC"),
         Line2D([], [], marker="o", ls="", ms=3.8, mfc="white", mec=GREY, mew=0.7, label="NNLS on RSEM counts")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.428), ncol=2, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.0)

    # b: estimated epithelial mRNA fraction
    ax = fig.add_axes([0.575, 0.492, 0.405, 0.468])
    zb = cal.sort_values("rsem_medr_excl_med_epi").reset_index(drop=True)
    v = 100.0 * zb["rsem_medr_excl_med_epi"].values
    ax.barh(range(len(zb)), v, height=0.72, color=[CC[c] for c in zb.cls], lw=0)
    for i, r in zb.iterrows():
        if r.cls == "nonepi" or r.cancer in ("ACC", "LIHC"):
            ax.text(v[i] + 1.3, i, f"{v[i]:.1f}", va="center", ha="left", fontsize=S_NOTE, color=CC[r.cls])
    ax.set_yticks(range(len(zb)))
    ax.set_yticklabels([f"{r.cancer}{MARK[r.cls]}" for r in zb.itertuples()])
    ax.set_ylim(-0.7, len(zb) - 0.3)
    ax.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], xlabel="Estimated epithelial mRNA fraction\n(median ratio, %)")
    p_neg = mannwhitneyu(e22["rsem_medr_excl_med_epi"], ne8["rsem_medr_excl_med_epi"]).pvalue
    ax.text(0.98, 0.04, f"22 carcinomas: median {100 * e22['rsem_medr_excl_med_epi'].median():.1f}%\n"
            f"8 non-epithelial cancers: median {100 * ne8['rsem_medr_excl_med_epi'].median():.1f}%\n" + rf"Mann–Whitney $P = {fmt_p(p_neg)}$",
            transform=ax.transAxes, fontsize=S_NOTE, va="bottom", ha="right", linespacing=1.25)
    ptitle(ax, "b", "Epithelial fraction separates carcinomas", dx=-40)

    # c: pruned cores in TCGA bulk
    ec = pr[pr["sc_epi_leads_pct"] >= 15.0]
    specs = [("o_epiA", "p_epiA", "down", (-0.30, 0.30), "Epithelial marker genes", [0.088, 0.058, 0.150, 0.205]),
             ("o_parA", "p_parA", "up", (0.05, 1.05), "Named-lineage marker genes", [0.335, 0.058, 0.150, 0.205])]
    for k, (o, q, good, ylim, sub, pos) in enumerate(specs):
        ax = fig.add_axes(pos)
        _pair_panel(ax, pr[o].values, pr[q].values, good, ylim, "TCGA median ρ with markers")
        pa, pe = wilcoxon(pr[o], pr[q]).pvalue, wilcoxon(ec[o], ec[q]).pvalue
        fp = lambda x: rf"$P = {fmt_p(x)}$" if x < 1e-3 else f"P = {x:.4f}"
        ax.text(0.5, 1.03, f"{sub}\n" + mn(f"median {np.median(pr[o]):+.2f} → {np.median(pr[q]):+.2f}") + f"\nall {len(pr)}: {fp(pa)}\ncontaminated {len(ec)}: {fp(pe)}",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=S_NOTE, linespacing=1.2)
        if k == 0:
            ptitle(ax, "c", f"Pruned cores in TCGA ({len(pr)} cores, 7,179 tumors)", dy=54)

    # d: leukocyte-fraction coupling before and after pruning
    SHOW = [("3CA_CD8_MP10_HSP", "3CA CD8 HSP [T/NK]", TEAL), ("3CA_Mac_MP7_StressHSP", "3CA Mac stress/HSP [myeloid]", TEAL),
            ("Senbabaoglu_NK_cells", "Şenbabaoğlu NK [T/NK, fail]", GOLD), ("3CA_B_MP1_Plasma", "3CA plasma B [B]", TEAL),
            ("Monocyte/macrophage S05", "EcoTyper Mono/Mac S05 [myeloid]", TEAL), ("Jiang2018_TIDE_Tex", "Jiang TIDE Tex [T/NK, fail]", GOLD),
            ("3CA_CD8_MP4_IFN", "3CA CD8 IFN [T/NK]", TEAL), ("3CA_CD4_MP6_IFN", "3CA CD4 IFN [T/NK]", TEAL),
            ("3CA_B_MP4_Stress", "3CA B stress [B]", TEAL), ("3CA_Mac_MP4_IFN", "3CA Mac IFN [myeloid]", TEAL),
            ("Fibroblast S01", "EcoTyper Fib S01 [stroma]", PLUM), ("3CA_Fib_MP20_MHCII", "3CA Fib MHC-II [stroma]", PLUM)]
    ax = fig.add_axes([0.745, 0.058, 0.235, 0.250])
    m = pr.set_index("signature")
    n = len(SHOW)
    ax.axvline(0, color="#999999", ls=":", lw=0.8, zorder=0)
    ax.axhline(1.5, color="#C9CED3", ls="--", lw=0.7, zorder=0)
    for k, (key, lab, c) in enumerate(SHOW):
        y = n - 1 - k
        v0, v1 = float(m.loc[key, "o_lk_z"]), float(m.loc[key, "p_lk_z"])
        ax.annotate("", xy=(v1, y), xytext=(v0, y), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32", color=c, lw=1.2, shrinkA=2, shrinkB=0), zorder=4)
        ax.scatter([v0], [y], s=13, facecolors="white", edgecolors=GREY, lw=0.8, zorder=5)
        ax.scatter([v1], [y], s=13, color=c, edgecolors="white", lw=0.3, zorder=6)
        d = v1 - v0
        ax.text(max(v0, v1) + 0.03 if d >= 0 else min(v0, v1) - 0.03, y, mn(f"{d:+.2f}"), va="center", ha="left" if d >= 0 else "right", fontsize=S_NOTE, color=c)
    ax.set_yticks(range(n))
    ax.set_yticklabels([x[1] for x in SHOW][::-1])
    ax.set_ylim(-0.7, n - 0.3)
    ax.set(xlim=(-0.02, 0.86), xticks=[0, 0.2, 0.4, 0.6, 0.8], xlabel="ρ with leukocyte fraction\n(○ unpruned → ● pruned)")
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
    imm = pr[pr["named_parent"].isin(["T_NK", "B", "myeloid", "Neutrophil"])]
    p_i = wilcoxon(imm["o_lk_z"], imm["p_lk_z"]).pvalue
    ax.text(1.0, 1.03, f"{len(imm)} immune cores: median {imm['o_lk_z'].median():+.3f} → {imm['p_lk_z'].median():+.3f} (P = {p_i:.3f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=S_NOTE)
    ptitle(ax, "d", "Leukocyte coupling of pruned cores", dx=-150, dy=22)
    return finish(fig, 16)


# ------------------------------------------------------------------ Supplementary Figure 17
TIERS = ["GREEN", "AMBER", "RED"]


def _tier_ranges(ax, df, tcol, series, signed=True):
    """Median (marker) and interquartile range (line) of each series within each predicted tier; rows grouped by tier."""
    y, yt, yl = 0.0, [], []
    for t in TIERS:
        z = df[df[tcol] == t]
        ax.text(-0.02, y - 0.62, f"{t} (n = {len(z)})", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=S_NOTE, color=TIER[t], fontweight="bold")
        for col, lab, c, mk in series:
            v = z[col].dropna()
            med, q1, q3 = v.median(), v.quantile(0.25), v.quantile(0.75)
            ax.plot([q1, q3], [y, y], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot([med], [y], marker=mk, ms=4.6, mfc=c, mec="white", mew=0.4, ls="", zorder=3)
            ax.text(q3 + 0.03, y, mn(f"{med:+.2f}" if signed else f"{med:.2f}"), va="center", ha="left", fontsize=S_NOTE, color=DARK)
            yt.append(y)
            yl.append(lab)
            y += 1
        y += 1.3
    ax.set_yticks(yt)
    ax.set_yticklabels(yl)
    ax.set_ylim(y - 1.6, -1.25)
    ax.axvline(0, color="#999999", ls=":", lw=0.8, zorder=0)


def sfig17():
    """BayesPrism and reference-based recovery by measured share in granulocyte-inclusive tumors (262 pairs) and 24 breast tumors with physical bulk."""
    style()
    g = pd.read_csv(PAN / "granulocyte_tumors_deconv_bayesprism.tsv", sep="\t")
    b = pd.read_csv(PAN / "brca24_physical_bulk_deconv_bayesprism.tsv", sep="\t")
    g=g[~g.reference_control].copy(); b=b[~b.reference_control].copy()
    assert (len(g),len(b))==(262,113)
    fig = plt.figure(figsize=(W, 7.1))
    A = fig.add_axes([0.085, 0.575, 0.365, 0.375])
    B = fig.add_axes([0.725, 0.575, 0.255, 0.375])
    C = fig.add_axes([0.085, 0.075, 0.365, 0.375])
    D = fig.add_axes([0.725, 0.075, 0.255, 0.375])

    def tier_scatter(ax, df, tcol, x, y, s=11):
        for t in ["RED", "AMBER", "GREEN"]:
            z = df[df[tcol] == t]
            ax.scatter(100.0 * z[x], z[y], s=s, color=TIER[t], alpha=0.8, edgecolors="white", lw=0.3, label=f"{t} ({len(z)})", zorder=4)
        ax.axhline(0, color="#999999", ls=":", lw=0.8, zorder=0)
        for xv in (20, 50):
            ax.axvline(xv, color="#B8C0C8", ls="--", lw=0.8, zorder=0)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 20, 50, 100])
        hh, ll = ax.get_legend_handles_labels()
        return hh[::-1], ll[::-1]

    hh, ll = tier_scatter(A, g, "tl", "med_mol_share", "par_epi_bp_gibbs")
    r_u, p_u = spearmanr(g["med_mol_share"], g["par_epi_bp_gibbs"])
    A.set(ylim=(-0.62, 1.05), xlabel="Named-lineage share from equation (1) (%)", ylabel="BayesPrism recovery, partial ρ")
    A.legend(hh, ll, loc="lower right", handletextpad=0.1, borderaxespad=0.1, title=rf"$\rho = {r_u:+.3f}$", title_fontsize=S_NOTE)
    ptitle(A, "a", f"CRC and NSCLC, {len(g)} cohort–signature pairs")

    _tier_ranges(B, g, "tl", [("true_rho_PE", "ρ(P, E), isolated cells", SILVER, "o"), ("bleed_epi_direct", "ρ(X, E | P), direct score", GREY, "s"),
                              ("bleed_epi_bp_gibbs", "ρ(X, E | P), BayesPrism", TEAL, "D"), ("abs_bleed_bp_gibbs", "|ρ(X, E | P)|, BayesPrism", RUST, "^")])
    B.set(xlim=(-0.25, 0.95), xticks=[0, 0.25, 0.5, 0.75], xlabel="Median and interquartile range")
    B.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ptitle(B, "b", "Residual epithelial signal by tier", dx=-128)

    hh, ll = tier_scatter(C, b, "tl_brca", "brca_sc_mol_share", "bleed_epi_bp_gibbs", s=14)
    m = b.set_index("signature")
    # Parallel label lanes start to the right of the cluster, in ordinate order.
    callouts=[
       ("Fibroblast S05","EcoTyper Fib S05",1.124),
       ("Monocyte/macrophage S05","EcoTyper Mono/Mac S05",1.006),
       ("3CA_Fib_MP6_CellCycle","3CA Fib cell cycle",.888)]
    for key,lab,yy in callouts:
        x0=100*float(m.loc[key,"brca_sc_mol_share"])
        y0=float(m.loc[key,"bleed_epi_bp_gibbs"])
        C.plot([x0,13.2,26.3],[y0,yy-.118,yy],color="#555555",lw=.55,zorder=2)
        C.text(27.6,yy,f"{lab} ({y0:+.2f})",fontsize=S_NOTE,ha="left",va="center",color=DARK,
            bbox=dict(facecolor="white",edgecolor="none",pad=1.08),zorder=6)
    key="Fibroblast S03"
    x0,y0=100*float(m.loc[key,"brca_sc_mol_share"]),float(m.loc[key,"bleed_epi_bp_gibbs"])
    C.plot([x0,64,64],[y0,-.301,-.42],color="#555555",lw=.55,zorder=2)
    C.text(64,-.493,f"EcoTyper Fib S03 ({y0:+.2f})",ha="center",va="center",fontsize=S_NOTE,color=DARK,bbox=dict(facecolor="white",edgecolor="none",pad=.45),zorder=6)
    C.set(ylim=(-0.755, 1.203), yticks=[-0.5, 0, 0.5, 1.0], xlabel="Named-lineage share in matched scRNA-seq (%)", ylabel="ρ(X, E | P) after BayesPrism")
    C.legend(hh, ll, loc="lower center", ncol=3, columnspacing=.7, frameon=True, edgecolor="none", facecolor="white", framealpha=1, handletextpad=0.1, borderaxespad=0.1)
    ptitle(C, "c", "24 breast tumors, physical bulk RNA-seq")

    _tier_ranges(D, b, "tl_brca", [("par_epi_direct", "Direct score", SILVER, "o"), ("par_epi_bp_gibbs", "BayesPrism", TEAL, "D"),
                                   ("par_epi_refpost", "RefPost", BLUE, "s"), ("par_epi_subhires", "SubHiRes", PLUM, "^")])
    D.set(xlim=(-0.25, 0.85), xticks=[0, 0.25, 0.5, 0.75], xlabel="Recovery, partial ρ\n(median and interquartile range)")
    D.set_xticklabels(["0", "0.25", "0.5", "0.75"])
    ptitle(D, "d", "Recovery in physical bulk by tier", dx=-128)
    return finish(fig, 17)


# ------------------------------------------------------------------ Supplementary Figure 18
PRETTY_SIM = {"Bagaev_Proliferation_rate": "Bagaev proliferation", "NeuMap_hPreNeu_cycle_top20": "NeuMap hPreNeu-cycle", "IFN-gamma-6": "IFN-γ-6 (Ayers)",
              "IMmotion150 Teff": "IMmotion150 T-effector", "Chu2023_CD8_Tstr_HSP": "Chu CD8 Tstr (HSP)", "Rooney2015_CYT": "Rooney CYT", "NeutIFN-15": "NeutIFN-15",
              "Ayers 18-gene GEP": "Ayers 18-gene GEP", "NeuMap_hIFN_top20": "NeuMap hIFN", "ISG.RS": "Benci ISG.RS", "Chu2023_CD8_Tisg_IFN": "Chu CD8 Tisg (IFN)",
              "Chu2023_CD8_Tex": "Chu CD8 Tex", "Patil2022_Plasma_B": "Patil plasma B", "Fibroblast S05": "EcoTyper Fib S05", "Bagaev_T_cells": "Bagaev T cells*",
              "TLS / B-cell": "Curated TLS/B cell*", "Bagaev_Macrophages": "Bagaev macrophages", "Jiang2018_TIDE_MDSC": "Jiang TIDE MDSC",
              "Cabrita2020_TLS_Nature": "Cabrita TLS", "3CA_Mac_MP7_StressHSP": "3CA Mac stress/HSP", "Danaher_Neutrophils": "Danaher neutrophils",
              "Zhang2022_NETs_lit38": "Zhang NETs-lit38", "3CA_Mac_MP6_MAC1": "3CA Mac MAC1", "Zhang2022_NETs_19": "Zhang NETs-19", "Neutrophil abundance": "Becht neutrophil",
              "Bagaev_Neutrophil_signature": "Bagaev neutrophil", "Chakravarthy2018_CECM_up50": "Chakravarthy C-ECM", "Fibroblast S03": "EcoTyper Fib S03",
              "Bagaev_CAF": "Bagaev CAF", "Kieffer2020_ecm_myCAF": "Kieffer ecm-myCAF", "Pan-F-TBRS (CAF)": "Mariathasan Pan-F-TBRS", "Bagaev_EMT_signature": "Bagaev EMT"}
SIM_BOLD = ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20", "Zhang2022_NETs_lit38")


def sfig18():
    """Response-group simulation of 32 signatures in IMvigor210, and the NeutIFN-15 mechanism panels (270 designs)."""
    style()
    sim = pd.read_csv(PAN / "expanded_multisig_group_sim_32seeds.tsv", sep="\t")
    d = _og_load()
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(W, 6.7))
    ax = fig.add_axes([0.222, 0.122, 0.205, 0.83])
    z = sim.sort_values("meas_logz_auc").reset_index(drop=True)
    ys = np.arange(len(z))
    for lo, hi in ((0.0, 0.10), (0.90, 1.0)):
        ax.axvspan(lo, hi, color="#F7E1E4", lw=0, zorder=0)
    ax.axvline(0.5, color="#999999", ls="--", lw=0.8, zorder=1)
    for i, r in z.iterrows():
        ax.plot([r.meas_logz_auc, r.lg_est_se_indep], [i, i], color=RUST, alpha=0.4, lw=0.9, zorder=2)
    ax.scatter(z.nb_est_cv_indep, ys, s=11, marker="s", color=GOLD, edgecolors="#8A5A00", lw=0.3, zorder=3, label="Group simulation, 1× NB GSVA*")
    ax.scatter(z.lg_est_se_indep, ys, s=15, marker="^", color=RUST, edgecolors="white", lw=0.3, zorder=4, label="Group simulation, log-Gaussian")
    ax.scatter(z.lg_pat_cov_dep, ys, s=12, marker="D", color=TEAL, edgecolors="white", lw=0.3, zorder=5, label="Patient variance and covariance restored")
    ax.scatter(z.meas_logz_auc, ys, s=22, marker="o", facecolors="none", edgecolors=DARK, lw=0.9, zorder=6, label="Measured patient AUC")
    ax.set_yticks(ys)
    ax.set_yticklabels([PRETTY_SIM.get(k, k) for k in z.signature])
    for lab, key in zip(ax.get_yticklabels(), z.signature):
        if key in SIM_BOLD:
            lab.set_fontweight("bold")
    ax.set_ylim(-0.8, len(z) - 0.2)
    ax.set(xlim=(-0.04, 1.04), xticks=[0, 0.5, 1], xlabel="AUC in IMvigor210 (n = 298)")
    ax.set_xticklabels(["0", "0.5", "1"])
    hh, ll = ax.get_legend_handles_labels()
    order = [3, 2, 1, 0]
    fig.legend([hh[i] for i in order], [ll[i] for i in order], loc="lower left", bbox_to_anchor=(0.012, 0.004), ncol=2, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.0)
    ptitle(ax, "a", f"{len(z)} signatures", dx=-108)

    ax = fig.add_axes([0.497, 0.605, 0.205, 0.345])
    _og_perm(ax, d, rng)
    ptitle(ax, "b", "Random labels (NeutIFN-15)", dx=-6)
    ax = fig.add_axes([0.782, 0.605, 0.203, 0.345])
    _og_precision(ax, d, top=4.9)
    ptitle(ax, "c", "Precision, not effect size")
    ax = fig.add_axes([0.552, 0.122, 0.180, 0.345])
    _og_phi(ax, d)
    ax.set_ylabel("Simulated AUC (estimate CV)")
    ptitle(ax, "d", "All 270 label designs")
    ax = fig.add_axes([0.812, 0.122, 0.173, 0.345])
    _og_dependence(ax, d, rng)
    ax.set_ylabel("Simulated AUC (32 seeds)")
    ptitle(ax, "e", "Gene dependence")
    return finish(fig, 18)


# ------------------------------------------------------------------ Supplementary Figure 19
def sfig19():
    """NeutIFN-15: measured ROC, paired contrast with IFN-γ-6, blood-tumor switching and intact-tissue and protein platforms."""
    from matplotlib.patches import Polygon
    style()
    pv = pd.read_csv(DATA / "clinical_reanalysis" / "published_vs_measured.tsv", sep="\t")
    ps = pd.read_csv(DATA / "clinical_reanalysis" / "patient_scores.tsv", sep="\t")
    pa = pd.read_csv(REV / "clinical" / "pretreatment_auc_and_paired_differences.tsv", sep="\t")
    re_ = pd.read_csv(REV / "clinical" / "pretreatment_random_effects.tsv", sep="\t")
    pool = re_[re_.omitted_study.eq("none")].set_index("measure")
    pts = pd.read_excel(FS / "Figure_1.xlsx", sheet_name="e individual and fg")
    d2 = pd.read_excel(FS / "Figure_2.xlsx", sheet_name="d lineage shares")
    gq = pd.read_csv(NCU / "geomx_patient_quantitative.tsv", sep="\t")
    hn = pd.read_csv(FS / "Figure_3cd_HNSCC_shares.tsv", sep="\t")

    def roc(y, v):
        y, v = np.asarray(y).astype(int), np.asarray(v, float)
        thr = np.r_[np.inf, np.sort(np.unique(v))[::-1]]
        return np.array([(v[y == 0] >= t).mean() for t in thr]), np.array([(v[y == 1] >= t).mean() for t in thr]), auc_rank(y, v)

    fig = plt.figure(figsize=(W, 5.45))
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.935, bottom=0.095, wspace=0.55, hspace=0.52, width_ratios=[1.0, 0.82, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    m = ps[ps.study.eq("Mariathasan")]
    for col, c, lab, ls in [("Neut_IFN15", TEAL, "NeutIFN-15", "-"), ("IFNg_6", BLUE, "IFN-γ-6", "--")]:
        fpr, tpr, a = roc(m.response_class, m[col])
        ax.plot(fpr, tpr, color=c, lw=1.3, ls=ls, label=f"{lab}, {a:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", color="#999999", lw=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel="False-positive rate", ylabel="True-positive rate")
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.legend(loc="lower right", handlelength=1.6, borderaxespad=0.2, title="AUC, measured patients", title_fontsize=S_NOTE)
    ax.text(0.04, 0.97, "published, simulated\nprofiles: AUC 0.968", transform=ax.transAxes, ha="left", va="top", fontsize=S_NOTE, color=RUST)
    ptitle(ax, "a", f"IMvigor210, measured (n = {len(m)})")

    ax = fig.add_subplot(gs[0, 1])
    pre = pv[pv.timepoint.eq("PRE")].copy()
    sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values("measured_Neut_IFN15")
    dp = pa[pa.measure.eq("Neut_IFN15_minus_IFNg_6")].set_index("study")
    yy = np.arange(len(sc)) + 1.6
    for yv, st in zip(yy, sc.study):
        r = dp.loc[st]
        ax.plot([r.ci_low, r.ci_high], [yv, yv], color=SLATE, lw=1.0, zorder=2)
        ax.plot([r.value], [yv], "o", ms=4.2, color=SLATE, mec="white", mew=0.4, zorder=3)
    p2 = pool.loc["Neut_IFN15_minus_IFNg_6"]
    ax.plot([p2.pi_low, p2.pi_high], [0, 0], color=DARK, lw=1.0)
    ax.add_patch(Polygon([[p2.ci_low, 0], [p2.pooled, 0.34], [p2.ci_high, 0], [p2.pooled, -0.34]], closed=True, fc=DARK, ec="none", zorder=3))
    ax.axhline(0.85, color="#C9CED3", lw=0.6)
    ax.axvline(0, color="#999999", ls=":", lw=0.8, zorder=0)
    ax.set(yticks=[0] + list(yy), yticklabels=[f"Summary ({p2.pooled:+.3f})".replace("-", "−")] + [("IMvigor210" if k == "Mariathasan" else k) for k in sc.study],
           xlim=(-0.42, 0.42), xticks=[-0.4, -0.2, 0, 0.2, 0.4], xlabel="AUC difference,\nNeutIFN-15 − IFN-γ-6")
    ax.set_xticklabels(["−0.4", "−0.2", "0", "0.2", "0.4"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.75, yy[-1] + 0.6)
    ptitle(ax, "b", f"Nine cohorts, paired (n = {int(sc.n.sum()) if 'n' in sc else 819})", dx=-72)

    ax = fig.add_subplot(gs[0, 2])
    top = d2.loc[d2.groupby(["cohort", "patient", "tissue"]).share.idxmax()]
    fills = {"Neutrophil": LIN_COLORS["Neutrophil"], "Epithelial": LIN_COLORS["epithelial"], "Other myeloid": LIN_COLORS["myeloid"]}
    ax.set(xlim=(0, 18.2), ylim=(0, 4.55))
    ax.axis("off")
    for cohort, yb in [("CRC", 2.75), ("NSCLC", 1.15)]:
        g = top[top.cohort.eq(cohort)].pivot(index="patient", columns="tissue", values="lineage").sort_index()
        ax.text(0.0, yb + 1.2, f"{cohort} (n = {len(g)})", fontsize=S_NOTE, color=DARK, va="center")
        for site, dy, lab in [("blood", 0.62, "Blood"), ("tumor", 0.05, "Tumor")]:
            ax.text(0.0, yb + dy + 0.22, lab, va="center", fontsize=S_NOTE)
            for j, cell in enumerate(g[site]):
                key = {"epithelial": "Epithelial", "myeloid": "Other myeloid"}.get(cell, cell)
                ax.add_patch(Rectangle((3.9 + j * 1.3, yb + dy), 1.08, 0.44, facecolor=fills[key], edgecolor="white", lw=0.5))
    h = [Patch(facecolor=c, edgecolor="none", label=k) for k, c in fills.items()]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0.0, -0.03), ncol=1, handlelength=1.0, handleheight=0.9, borderaxespad=0.0)
    ptitle(ax, "c", "Leading lineage (16 patients)", dx=-8)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot([2, 9.5], [2, 9.5], ls=":", color="#999999", lw=0.8)
    for co, col, mk in [("CRC", TEAL, "o"), ("NSCLC", BLUE, "s")]:
        z = pts[pts.cohort == co]
        r_v = spearmanr(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score)[0]
        ax.scatter(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score, s=20, c=col, marker=mk, edgecolor="white", lw=0.4, label=f"{co} ({len(z)}), ρ = {r_v:.2f}", zorder=3)
    ax.set(xlim=(2, 9.5), ylim=(2, 9.5), xticks=[2, 4, 6, 8], yticks=[2, 4, 6, 8], xlabel="Blood neutrophil NeutIFN-15", ylabel="Tumor neutrophil NeutIFN-15")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    ptitle(ax, "d", "Neutrophils, blood versus tumor")

    ax = fig.add_subplot(gs[1, 1])
    M = hn.set_index("sample")[["cell_share", "RNA_share", "target_share"]] * 100
    for off, (_, row) in zip(np.linspace(-0.08, 0.08, len(M)), M.iterrows()):
        xs = np.array([0, 1, 2]) + off
        ax.plot(xs, row.to_numpy(float), color=SILVER, lw=0.6, zorder=1)
        ax.scatter(xs, row.to_numpy(float), color=TEAL, edgecolors="white", lw=0.3, s=13, zorder=2)
    for x, yv in zip([0, 1, 2], M.median().to_numpy(float)):
        ax.plot([x - 0.17, x + 0.17], [yv, yv], lw=1.5, color=DARK, zorder=6)
        ax.text(x + (0.12 if x==1 else 0.21), yv + (3.2 if x==1 else 0.2), f"{yv:.2f}" if x == 2 else f"{yv:.1f}", ha="left", va="bottom", fontsize=S_NOTE, zorder=8)
    ax.set(xlim=(-0.4, 2.6), ylim=(-1, 33), yticks=[0, 10, 20, 30], xticks=[0, 1, 2], ylabel="CD66b-high share (%)")
    ax.set_xticklabels(["Barcodes", "All RNA", "NeutIFN-15\nRNA"])
    ptitle(ax, "e", f"HNSCC CITE-seq (n = {len(M)})")

    ax = fig.add_subplot(gs[1, 2])
    piv = gq.pivot(index="patient", columns="mask", values="median_mean_log2_q3")
    rho_g = spearmanr(piv["PanCK+"], piv["PanCK-"])[0]
    ax.plot([3.6, 6.8], [3.6, 6.8], ls=":", color="#999999", lw=0.8)
    det = gq[gq["mask"].eq("PanCK+")].set_index("patient")["genes_detected_in_at_least_one_region"]
    for pid in piv.index:
        full = int(det.loc[pid]) == 15
        ax.scatter(piv.loc[pid, "PanCK-"], piv.loc[pid, "PanCK+"], s=22, marker="o" if full else "^", facecolor=RUST if full else GOLD, edgecolor="white", lw=0.4, zorder=3)
    n_full = int((det.reindex(piv.index) == 15).sum())
    ax.scatter([], [], s=22, marker="o", facecolor=RUST, edgecolor="white", lw=0.4, label=f"15/15 genes ({n_full} patients)")
    ax.scatter([], [], s=22, marker="^", facecolor=GOLD, edgecolor="white", lw=0.4, label=f"14/15 genes ({len(piv) - n_full})")
    ax.text(0.97, 0.05, f"ρ = {rho_g:.2f}", transform=ax.transAxes, va="bottom", ha="right", fontsize=S_NOTE)
    ax.set(xlim=(3.7, 6.7), ylim=(3.6, 6.7), xticks=[4, 5, 6], yticks=[4, 5, 6], xlabel=r"PanCK$^{-}$ stroma, log$_2$(1 + Q3)", ylabel=r"PanCK$^{+}$ epithelium, log$_2$(1 + Q3)")
    ax.legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    ptitle(ax, "f", f"CRC GeoMx, 15 genes (n = {len(piv)})")
    return finish(fig, 19)


# ------------------------------------------------------------------ Supplementary Figure 20
def sfig20():
    """Controls: paired signature derivation (20 pairs), semi-synthetic epithelial perturbation (132 signatures), same-cancer pruning in melanoma."""
    style()
    r1 = pd.read_csv(PAN / "r1m2_controlled_derivation_heldout.tsv", sep="\t")
    ss = pd.read_csv(PAN / "semisynthetic_orthogonal_bleed.tsv", sep="\t")
    source = Path(os.environ.get("SIGORIGIN_SOURCE_DATA", Path(__file__).resolve().parents[1] / "Source data.zip"))
    with ZipFile(source) as archive:
        with archive.open("pan_literature_audit/r3m4_same_cancer_pruning_clinical.tsv") as table:
            r3 = pd.read_csv(table, sep="\t")
    ld = r1[r1["state_class"] == "Lineage_distinct_subtype"]
    sh = r1[r1["state_class"] == "Shared_pathway_state"]
    fp = lambda x: rf"$P = {fmt_p(x)}$" if x < 1e-3 else (f"P = {x:.3f}" if x < 0.1 else f"P = {x:.2f}")
    rng = np.random.default_rng(11)
    fig = plt.figure(figsize=(W, 9.0))
    A = fig.add_axes([0.085, 0.725, 0.385, 0.225])
    B = fig.add_axes([0.605, 0.725, 0.375, 0.225])
    C = fig.add_axes([0.275, 0.355, 0.195, 0.255])
    D = fig.add_axes([0.735, 0.355, 0.245, 0.255])

    # a: held-out leadership of the named lineage, within-lineage derivation versus added cross-lineage filter
    for gi, (g, xb, c, lab) in enumerate([(ld, 0.0, TEAL, "Lineage-distinct"), (sh, 2.0, RUST, "Shared-pathway")]):
        w, x = g["held_leads_within"].values, g["held_leads_cross"].values
        x0, x1 = xb - 0.3, xb + 0.3
        for u, v in zip(w, x):
            A.plot([x0, x1], [u, v], color=c, alpha=0.45, lw=0.8, zorder=2)
        A.scatter(np.full(len(w), x0), w, s=15, facecolors="white", edgecolors=c, lw=0.9, zorder=4)
        A.scatter(np.full(len(x), x1), x, s=17, color=c, edgecolors="white", lw=0.4, zorder=5)
        m0, m1 = np.median(w), np.median(x)
        A.plot([x0, x1], [m0, m1], color=DARK, lw=1.7, marker="D", ms=4, zorder=6)
        A.text(x0 - 0.09, m0, f"{m0:.1f}", ha="right", va="center", fontsize=S_NOTE, color=DARK)
        A.text(x1 + 0.09, m1, f"{m1:.1f}", ha="left", va="center", fontsize=S_NOTE, color=DARK)
        A.text(xb, -0.172, f"{lab} (n = {len(g)})\nmedian gain {np.median(x - w):+.1f} pp", transform=A.get_xaxis_transform(),
               ha="center", va="top", fontsize=S_NOTE, color=c, linespacing=1.25)
        if gi == 1:
            nf = g[(g["parent_lineage"] == "Neutrophil") & (g["state_name"] == "IFN")]
            if len(nf):
                yw, yc = float(nf["held_leads_within"].iloc[0]), float(nf["held_leads_cross"].iloc[0])
                A.annotate(f"Lung neutrophil IFN\n({yw:.1f} → {yc:.1f})", xy=(x1, yc), xytext=(x1 + 0.22, 30), fontsize=S_NOTE, color=RUST, ha="left", va="center",
                           arrowprops=dict(arrowstyle="-", color=RUST, lw=0.6, shrinkB=2))
    A.plot([-0.3, -0.3, 1.7, 1.7], [101, 104, 104, 101], color=DARK, lw=0.8, clip_on=False)
    A.text(0.7, 106, f"within only: {np.median(ld['held_leads_within']):.1f} vs {np.median(sh['held_leads_within']):.1f}", ha="center", va="bottom", fontsize=S_NOTE, color=DARK)
    A.axhline(50, color="#999999", ls=":", lw=0.8, zorder=0)
    A.set_xticks([-0.3, 0.3, 1.7, 2.3])
    A.set_xticklabels(["within\nonly", "+ filter", "within\nonly", "+ filter"])
    A.set(xlim=(-1.0, 3.6), ylim=(-4, 118), yticks=[0, 25, 50, 75, 100], ylabel="Named lineage leads,\nheld-out cancers (% of tumors)")
    ptitle(A, "a", f"Paired derivation, {len(r1)} pairs of 20 genes", dy=6)

    # b: change in within-lineage state fidelity when the cross-lineage filter is added
    for gi, (g, c) in enumerate([(ld, TEAL), (sh, RUST)]):
        dv = g["delta_state_prho"].values
        bp = B.boxplot([dv], positions=[gi], widths=0.42, patch_artist=True, showfliers=False, medianprops=dict(color=DARK, lw=1.3),
                       whiskerprops=dict(lw=0.6, color="#555555"), capprops=dict(lw=0.6, color="#555555"), boxprops=dict(lw=0.6, edgecolor=c))
        bp["boxes"][0].set_facecolor(c)
        bp["boxes"][0].set_alpha(0.25)
        B.scatter(gi + rng.uniform(-0.12, 0.12, len(dv)), dv, s=17, color=c, edgecolors="white", lw=0.4, zorder=4)
        B.text(gi, dv.max() + 0.02, mn(f"median {np.median(dv):+.3f}"), ha="center", va="bottom", fontsize=S_NOTE, color=DARK)
    top3 = sh.nsmallest(3, "delta_state_prho").reset_index(drop=True)
    for k, row in top3.iterrows():
        yv = float(row["delta_state_prho"])
        nm = str(row["state_name"]).replace("_", " ").lower().replace("hsp", "HSP").replace("ifn", "IFN")
        B.annotate(mn(f"{row['discovery_cancer']} {nm} ({yv:+.2f})"), xy=(1.0, yv), xytext=(0.72, [-0.45, -0.375, -0.30][k]),
                   fontsize=S_NOTE, color=RUST, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=RUST, lw=0.5, shrinkB=2))
    B.axhline(0, color="#999999", ls="--", lw=0.8, zorder=0)
    lab = []
    for g, name in ((ld, "Lineage-distinct"), (sh, "Shared-pathway")):
        lab.append(f"{name} (n = {len(g)})\n{g['held_state_prho_within'].median():+.3f} → {g['held_state_prho_cross'].median():+.3f}")
    B.set_xticks([0, 1])
    B.set_xticklabels(lab)
    B.set(xlim=(-0.5, 1.6), ylim=(-0.52, 0.22), yticks=[-0.4, -0.2, 0, 0.2], ylabel="Change in module tracking,\npartial ρ (filtered − within)")

    ptitle(B, "b", "State-module tracking after filtering", dx=-44, dy=6)

    # c: residual epithelial signal after an independent epithelial perturbation
    _tier_ranges(C, ss, "tl", [("abs_bleed_direct", "Direct score", SILVER, "o"), ("abs_bleed_refpost_oracle_f", "RefPost, exact fractions", TEAL, "D"),
                               ("abs_bleed_refpost_nnls_f", "RefPost, NNLS fractions", PLUM, "^")], signed=False)
    C.set(xlim=(0, 1.0), xticks=[0, 0.25, 0.5, 0.75, 1.0], xlabel="|ρ(X, E | P)|\n(median and interquartile range)")
    C.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ptitle(C, "c", "Epithelial perturbation in NSCLC mixtures", dx=-130)

    # d: response AUC before and after pruning with the melanoma-held-out core
    mel = r3[r3["cancer"] == "Melanoma"]
    n_of = {name.split(" (")[0]: int(n) for name, n in mel.groupby("cohort")["n"].first().items()}
    rows = [(k, f"{c} (SKCM)", f"{name}, {c} ({n_of[c]})", col) for k, name, col, order in
            [("Senbabaoglu_NK_cells", "Şenbabaoğlu NK", RUST, ["Gide", "Hugo", "Riaz", "Liu"]), ("Jiang2018_TIDE_Tex", "Jiang TIDE Tex", GOLD, ["Riaz", "Gide", "Hugo", "Liu"]),
             ("Fibroblast S01", "EcoTyper Fib S01", BLUE, ["Gide", "Hugo", "Liu", "Riaz"])] for c in order]
    n = len(rows)
    D.axvline(0.5, color="#999999", ls=":", lw=0.8, zorder=0)
    for sep in (7.5, 3.5):
        D.axhline(sep, color="#C9CED3", ls="--", lw=0.7, zorder=0)
    for i, (key, coh, lab_, c) in enumerate(rows):
        r = mel[(mel["signature"] == key) & (mel["cohort"] == coh)].iloc[0]
        a0, a1, da = float(r["auc_orig"]), float(r["auc_pruned"]), float(r["delta_auc"])
        y = n - 1 - i
        D.annotate("", xy=(a1, y), xytext=(a0, y), arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.32", color=c, lw=1.2, shrinkA=2, shrinkB=0), zorder=4)
        D.scatter([a0], [y], s=13, facecolors="white", edgecolors=GREY, lw=0.8, zorder=5)
        D.scatter([a1], [y], s=13, color=c, edgecolors="white", lw=0.3, zorder=6)
        D.text(max(a0, a1) + 0.025, y, mn(f"{da:+.3f}"), va="center", ha="left", fontsize=S_NOTE, color=DARK)
    D.set_yticks(range(n))
    D.set_yticklabels([r_[2] for r_ in rows][::-1])
    D.set_ylim(-0.7, n - 0.3)
    D.set(xlim=(0.26, 0.96), xticks=[0.3, 0.5, 0.7, 0.9], xlabel="Response AUC\n(○ unpruned → ● pruned core)")
    ptitle(D, "d", "Melanoma, four immunotherapy cohorts", dx=-124)
    # e: leave the discovery cancer out, including the additional lung series.
    E = fig.add_axes([0.085,0.075,0.385,0.183])
    d=pd.read_table(DATA/"validation/Fig_S20e_other_cohorts.tsv")
    assert len(d)==11 and (d.lead_second>d.lead_first).all()
    E.axhline(50,color="#999999",ls=":",lw=.8,zorder=0)
    labels=[]
    for i,(k,c,desc) in enumerate([("Breast",RUST,"Breast"),("NSCLC",TEAL,"Lung")]):
        q=d[d.discovery==k]
        assert q.n_first.nunique()==q.n_second.nunique()==1
        mat=100*q[["lead_first","lead_second"]].values
        a0,a1=2*i-.32,2*i+.32
        for y0,y1 in mat:E.plot([a0,a1],[y0,y1],color=c,lw=.8,alpha=.55,zorder=2)
        E.scatter(np.full(len(mat),a0),mat[:,0],s=14,edgecolor=c,facecolor="white",lw=.8,zorder=3)
        E.scatter(np.full(len(mat),a1),mat[:,1],s=16,edgecolor="white",facecolor=c,lw=.4,zorder=3)
        med=np.median(mat,axis=0)
        E.plot([a0,a1],med,color=DARK,marker="D",lw=1.35,ms=3.5,zorder=4)
        for xx,v,sgn in [(a0,med[0],-1),(a1,med[1],1)]:
            E.text(xx+sgn*.11,v,f"{v:.1f}",ha="left" if sgn>0 else "right",va="center",color=DARK,fontsize=S_NOTE)
        E.text(2*i,-.205,desc+f" discovery ({len(mat)} pairs)\n{q.n_first.iloc[0]} patients",transform=E.get_xaxis_transform(),ha="center",va="top",color=c,fontsize=S_NOTE)
    E.set(xlim=(-1,3),ylim=(-4,105),xticks=[-.32,.32,1.68,2.32],xticklabels=["within","+ filter"]*2,yticks=[0,25,50,75,100],ylabel="Named lineage leads\n(% of tumors)")
    ptitle(E,"e","Shared programs in additional cohorts")
    F=fig.add_axes([.605,.075,.375,.183])
    t=pd.read_table(DATA/"validation/Fig_S20f_paired_responses.tsv")
    for i,(ds,c,lbl) in enumerate([("GSE96583",TEAL,"T/NK"),("GSE306664",RUST,"Enriched T")]):
        z=t[t.cohort==ds][["unfiltered","filtered","matched"]].to_numpy()
        assert len(z)==[8,5][i]
        xx=np.array([-.75,0,.75])+3.15*i
        for u in z:F.plot(xx,u,color=c,lw=.7,alpha=.58,zorder=2)
        for j,pos in enumerate(xx):
            F.scatter(np.full(len(z),pos),z[:,j],s=14,edgecolors=c if j!=1 else "white",facecolors="white" if j!=1 else c,marker="s" if j==2 else "o",lw=.65,zorder=4)
        F.plot(xx,np.median(z,axis=0),color=DARK,lw=1.35,marker="D",ms=3.4,zorder=5)
        F.text(3.15*i,-.205,lbl+f" ({len(z)} donors)\n{ds}",transform=F.get_xaxis_transform(),ha="center",va="top",color=c,fontsize=S_NOTE)
    F.set(xlim=(-1.25,4.4),ylim=(0,.316),yticks=[0,.1,.2,.3],xticks=[-.75,0,.75,2.4,3.15,3.9],xticklabels=["Within","Filter","Match"]*2,ylabel="Change in mean percentile\nafter interferon-β")
    ptitle(F,"f","Paired responses to interferon-β",dx=-44)
    return finish(fig, 20)


FIGS = {1: sfig1, 2: sfig2, 3: sfig3, 4: sfig4, 5: sfig5, 6: sfig6, 7: sfig7, 8: sfig8, 9: sfig9, 10: sfig10, 11: sfig11, 12: sfig12, 13: sfig13, 14: sfig14, 15: sfig15, 16: sfig16, 17: sfig17, 18: sfig18, 19: sfig19, 20: sfig20}

if __name__ == "__main__":
    want = [int(a) for a in sys.argv[1:] if a.isdigit()] or sorted(FIGS)
    for n in want:
        plt.close(FIGS[n]())
