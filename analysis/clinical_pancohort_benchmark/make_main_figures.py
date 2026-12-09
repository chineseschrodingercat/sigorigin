"""Generate all 7 upgraded Nature Communications Main Figures (600 dpi PNG + SVG)
in strict narrative order (Option A: Figs. 1-7).
"""
import os
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, norm

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
FS = DATA / "figure_source" if (DATA / "figure_source").exists() else DATA
NEW_A = DATA / "clinical_pancohort_benchmark"
OUT = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript/figures"))
OUT.mkdir(parents=True, exist_ok=True)

fam = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "Liberation Sans"
plt.rcParams.update({
    "font.family": fam, "font.size": 7, "axes.titlesize": 7.5, "axes.titleweight": "bold",
    "axes.labelsize": 7, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
    "legend.fontsize": 6, "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})

TEAL, RUST, BLUE, GREY, GOLD, PLUM = "#007C76", "#BD5940", "#426A96", "#8C979A", "#D9A441", "#7A5C99"
LRUST = "#D9A08F"
W = 7.08  # 180 mm


def tag(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    fig.savefig(OUT / f"{stem}.svg")
    t = (OUT / f"{stem}.svg").read_text(encoding="utf8").replace("'Liberation Sans'", "Arial").replace("Liberation Sans", "Arial")
    (OUT / f"{stem}.svg").write_text(t, encoding="utf8")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg", flush=True)


def make_fig1(include_pending=False, stem="Figure_1"):
    pv = pd.read_csv(DATA / "clinical_reanalysis/published_vs_measured.tsv", sep="\t")
    ps = pd.read_csv(DATA / "clinical_reanalysis/patient_scores.tsv", sep="\t")
    pa = pd.read_csv(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_auc_and_paired_differences.tsv", sep="\t")
    re_ = pd.read_csv(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_random_effects.tsv", sep="\t")
    pool = re_[re_.omitted_study.eq("none")].set_index("measure")
    pcor = pd.read_csv(NEW_A / "pancohort_correlations.tsv", sep="\t")

    def roc(y, s):
        y = np.asarray(y).astype(int); s = np.asarray(s, float)
        thr = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
        tpr = [(s[y == 1] >= t).mean() for t in thr]; fpr = [(s[y == 0] >= t).mean() for t in thr]
        pos, neg = s[y == 1], s[y == 0]
        auc = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
        return np.array(fpr), np.array(tpr), auc

    fig = plt.figure(figsize=(W, 8.45))
    ga = fig.add_gridspec(1, 1, left=0.02, right=0.99, top=0.992, bottom=0.788)
    gb = fig.add_gridspec(1, 2, width_ratios=[0.85, 2.0], left=0.085, right=0.985, top=0.730, bottom=0.445, wspace=0.6)
    gc = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.35, 1.15], left=0.085, right=0.980, top=0.310, bottom=0.060, wspace=0.72)

    # a: the two estimands
    ax = fig.add_subplot(ga[0, 0]); ax.set_xlim(-2, 100); ax.set_ylim(0, 36.5); ax.axis("off"); tag(ax, "a", x=0.0, y=0.93)
    def box(x, y, w, h, text, fc, tc="black", bold=False, fs=6.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.15)
    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#3B3B3B", shrinkA=0, shrinkB=0))
    ax.text(3, 34.6, "Published response-group estimate", fontsize=7.3, fontweight="bold", color=RUST)
    ax.text(3, 15.4, "Patient-level estimate", fontsize=7.3, fontweight="bold", color=TEAL)
    yt, yb, h = 20.5, 3.0, 9.0; lt, lb = "#F6E3DC", "#DDEFEC"
    box(0.5, yt, 13, h, "Published\nIMvigor210 cohort", "#EEF1F2")
    box(18, yt + 4.9, 15, 4.1, "Responders", lt); box(18, yt, 15, 4.1, "Nonresponders", lt)
    box(37.5, yt, 17, h, "Group mode: one\nneutrophil profile and\nper-gene CV per group", lt)
    box(59, yt, 15, h, "Simulate profiles\nfrom each group's\nparameters", lt)
    box(78.5, yt, 21, h, "AUC over simulated\nprofiles: 0.968\n(scored unit: profile)", RUST, tc="white", bold=True)
    arrow(13.9, yt + h / 2, 17.6, yt + 6.9); arrow(13.9, yt + h / 2, 17.6, yt + 2.0)
    for x0, x1 in [(33.4, 37.1), (54.9, 58.6), (74.4, 78.1)]: arrow(x0, yt + h / 2, x1, yt + h / 2)
    ax.text(25.5, yt + h + 1.0, "outcome enters here", ha="center", fontsize=6, color=RUST, style="italic")
    box(0.5, yb, 13, h, "298 pretreatment\ntumors", "#EEF1F2")
    box(18, yb, 15, h, "Score each tumor\n(GSVA, outcome\nhidden)", lb)
    box(37.5, yb, 17, h, "One NeutIFN-15\nscore per patient", lb)
    box(59, yb, 15, h, "Join observed\nresponse\n68 R, 230 NR", lb)
    box(78.5, yb, 21, h, "AUC over patients:\n0.577\n(scored unit: patient)", TEAL, tc="white", bold=True)
    for x0, x1 in [(13.9, 17.6), (33.4, 37.1), (54.9, 58.6), (74.4, 78.1)]: arrow(x0, yb + h / 2, x1, yb + h / 2)
    ax.text(66.5, yb + h + 1.2, "outcome enters here", ha="center", fontsize=6, color=TEAL, style="italic")

    # b: ROC curves
    ax = fig.add_subplot(gb[0, 0]); tag(ax, "b", x=-0.36, y=1.03)
    m = ps[ps.study.eq("Mariathasan")]
    for col, c, lab in [("Neut_IFN15", TEAL, "NeutIFN-15"), ("IFNg_6", BLUE, "IFN-γ-6")]:
        fpr, tpr, a = roc(m.response_class, m[col])
        ax.plot(fpr, tpr, color=c, lw=1.2, label=f"{lab}, AUC {a:.3f}", ls="-" if col == "Neut_IFN15" else (0, (4, 1.5)))
    ax.plot([0, 1], [0, 1], ls=":", color="#999", lw=0.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1], xlabel="False-positive rate", ylabel="True-positive rate", aspect="equal")
    ax.set_title("IMvigor210 (68 R, 230 NR)", loc="left"); ax.set_anchor("N")
    ax.legend(loc="lower right", fontsize=5.6, handlelength=1.6, borderaxespad=0.2, title="Measured patients", title_fontsize=5.6)

    # c: forest plot of 9 publicly scored pretreatment cohorts (optionally + OAK/POPLAR access pending)
    ax = fig.add_subplot(gb[0, 1]); tag(ax, "c", x=-0.33, y=1.03)
    pre = pv[pv.timepoint.eq("PRE")].copy()
    pre["label"] = pre.study.replace({"Mariathasan": "IMvigor210"}) + " (" + pre.cancer + ")"
    sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values("measured_Neut_IFN15")
    if include_pending:
        pdg = pre[~np.isfinite(pre.measured_Neut_IFN15)].sort_values("published_Neut_IFN15")
        order = pd.concat([pdg, sc])
    else:
        order = sc.copy()
    ys = np.arange(len(order)) + 1.6
    for yv, (_, r) in zip(ys, order.iterrows()):
        if np.isfinite(r.measured_Neut_IFN15):
            ax.plot([r.measured_Neut_IFN15, r.published_Neut_IFN15], [yv, yv], color="#D5DADC", lw=1.3, zorder=1)
            ax.errorbar(r.measured_Neut_IFN15, yv, xerr=[[r.measured_Neut_IFN15 - r.ci_low_Neut_IFN15], [r.ci_high_Neut_IFN15 - r.measured_Neut_IFN15]],
                        fmt="o", ms=4, color=TEAL, mec="white", mew=0.4, elinewidth=0.9, capsize=0, zorder=3)
            ax.text(1.135, yv, f"{int(r.n_patients)}", va="center", ha="right", fontsize=6, color="#444")
        else:
            ax.text(0.22, yv, "access pending", va="center", ha="left", fontsize=5.8, color="#777", style="italic")
        ax.scatter(r.published_Neut_IFN15, yv, marker="D", s=16, facecolor="white", edgecolor="black", lw=0.9, zorder=4)
    p = pool.loc["Neut_IFN15"]
    ax.plot([p.pi_low, p.pi_high], [0, 0], color=TEAL, lw=0.8, zorder=2)
    ax.add_patch(Polygon([[p.ci_low, 0], [p.pooled, 0.3], [p.ci_high, 0], [p.pooled, -0.3]], closed=True, fc=TEAL, ec="none", zorder=3))
    ax.axhline(0.85, color="#B8BFC2", lw=0.6)
    ax.text(1.135, 0, "819", va="center", ha="right", fontsize=6, color="#444")
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.set(yticks=[0] + list(ys), yticklabels=["Random-effects summary"] + list(order.label), xlim=(0.2, 1.14), xticks=[0.2, 0.4, 0.6, 0.8, 1.0],
           xlabel="NeutIFN-15 AUC, responders versus nonresponders")
    ax.set_ylim(-0.75, ys[-1] + 0.7)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.text(1.135, ys[-1] + 0.62, "Patients", ha="right", va="bottom", fontsize=6, color="#444")
    ax.set_title("Eleven original pretreatment cohorts" if include_pending else "Nine public pretreatment cohorts", loc="left")
    ax.scatter([], [], marker="D", s=16, facecolor="white", edgecolor="black", lw=0.9, label="Published, simulated profiles")
    ax.errorbar([], [], xerr=[], fmt="o", ms=4, color=TEAL, label="Measured patients (95% CI)")
    ax.scatter([], [], marker="D", s=20, color=TEAL, label="Summary (95% CI; line, 95% PI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.40, -0.15), ncol=3, fontsize=5.9, handletextpad=0.3, columnspacing=1.1)

    # d: published vs measured
    ax = fig.add_subplot(gc[0, 0]); tag(ax, "d", x=-0.38, y=1.05)
    for pub, mea, lo, hi, c, mk, lab in [("published_Neut_IFN15", "measured_Neut_IFN15", "ci_low_Neut_IFN15", "ci_high_Neut_IFN15", TEAL, "o", "NeutIFN-15"),
                                         ("published_IFNg_6", "measured_IFNg_6", "ci_low_IFNg_6", "ci_high_IFNg_6", BLUE, "s", "IFN-γ-6")]:
        ax.errorbar(sc[pub], sc[mea], yerr=[sc[mea] - sc[lo], sc[hi] - sc[mea]], fmt="none", ecolor=c, elinewidth=0.6, alpha=0.55, zorder=2)
        ax.scatter(sc[pub], sc[mea], s=17, color=c, marker=mk, edgecolor="white", lw=0.4, label=lab, zorder=3)
    ax.plot([0.2, 1.03], [0.2, 1.03], ls=":", color="#999", lw=0.8)
    ax.set(xlim=(0.2, 1.03), ylim=(0.2, 1.03), xticks=[0.25, 0.5, 0.75, 1.0], yticks=[0.25, 0.5, 0.75, 1.0], xlabel="Published AUC", ylabel="Measured patient AUC", aspect="equal")
    ax.legend(loc="upper left", fontsize=5.8, handletextpad=0.1, borderaxespad=0.1)
    ax.set_title("Nine scored cohorts", loc="left"); ax.set_anchor("N")

    # e: paired difference
    ax = fig.add_subplot(gc[0, 1]); tag(ax, "e", x=-0.42, y=1.05)
    d = pa[pa.measure.eq("Neut_IFN15_minus_IFNg_6")].set_index("study")
    lab = {r.study: r.label for _, r in sc.iterrows()}
    yy = np.arange(len(sc)) + 1.6
    for yv, st in zip(yy, sc.study):
        r = d.loc[st]
        ax.errorbar(r.value, yv, xerr=[[r.value - r.ci_low], [r.ci_high - r.value]], fmt="o", ms=3.8, color="#3F4A4F", mec="white", mew=0.4, elinewidth=0.9, capsize=0)
    p = pool.loc["Neut_IFN15_minus_IFNg_6"]
    ax.plot([p.pi_low, p.pi_high], [0, 0], color="#3F4A4F", lw=0.8)
    ax.add_patch(Polygon([[p.ci_low, 0], [p.pooled, 0.3], [p.ci_high, 0], [p.pooled, -0.3]], closed=True, fc="#3F4A4F", ec="none", zorder=3))
    ax.axhline(0.85, color="#B8BFC2", lw=0.6); ax.axvline(0, color="#999", ls=":", lw=0.8)
    ax.set(yticks=[0] + list(yy), yticklabels=["Summary"] + [lab[s].split(" (")[0] for s in sc.study], xlim=(-0.4, 0.4), xticks=[-0.4, -0.2, 0, 0.2, 0.4],
           xlabel="AUC difference, NeutIFN-15 − IFN-γ-6")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.75, yy[-1] + 0.7)
    ax.text(-0.39, yy[-1] + 0.55, "IFN-γ-6 higher", fontsize=5.6, color="#666", ha="left", va="center")
    ax.text(0.39, yy[-1] + 0.55, "NeutIFN-15 higher", fontsize=5.6, color="#666", ha="right", va="center")
    ax.set_title("Same patients, two signatures", loc="left")

    # f: UPGRADED pan-cohort correlations across ALL 9 cohorts (n = 819)
    ax = fig.add_subplot(gc[0, 2]); tag(ax, "f", x=-0.65, y=1.05)
    rows = [
        ("ISG_RS", "ISG.RS\n(38 genes)"),
        ("ISG_RS_disjoint", "ISG.RS\n(disjoint)"),
        ("IFNG_GS_disjoint", "IFNG.GS\n(disjoint)"),
        ("IFNg_6", "IFN-γ-6"),
        ("NeuAbundance", "Neutrophil\nabundance"),
    ]
    rng = np.random.default_rng(7)
    ax.axvline(0, color="#999", ls=":", lw=0.8)
    for i, (k, l) in enumerate(rows[::-1]):
        sub = pcor[pcor.comparator.eq(k)]
        imv = sub[sub.study.eq("Mariathasan")].rho.iloc[0]
        oth = sub[sub.study.ne("Mariathasan")].rho.values
        jit = rng.uniform(-0.14, 0.14, len(oth))
        ax.scatter(oth, i + jit, s=13, facecolor=BLUE, edgecolor="white", lw=0.35, alpha=0.85, zorder=3)
        ax.scatter(imv, i, s=22, marker="D", facecolor=TEAL, edgecolor="white", lw=0.4, zorder=4)
        med = float(sub.rho.median())
        ax.plot([med, med], [i - 0.25, i + 0.25], color="black", lw=1.4, zorder=5)
        tx = 1.03 if med > 0.5 else med + 0.09
        ax.text(1.04, i, f"{med:.2f}", va="center", ha="left", fontsize=5.8, color="#222", fontweight="bold")
    ax.scatter([], [], s=13, facecolor=BLUE, edgecolor="white", label="8 other cohorts")
    ax.scatter([], [], s=20, marker="D", facecolor=TEAL, edgecolor="white", label="IMvigor210")
    ax.set(yticks=range(len(rows)), yticklabels=[l for _, l in rows[::-1]], xlim=(-0.30, 1.22), xticks=[-0.25, 0, 0.5, 1.0],
           xlabel="Spearman ρ with NeutIFN-15")
    ax.set_xticklabels(["−0.25", "0", "0.5", "1.0"])
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.legend(loc="upper left", fontsize=5.2, handletextpad=0.15, borderaxespad=0.15)
    ax.text(1.04, len(rows) - 0.42, "Med.", ha="left", va="bottom", fontsize=5.4, color="#555")
    ax.set_title("Nine-cohort correlates", loc="left")
    save_fig(fig, stem)


def make_fig2():
    runs = pd.read_csv(DATA / "open_group_simulation/open_group_runs.tsv", sep="\t")
    size = pd.read_csv(DATA / "open_group_simulation/open_group_size_summary.tsv", sep="\t")
    con = pd.read_csv(DATA / "open_group_simulation/inputs/contrasts.tsv", sep="\t")
    pj = json.loads((DATA / "open_group_simulation/open_patient_neutrophil.json").read_text())
    dobs = pd.read_csv(DATA / "clinical_and_mechanism_audit/mechanism/dependence_observed.tsv", sep="\t")
    dperm = pd.read_csv(DATA / "clinical_and_mechanism_audit/mechanism/dependence_permutation.tsv", sep="\t")

    def sel(level, disp, analysis):
        return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]

    fig = plt.figure(figsize=(W, 8.25))
    g1 = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.2, 0.85], left=0.245, right=0.985, top=0.965, bottom=0.735, wspace=0.38)
    g2 = fig.add_gridspec(1, 3, left=0.085, right=0.985, top=0.63, bottom=0.41, wspace=0.52)
    g3 = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], left=0.085, right=0.985, top=0.30, bottom=0.065, wspace=0.52)

    # a: observed labels
    ax = fig.add_subplot(g1[0, 0]); tag(ax, "a", x=-0.9, y=1.03)
    rows = [("Published (vendor Group mode)", 0.9681, None, "black", "D", "white"),
            ("Simulated: neutrophil, estimate CV", sel("neutrophil", "estimate", "observed").auc_NeutIFN15.iloc[0], None, RUST, "o", RUST),
            ("Simulated: neutrophil, patient CV", sel("neutrophil", "patient", "observed").auc_NeutIFN15.iloc[0], None, RUST, "o", "white"),
            ("Simulated: bulk, estimate CV", sel("bulk", "estimate", "observed").auc_NeutIFN15.iloc[0], None, RUST, "s", RUST),
            ("Simulated: bulk, patient CV", sel("bulk", "patient", "observed").auc_NeutIFN15.iloc[0], None, RUST, "s", "white"),
            ("Patient level: open neutrophil estimate", pj["auc"], pj["ci"], TEAL, "o", "white"),
            ("Patient level: measured whole tumor", 0.5774, (0.504, 0.652), TEAL, "o", TEAL)]
    for i, (lab, v, ci, c, mk, fc) in enumerate(rows[::-1]):
        if ci is not None: ax.plot(ci, [i, i], color=c, lw=1.1)
        ax.scatter(v, i, marker=mk, s=24, facecolor=fc, edgecolor=c, lw=1.0, zorder=3)
        ax.text(v + (0.05 if v < 0.85 else -0.05), i + 0.32, f"{v:.3f}", va="center", ha="left" if v < 0.85 else "right", fontsize=5.6, color="#333")
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.axhspan(1.5, 5.5, color="#F6E3DC", alpha=0.45, lw=0, zorder=0)
    ax.text(0.24, 4.45, "NNLS zero-fit sign flip\n(|AUC − 0.5| ≈ 0.5)", va="center", ha="left", fontsize=5.0, color="#8F3B27", style="italic")
    ax.set(yticks=range(len(rows)), yticklabels=[r[0] for r in rows[::-1]], xlim=(-0.03, 1.03), xticks=[0, 0.25, 0.5, 0.75, 1], xlabel="AUC, observed labels")
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.tick_params(axis="y", labelsize=6.3)
    ax.set_title("IMvigor210", loc="left")

    # b: permutations
    ax = fig.add_subplot(g1[0, 1]); tag(ax, "b", x=-0.1, y=1.03)
    pm = con[con.analysis == "permutation"].fixed_bulk_auc.values
    series = [("Measured patients", pm, con[con.analysis == "observed"].fixed_bulk_auc.iloc[0], TEAL),
              ("Bulk, patient CV", sel("bulk", "patient", "permutation").auc_NeutIFN15.values, sel("bulk", "patient", "observed").auc_NeutIFN15.iloc[0], LRUST),
              ("Bulk, estimate CV", sel("bulk", "estimate", "permutation").auc_NeutIFN15.values, sel("bulk", "estimate", "observed").auc_NeutIFN15.iloc[0], RUST),
              ("Neutrophil, estimate CV", sel("neutrophil", "estimate", "permutation").auc_NeutIFN15.values, sel("neutrophil", "estimate", "observed").auc_NeutIFN15.iloc[0], PLUM)]
    rng = np.random.default_rng(3)
    def strips(ax, series, lab_x=0.0):
        for i, (lab, v, obs, c) in enumerate(series):
            y = len(series) - 1 - i
            ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.5, color=c, alpha=0.75, lw=0)
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            ax.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec="black", lw=0.7))
            ax.plot([q2, q2], [y - 0.3, y + 0.3], color="black", lw=1.1)
            if obs is not None: ax.scatter(obs, y, marker="D", s=20, color="#D62728", edgecolor="white", lw=0.5, zorder=4)
            ax.text(lab_x, y + 0.36, lab, fontsize=6, color=c if c != LRUST else "#B5735F", va="bottom", fontweight="bold")
        ax.axvline(0.5, color="#999", ls=":", lw=0.8)
        ax.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1]); ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.5, len(series) - 0.1)
    strips(ax, series); ax.set_xlabel("AUC, 199 label permutations")
    ax.set_title("  Random labels", loc="left")

    # c: ECDF with clean compact legend!
    ax = fig.add_subplot(g1[0, 2]); tag(ax, "c", x=-0.32, y=1.03)
    short_labs = ["Measured", "Bulk, pat. CV", "Bulk, est. CV", "Neut., est. CV"]
    for (lab, v, obs, c), ls, sl in zip(series, ["-", (0, (1, 1)), (0, (4, 1.5)), (0, (4, 1, 1, 1))], short_labs):
        d = np.sort(np.abs(np.asarray(v) - 0.5)); ax.step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=c, lw=1.1, ls=ls, label=sl)
    ax.set(xlim=(0, 0.5), ylim=(0, 1.01), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1], xlabel="|AUC − 0.5|", ylabel="Cumulative fraction")
    ax.legend(loc="lower right", fontsize=5.0, handlelength=1.4, borderaxespad=0.15, labelspacing=0.2)
    ax.set_title("Distance from 0.5", loc="left")

    # d: cohort size
    ax = fig.add_subplot(g2[0, 0]); tag(ax, "d", x=-0.26, y=1.05)
    ns = [25, 50, 100, 200, 298]
    for lev, disp, c, lab, off, mk in [("measured", "fixed", TEAL, "Measured patients", -0.045, "o"), ("bulk", "patient", LRUST, "Bulk, patient CV", 0.0, "s"), ("bulk", "estimate", RUST, "Bulk, estimate CV", 0.045, "D")]:
        z = size[(size.level == lev) & (size.dispersion == disp)].set_index("n").reindex(ns)
        xs = np.array(ns) * np.exp(off * 2)
        ax.errorbar(xs, z.auc_median.values, yerr=[z.auc_median.values - z.auc_min.values, z.auc_max.values - z.auc_median.values], fmt=mk + "-", ms=3.3, lw=0.9, elinewidth=0.7, color=c, label=lab, capsize=0)
    ax.axhline(0.5, color="#999", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(0, 1.02), yticks=[0, 0.5, 1], xlabel="Patients", ylabel="AUC")
    ax.minorticks_off(); ax.legend(loc="lower right", fontsize=5.6, handlelength=1.4, borderaxespad=0.2)
    ax.set_title("Cohort size", loc="left")

    # e: precision vs effect size
    ax = fig.add_subplot(g2[0, 1]); tag(ax, "e", x=-0.26, y=1.05)
    z = size[(size.level == "bulk") & (size.dispersion == "estimate")].set_index("n").reindex(ns)
    nR = np.array([6, 11, 23, 46, 68])
    ax.plot(ns, np.sqrt(68 / nR), "--", color="#999", lw=0.8, label="1/√n scaling")
    ax.plot(ns, z.cv_R_median.values / z.cv_R_median.loc[298], "o-", color=RUST, ms=3.8, lw=0.9, label="CV of group estimate")
    ax.plot(ns, z.diff_median.values / z.diff_median.loc[298], "s-", color=GREY, ms=3.4, mfc="white", lw=0.9, label="Group difference")
    ax.set_xscale("log"); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], xlabel="Patients", ylabel="Relative to 298 patients", ylim=(0, 3.6), yticks=[0, 1, 2, 3])
    ax.minorticks_off(); ax.legend(loc="upper right", fontsize=5.6, handlelength=1.6, borderaxespad=0.2)
    ax.set_title("Precision, not effect size", loc="left")

    # f: FIXED y-axis so 0.372 point at target AUC=0.55 is NEVER clipped!
    ax = fig.add_subplot(g2[0, 2]); tag(ax, "f", x=-0.26, y=1.05)
    for disp, fc, off in [("estimate", RUST, -0.008), ("patient", "white", 0.008)]:
        q = sel("bulk", disp, "assigned_bulk_AUC")
        for t in [0.55, 0.65, 0.75]:
            v = q[np.isclose(q.target_auc, t)].auc_NeutIFN15.values
            ax.scatter(np.full(len(v), t + off) + rng.uniform(-0.004, 0.004, len(v)), v, s=7, facecolor=fc, edgecolor=RUST, lw=0.6, alpha=0.85)
            ax.plot([t + off - 0.012, t + off + 0.012], [np.median(v)] * 2, color="black", lw=1.0)
        ob = sel("bulk", disp, "observed").auc_NeutIFN15.iloc[0]
        ax.scatter(0.577 + off, ob, marker="D", s=14, facecolor=fc, edgecolor="#D62728", lw=0.9, zorder=4)
    ax.scatter([], [], s=7, facecolor=RUST, edgecolor=RUST, label="Bulk, estimate CV")
    ax.scatter([], [], s=7, facecolor="white", edgecolor=RUST, label="Bulk, patient CV")
    ax.scatter([], [], marker="D", s=14, facecolor="white", edgecolor="#D62728", lw=0.9, label="Observed labels")
    ax.plot([0.5, 1], [0.5, 1], ls=":", color="#999", lw=0.8)
    ax.set(xlim=(0.5, 0.8), ylim=(0.34, 1.02), xticks=[0.55, 0.65, 0.75], yticks=[0.4, 0.6, 0.8, 1.0], xlabel="Known patient-level AUC", ylabel="Simulated AUC")
    ax.legend(loc="lower right", fontsize=5.4, handlelength=0.8, borderaxespad=0.2)
    ax.set_title("Known patient-level AUC", loc="left")

    # g: Phi(z)
    ax = fig.add_subplot(g3[0, 0]); tag(ax, "g", x=-0.26, y=1.05)
    q = runs[(runs.level == "bulk") & (runs.dispersion == "estimate")]
    cols = {"permutation": "#B9C1C4", "size_scan": BLUE, "assigned_bulk_AUC": GOLD, "observed": "#D62728"}
    labs = {"permutation": "Permutation", "size_scan": "Subsample", "assigned_bulk_AUC": "Known AUC", "observed": "Observed"}
    mks = {"permutation": "o", "size_scan": "^", "assigned_bulk_AUC": "s", "observed": "D"}
    zz = np.linspace(-4, 9, 400); ax.plot(zz, norm.cdf(zz), color="black", lw=0.9, zorder=1, label="Φ(z)")
    for an in ["permutation", "size_scan", "assigned_bulk_AUC", "observed"]:
        w = q[q.analysis == an]
        ax.scatter(w.z_fixed, w.auc_NeutIFN15, s=8 if an != "observed" else 20, color=cols[an], marker=mks[an], lw=0, label=labs[an], zorder=4 if an == "observed" else 2)
    ax.axhline(0.5, color="#999", ls=":", lw=0.8); ax.axvline(0, color="#999", ls=":", lw=0.8)
    rho = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy="omit")[0]
    ax.text(0.97, 0.56, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", ha="right", fontsize=6)
    ax.set(xlim=(-4, 9), ylim=(-0.02, 1.02), yticks=[0, 0.5, 1], xticks=[-4, 0, 4, 8], xlabel="Welch z of measured group means", ylabel="Simulated AUC (bulk, estimate CV)")
    ax.legend(loc="lower right", fontsize=5.5, handlelength=1.0, borderaxespad=0.1, markerscale=0.9)
    ax.set_title("Simulated AUC tracks z", loc="left")

    # h: gene dependence
    ax = fig.add_subplot(g3[0, 1]); tag(ax, "h", x=-0.26, y=1.05)
    pos = 0; ticks = []
    for disp, c, name in [("patient", LRUST, "Patient CV"), ("estimate", RUST, "Estimate CV")]:
        for arm, fc in [("independent", c), ("all_gene_rank", "white")]:
            v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values
            ax.scatter(np.full(len(v), pos) + rng.uniform(-0.16, 0.16, len(v)), v, s=8, facecolor=fc, edgecolor=c, lw=0.7, zorder=3)
            ax.plot([pos - 0.27, pos + 0.27], [np.median(v)] * 2, color="black", lw=1.1, zorder=4)
            ax.text(pos + 0.33, np.median(v) + (0.03 if arm == "all_gene_rank" and disp == "patient" else 0), f"{np.median(v):.3f}", ha="left", va="center", fontsize=5.6)
            ticks.append((pos, "Indep." if arm == "independent" else "Retained")); pos += 1
        pos += 0.45
    ax.axhline(0.577, color=TEAL, lw=0.9, ls="--"); ax.text(4.2, 0.555, "Measured patients, 0.577", color=TEAL, fontsize=5.6, ha="right", va="top")
    ax.set(xticks=[t for t, _ in ticks], ylim=(0.4, 1.02), yticks=[0.5, 0.75, 1.0], ylabel="Simulated AUC, observed labels", xlim=(-0.55, 4.3))
    ax.set_xticklabels([l for _, l in ticks], fontsize=6)
    ax.text(0.5, 1.035, "Patient CV", ha="center", fontsize=6, color="#B5735F", fontweight="bold")
    ax.text(2.95, 1.035, "Estimate CV", ha="center", fontsize=6, color=RUST, fontweight="bold")
    ax.set_xlabel("Dependence between genes")
    ax.set_title("Gene dependence", loc="left", pad=11)

    # i: permutation null
    ax = fig.add_subplot(g3[0, 2]); tag(ax, "i", x=-0.1, y=1.05)
    def pv_fn(disp, arm): return dperm[(dperm.dispersion == disp) & (dperm.arm == arm)].auc.values
    ser = [("Estimate CV, independent genes", pv_fn("estimate", "independent"), None, RUST),
           ("Estimate CV, dependence retained", pv_fn("estimate", "all_gene_rank"), None, "#8A3F2B"),
           ("Patient CV, independent genes", pv_fn("patient", "independent"), None, LRUST),
           ("Patient CV, dependence retained", pv_fn("patient", "all_gene_rank"), None, "#B5735F"),
           ("Measured patients", pm, None, TEAL)]
    strips(ax, ser); ax.set_xlabel("AUC, 199 label permutations")
    ax.set_title("  Null, dependence retained", loc="left")
    save_fig(fig, "Figure_2")


def make_fig3():
    data = pd.read_excel(FS / "Figure_1.xlsx", sheet_name=None)
    df = pd.read_excel(FS / "Figure_2.xlsx", sheet_name="d lineage shares")
    df = df.loc[df.groupby(["cohort", "patient", "tissue"]).share.idxmax()]
    fig = plt.figure(figsize=(W, 5.95))
    layout = fig.add_gridspec(3, 3, height_ratios=[0.90, 1, 1], left=0.115, right=0.975, top=0.945, bottom=0.095, wspace=0.52, hspace=0.86)
    key = fig.add_subplot(layout[0, :]); key.set(xlim=(0, 29), ylim=(0, 3.2)); key.axis("off")
    key.text(-1.24, 3.12, "a", fontweight="bold", fontsize=9)
    # Declarative title!
    key.text(0, 3.04, "Leading lineage of the NeutIFN-15 rank score", fontsize=8, fontweight="bold")
    fills = {"Neutrophil": TEAL, "Epithelial": RUST, "Other myeloid": BLUE}
    for cohort, x0, title in [("CRC", 3.5, "Colorectal cancer"), ("NSCLC", 16.5, "Lung cancer")]:
        g = df[df.cohort.eq(cohort)].pivot(index="patient", columns="tissue", values="lineage").sort_index()
        key.text(x0, 2.40, title, fontweight="bold", fontsize=7.2)
        for site, yy in [("blood", 1.76), ("tumor", 1.08)]:
            for j, cell in enumerate(g[site]):
                color = fills[{"epithelial": "Epithelial", "myeloid": "Other myeloid"}.get(cell, cell)]
                key.add_patch(Rectangle((x0 + j * 0.86, yy - 0.23), 0.68, 0.46, facecolor=color, edgecolor="white", lw=0.45))
    for y, name in [(1.76, "Blood"), (1.08, "Tumor")]:
        key.text(0, y, name, va="center", fontsize=7.2)
    for j, (name, c) in enumerate(fills.items()):
        x = [3.5, 9.8, 15.8][j]
        key.scatter(x + 0.13, 0.32, s=24, marker="s", color=c)
        key.text(x + 0.65, 0.32, name, va="center", fontsize=6.8)

    axes = [fig.add_subplot(layout[r, c]) for r in (1, 2) for c in range(3)]
    for ax, l in zip(axes, "bcdefg"):
        tag(ax, l, x=-0.22, y=1.16)
    specs = [
        (axes[0], "b CRC source", ["Blood", "Tumor", "Adjacent\ncolon"], "Colorectal cancer (n = 11)\n(all cells)"),
        (axes[1], "c NSCLC source", ["Blood", "Tumor"], "Lung cancer (n = 5)\n(all cells)"),
        (axes[2], "d bladder source", ["Blood", "Adjacent\nbladder"], "Adjacent bladder (n = 15)\n(CD45+ immune cells)"),
    ]
    for ax, keyname, names, title in specs:
        vals = 100 * data[keyname].iloc[:, 1:].to_numpy(); x = np.arange(vals.shape[1])
        ax.plot(x, vals.T, lw=0.7, c="#A7B4B8", zorder=1)
        for j, col in enumerate([TEAL, RUST, "#7A7797"][:len(x)]):
            ax.scatter(np.full(len(vals), j), vals[:, j], s=15, c=col, edgecolors="white", linewidths=0.35, zorder=2)
            ax.plot([j - 0.11, j + 0.11], [np.median(vals[:, j])] * 2, color="black", lw=1.4, zorder=3)
        ax.set(xlim=(-0.3, len(x) - 0.7), ylim=(-2, 101), xticks=x, xticklabels=names, yticks=[0, 25, 50, 75, 100])
        ax.set_title(title, fontsize=7.0, linespacing=1.15)
    axes[0].set_ylabel("Neutrophil share of\npanel transcripts (%)")

    ax = axes[3]
    for j, (group, shape, color) in enumerate([("Observed", "o", TEAL), ("RNA matched", "s", "#E1BF92")]):
        z = data["e median and intervals"].query("quantity==@group").set_index("cohort").loc[["CRC", "NSCLC"]]
        med = z.median_difference_pp
        ax.errorbar(np.arange(2) + [-0.09, 0.09][j], med, yerr=[med - z.lower_95_percentile_pp, z.upper_95_percentile_pp - med],
                    fmt=shape, color="black", mfc=color, ms=4.5, lw=1.0, capsize=2, label=group)
    ax.axhline(0, color="0.55", ls=":", lw=0.8)
    ax.set(xlim=(-0.38, 1.38), ylim=(-33, 91), xticks=[0, 1], xticklabels=["CRC", "NSCLC"], title="RNA composition", ylabel="Blood minus tumor\n(percentage points)")
    ax.legend(loc="upper center", fontsize=5.8, handlelength=0.9, ncol=2, columnspacing=0.7)

    patients = data["e individual and fg"]
    for ax, cohort, title in [(axes[4], "CRC", "CRC neutrophils (n = 11)"), (axes[5], "NSCLC", "NSCLC neutrophils (n = 5)")]:
        z = patients.query("cohort==@cohort")
        x, y = z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score
        ax.plot([2, 9.5], [2, 9.5], ls=":", c="0.55", lw=0.8)
        ax.scatter(x, y, s=20, c=TEAL, edgecolors="black", linewidth=0.4)
        ax.text(0.05, 0.87, f"ρ = {spearmanr(x, y).statistic:.2f}", transform=ax.transAxes, fontsize=6.5)
        ax.set(xlim=(2, 9.5), ylim=(2, 9.5), title=title, xlabel="Blood expression score")
    axes[4].set_ylabel("Tumor expression score")
    save_fig(fig, "Figure_3")


def make_fig4():
    f2 = pd.read_excel(FS / "Figure_2.xlsx", sheet_name=None)
    fig, g = plt.subplots(3, 3, figsize=(W, 7.15))
    fig.subplots_adjust(left=0.125, right=0.980, bottom=0.095, top=0.935, wspace=0.68, hspace=0.98)
    a, b, c, d, e, f, g_crc, g_lung, g_drop = g.flat
    for ax, letter in zip(g.flat, "abcdefghi"):
        tag(ax, letter, x=-0.24, y=1.10)

    def series_plot(ax, wide, labels, title, ylabel="", ymax=75):
        cols_c = [TEAL, RUST, "#7A7797"]
        x = np.arange(len(labels))
        for row in wide.to_numpy() * 100:
            ax.plot(x, row, color="#A7B4B8", lw=0.7, alpha=0.85, zorder=1)
        for i, m in enumerate(wide.columns):
            ax.scatter(np.full(len(wide), i), wide[m] * 100, s=13, color=cols_c[i], edgecolors="white", linewidths=0.35, zorder=2)
            med = wide[m].median() * 100
            ax.plot([i - 0.10, i + 0.10], [med, med], color="black", lw=1.4, zorder=3)
        ax.set(xticks=x, xticklabels=labels, xlim=(-0.25, len(labels) - 0.75), ylim=(-2, ymax), ylabel=ylabel, title=title)
        ax.set_yticks(np.arange(0, ymax + 1, 25))

    series_plot(a, f2["CRC rank contributions"].set_index("patient")[["blood", "tumor", "normal"]], ["Blood", "Tumor", "Adjacent\ncolon"], "Colorectal cancer (n = 11)", "Neutrophil share of\nscore increment (%)")
    series_plot(b, f2["NSCLC rank contributions"].set_index("patient")[["blood", "tumor"]], ["Blood", "Tumor"], "Lung cancer (n = 5)")

    doub = f2["c one-lineage doubling"]
    for i, co in enumerate(["CRC", "NSCLC"]):
        g2 = doub[doub.cohort.eq(co)].pivot(index="patient", columns="tissue", values="v")[["blood", "tumor"]] * 100
        for vals in g2.to_numpy(): c.plot([i - 0.15, i + 0.15], vals, color="#ACB8BC", lw=0.7)
        for shift, site, col in [(-0.15, "blood", TEAL), (0.15, "tumor", RUST)]:
            xx = i + shift; vals = g2[site]
            c.scatter(np.full(len(vals), xx), vals, s=10, c=col, edgecolors="white", linewidths=0.3)
            c.plot([xx - 0.075, xx + 0.075], [vals.median()] * 2, color="black", lw=1.4)
    c.set(xlim=(-0.42, 1.42), xticks=[0, 1], xticklabels=["CRC", "NSCLC"], ylabel="Score increase (pp)", title="Neutrophil NeutIFN-15 ×2")
    c.set_ylim(bottom=-0.2)
    c.legend(handles=[Line2D([], [], marker="o", ls="", mfc=TEAL, mec="black", mew=0.35, ms=4, label="Blood"),
                      Line2D([], [], marker="o", ls="", mfc=RUST, mec="black", mew=0.35, ms=4, label="Tumor")], loc="upper right", fontsize=5.8)

    full = f2["d lineage shares"]
    lineages = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
    heat = full.groupby(["lineage", "cohort", "tissue"]).share.median().unstack(["cohort", "tissue"])
    heat = heat.loc[lineages, [("CRC", "blood"), ("CRC", "tumor"), ("NSCLC", "blood"), ("NSCLC", "tumor")]] * 100
    cmap = LinearSegmentedColormap.from_list("teal", ["#FFFFFF", "#8ACBC7", "#26928C"])
    im = d.imshow(heat, aspect="auto", vmin=0, vmax=60, cmap=cmap, interpolation="nearest")
    for r in range(heat.shape[0]):
        for cc in range(heat.shape[1]):
            d.text(cc, r, f"{heat.iloc[r, cc]:.0f}", ha="center", va="center", fontsize=6.2)
    d.set(xticks=range(4), xticklabels=["CRC\nblood", "CRC\ntumor", "Lung\nblood", "Lung\ntumor"], yticks=range(7),
          yticklabels=["Neutrophil", "Other myeloid", "Epithelial", "T/NK", "B", "Stromal", "Other"], title="Source by lineage")
    d.tick_params(axis="both", length=0, pad=2.5)
    for sp in d.spines.values(): sp.set_visible(True); sp.set_linewidth(0.7)
    bar = d.inset_axes([0, -0.44, 1, 0.065])
    cb = fig.colorbar(im, cax=bar, orientation="horizontal", ticks=[0, 20, 40, 60])
    cb.ax.tick_params(length=2, labelsize=5.8, pad=1); cb.set_label("Median share of increment (%)", size=6.2, labelpad=2)

    for ax, sheet, gates, names, title in [
        (e, "GSE111907 correlates", ["epithelial", "immune", "fibroblast", "endothelial"], ["EpCAM+", "CD45+", "Fibroblast", "Endothelial"], "Intact lung tumor (n = 26)"),
        (f, "GSE184398 correlates", ["epithelial", "myeloid", "Tconv", "Treg"], ["Tumor gate", "Myeloid", "Tconv", "Treg"], "Viable tumor digest (n = 92)"),
    ]:
        rr = f2[sheet].set_index("gate").loc[gates]
        for j, (_, v) in enumerate(rr.iterrows()):
            ax.errorbar(v.rho, 3 - j, xerr=[[v.rho - v.rho_bootstrap_025], [v.rho_bootstrap_975 - v.rho]],
                        fmt="o", ms=4.3, mfc=BLUE, mec="black", mew=0.5, ecolor="black", elinewidth=0.85, capsize=2)
        ax.axvline(0, color="#96A1A6", lw=0.7, ls=":")
        ax.set(xlim=(-0.23, 1.0), ylim=(-0.5, 3.5), xticks=[0, 0.5, 1], yticks=[3, 2, 1, 0], yticklabels=names, title=title, xlabel="Bulk–sorted Spearman ρ")

    rec = f2["g h expression recovery"]
    for ax, co, n_pat in [(g_crc, "CRC", 11), (g_lung, "NSCLC", 5)]:
        part = rec[rec.cohort.eq(co)]
        for rule, color, mark, name in [("other_cancer", BLUE, "s", "Other cancer"), ("same_cancer_other_patients", RUST, "o", "Same cancer")]:
            q = part[part.reference.eq(rule)].set_index("tissue").loc[["blood", "tumor"]]
            ax.plot([0, 1], q.estimated_rho, marker=mark, ms=3.5, color=color, lw=1.0, label=name)
        ax.axhline(0, color="#999", ls=":", lw=0.7)
        ax.set(xlim=(-0.25, 1.25), ylim=(-0.48, 1.08), xticks=[0, 1], xticklabels=["Blood", "Tumor"], yticks=[-0.4, 0, 0.4, 0.8],
               title=f"{co} recovery (n = {n_pat})", ylabel="Inferred vs observed (ρ)" if co == "CRC" else "")
    g_crc.legend(fontsize=5.6, loc="lower left", handlelength=1.1)

    z = f2["i GSVA ablation"].query("removed == 'Neutrophil'")
    for j, (co, color) in enumerate([("CRC", TEAL), ("NSCLC", RUST)]):
        v = z[z.cohort.eq(co)].pivot(index="patient", columns="tissue", values="score_loss")[["blood", "tumor"]]
        xx = np.array([0, 1]) + (0.07 * j - 0.035)
        g_drop.plot(xx, v.T, color=color, alpha=0.3, lw=0.55)
        g_drop.plot(xx, v.median(), color=color, marker="o", ms=3.2, lw=1.2, label=co)
    g_drop.set(xticks=[0, 1], xticklabels=["Blood", "Tumor"], xlim=(-0.18, 1.18), ylabel="Reduction in GSVA score", title="Remove neutrophil RNA")
    g_drop.legend(fontsize=5.8, loc="upper right", handlelength=1.1)
    save_fig(fig, "Figure_4")


def make_fig5():
    disp = pd.read_parquet(FS / "Figure_3a_CRC_centroids.parquet")
    paired = pd.read_csv(FS / "Figure_3b_CRC_lineage_shares.tsv", sep="\t")
    nuc = pd.read_csv(FS / "Figure_3b_nuclear.tsv", sep="\t")
    hn = pd.read_csv(FS / "Figure_3cd_HNSCC_shares.tsv", sep="\t")
    vis = pd.read_csv(DATA / "spatial_validation/results/visium_section_summary.tsv", sep="\t").query('category == "epithelial singlet"').set_index("patient")
    gq = pd.read_csv(NEW_A / "geomx_patient_quantitative.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 7.65))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 0.92], left=0.105, right=0.975, top=0.955, bottom=0.068, wspace=0.40, hspace=0.52)
    a, b, c, d, e, f = [fig.add_subplot(gs[r, col]) for r in range(3) for col in range(2)]
    for ax, letter in zip([a, b, c, d, e, f], "abcdef"):
        tag(ax, letter, x=-0.22, y=1.05)

    # a: Xenium spatial map (Patient P3 explicitly noted; neutrophils plotted last & crisper!)
    a.set_title("Four-probe signal in CRC tumor (P3)", loc="left", pad=6)
    positive = disp.four_probe_count.gt(0)
    pos = a.get_position()
    phys_ratio = (pos.width * fig.get_figwidth()) / (pos.height * fig.get_figheight())
    xl = disp.x_centroid.agg(["min", "max"]); yl = disp.y_centroid.agg(["min", "max"])
    h = 1.09 * max(yl["max"] - yl["min"], (xl["max"] - xl["min"]) / phys_ratio)
    w = h * phys_ratio
    cx = (xl["min"] + xl["max"]) / 2; cy = (yl["min"] + yl["max"]) / 2
    a.set(xlim=(cx - w / 2, cx + w / 2), ylim=(cy + h / 2, cy - h / 2), xticks=[], yticks=[])
    for sp in a.spines.values(): sp.set_visible(True); sp.set_linewidth(0.8)
    a.scatter(disp.loc[~positive, "x_centroid"], disp.loc[~positive, "y_centroid"], s=0.32, c="#DCE0E3", lw=0, rasterized=True, zorder=1)
    for lin, col, sz, zo in [("Other or unlinked", "#758396", 0.55, 2), ("Epithelial", RUST, 0.65, 3), ("Neutrophil", TEAL, 2.0, 5)]:
        sel = positive & disp.lineage.eq(lin)
        a.scatter(disp.loc[sel, "x_centroid"], disp.loc[sel, "y_centroid"], s=sz, c=col, lw=0, rasterized=True, zorder=zo)
    sx = cx - w * 0.455; sy = cy + h * 0.432
    a.plot([sx, sx + 500], [sy, sy], lw=1.6, c="black", solid_capstyle="butt")
    a.text(sx + 250, sy - 85, "500 µm", ha="center", va="bottom", fontsize=6.2)
    handles = [Line2D([], [], marker="o", ls="", mfc=col, mec="none", ms=4.2, label=lab)
               for lab, col in [("Epithelial", RUST), ("Neutrophil", TEAL), ("Other or unlinked", "#758396"), ("No probe detected", "#DCE0E3")]]
    a.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=2, frameon=False,
             borderaxespad=0, columnspacing=0.85, handlelength=0.7, handletextpad=0.35, labelspacing=0.18, fontsize=6.2)

    # b: Xenium nuclear / all / BD Rhapsody
    b.set_title("Colorectal tumors, matched by patient (n = 10)", loc="left", pad=6)
    authored = paired[paired.label_rule == "author"]
    for lineage, color, offset in [("epithelium", RUST, -0.065), ("neutrophil", TEAL, 0.065)]:
        vals = authored.pivot(index="patient", columns="assay", values="fraction_from_" + lineage)[["Xenium", "BD_Rhapsody"]] * 100
        selected = nuc[(nuc.compartment == "nuclear") & (nuc.probe == "four_probes") & (nuc.assignment == ("author_epithelium" if lineage == "epithelium" else "author_neutrophil"))].set_index("patient")
        vals.insert(0, "Nuclear", 100 * selected.share)
        for jitter, (_, row) in zip(np.linspace(-0.048, 0.048, len(vals)), vals.iterrows()):
            xs = np.array([0, 1, 2]) + offset + jitter
            b.plot(xs, row, color=color, lw=0.7, alpha=0.5)
            b.scatter(xs, row, color=color, s=14, edgecolor="white", linewidth=0.3, zorder=3)
        b.plot(np.array([0, 1, 2]) + offset, vals.median(), color=color, lw=2.0, zorder=4)
        for x, yv in zip(np.array([0, 1, 2]) + offset, vals.median()):
            b.plot(x, yv, marker="s", ms=4.2, color=color, mec="black", mew=0.55, zorder=5)
    b.set(xlim=(-0.25, 2.25), ylim=(-3, 102), yticks=[0, 25, 50, 75, 100], xticks=[0, 1, 2],
          xticklabels=["Xenium\nnuclear", "Xenium\nall", "BD\nRhapsody"], ylabel="Share of four-probe signal (%)")

    # c: CD66b-high fractions
    c.set_title("CD66b-high barcodes in head and neck tumors", loc="left", pad=6)
    m = hn.set_index("sample")[["cell_share", "RNA_share", "target_share"]] * 100
    for off, (_, row) in zip(np.linspace(-0.075, 0.075, len(m)), m.iterrows()):
        xs = np.array([0, 1, 2]) + off
        c.plot(xs, row.to_numpy(float), color="#B7C0C6", lw=0.72, zorder=1)
        c.scatter(xs, row.to_numpy(float), color=TEAL, edgecolors="white", linewidths=0.28, s=14, zorder=2)
    for x, yv in zip([0, 1, 2], m.median().to_numpy(float)):
        c.plot([x - 0.14, x + 0.14], [yv, yv], lw=1.8, color="#121517", zorder=6)
    c.set(xlim=(-0.33, 2.33), ylim=(-1, 32), yticks=[0, 10, 20, 30], xticks=[0, 1, 2],
          xticklabels=["Barcodes", "All RNA", "NeutIFN-15 RNA"], ylabel="CD66b-high share (%)")

    # d: CD66b-high relative density
    d.set_title("NeutIFN-15 density in CD66b-high barcodes", loc="left", pad=6)
    rat = hn.set_index("sample").density_high_vs_rest
    idx_s = sorted(rat.index, key=lambda v: int(v.split("-")[0][2:].replace("TS", "")))
    yy = np.arange(len(idx_s))[::-1]
    d.axvline(1, ls="--", lw=0.8, c="black", zorder=0)
    for jj, who in zip(yy, idx_s):
        d.plot([1, rat.at[who]], [jj, jj], color="#A5B2BA", lw=1.2)
    d.scatter(rat[idx_s], yy, s=20, c=TEAL, edgecolor="white", lw=0.35, zorder=2)
    d.set(xlim=(0.55, 1.92), ylim=(-0.75, len(idx_s) - 0.25), xticks=[0.6, 1.0, 1.4, 1.8], yticks=yy, yticklabels=idx_s,
          xlabel="NeutIFN-15 per RNA UMI, high / remainder")
    d.tick_params(axis="y", labelsize=6.0)

    # e: Visium HD
    e.set_title("Visium HD · colorectal tumors (n = 3)", loc="left", pad=6)
    for j, patient in enumerate(vis.index):
        v = 100 * vis.loc[patient, ["share_xenium4", "share_other11", "share_panel15"]].astype(float)
        e.plot(np.arange(3), v, marker=["s", "o", "^"][j], ms=3.5, lw=1.0, color=[BLUE, TEAL, RUST][j], label=patient.replace("CRC", ""))
    e.set(xticks=[0, 1, 2], xticklabels=["Xenium 4", "Other 11", "All 15"], xlim=(-0.3, 2.3), ylim=(0, 73),
          ylabel="Panel counts in\nepithelial bins (%)")
    e.legend(ncol=3, loc="lower center", frameon=False, fontsize=6, handlelength=1, handletextpad=0.3, columnspacing=0.7)

    # f: UPGRADED GeoMx quantitative PanCK+ vs PanCK- expression across 10 CRC patients!
    f.set_title("GeoMx · CRC segments (n = 10)", loc="left", pad=6)
    piv = gq.pivot(index="patient", columns="mask", values="median_mean_log2_q3")
    rho_g = spearmanr(piv["PanCK+"], piv["PanCK-"]).statistic
    f.plot([3.6, 6.8], [3.6, 6.8], ls=":", color="#999", lw=0.8)
    det = gq[gq["mask"].eq("PanCK+")].set_index("patient")["genes_detected_in_at_least_one_region"]
    for pat in piv.index:
        x_val = piv.loc[pat, "PanCK-"]
        y_val = piv.loc[pat, "PanCK+"]
        full15 = int(det.loc[pat]) == 15
        f.scatter(x_val, y_val, s=26, marker="o" if full15 else "^",
                  facecolor=RUST if full15 else GOLD, edgecolor="black", lw=0.5, zorder=3)
    f.scatter([], [], s=22, marker="o", facecolor=RUST, edgecolor="black", lw=0.5, label="15/15 > LOQ (9/10)")
    f.scatter([], [], s=22, marker="^", facecolor=GOLD, edgecolor="black", lw=0.5, label="14/15 > LOQ (1/10)")
    f.text(0.04, 0.95, f"Spearman ρ = {rho_g:.2f}\nPanCK+ 4.81 vs PanCK− 5.14", transform=f.transAxes, va="top", fontsize=5.5, color="#222")
    f.set(xlim=(3.7, 6.7), ylim=(3.55, 6.75), xticks=[4, 5, 6], yticks=[4, 5, 6],
          xlabel="Stromal (PanCK−) mean log$_2$(1 + Q3)", ylabel="Epithelial (PanCK+) mean log$_2$(1 + Q3)", aspect="equal")
    f.legend(loc="lower right", fontsize=5.1, handletextpad=0.2, borderaxespad=0.15)
    save_fig(fig, "Figure_5")


def make_fig6():
    rna = pd.read_csv(FS / "Figure_4a_b_organoid_RNA.tsv", sep="\t")
    pro = pd.read_csv(FS / "Figure_4c_organoid_proteins.tsv", sep="\t")
    dm = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/depmap_model_scores.tsv", sep="\t")
    px = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/pdx_model_scores.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 5.2))
    g1 = fig.add_gridspec(1, 3, width_ratios=[0.7, 0.7, 2.3], left=0.08, right=0.94, top=0.94, bottom=0.615, wspace=0.5)
    g2 = fig.add_gridspec(1, 3, left=0.08, right=0.985, top=0.44, bottom=0.095, wspace=0.42)

    for k, (study, title, ylab, lim) in enumerate([
        ("Colorectal 2019", "Colorectal (4 models)", "Mean log$_2$(1 + normalized expression)", (0, 12)),
        ("Lung squamous GSE233468", "Lung squamous (2)", "Mean log$_2$(1 + CPM)", (0, 8)),
    ]):
        ax = fig.add_subplot(g1[0, k]); tag(ax, "ab"[k], x=-0.46, y=1.04)
        z = rna[rna.study.eq(study)]
        for _, r in z.iterrows(): ax.plot([0, 1], [r.baseline, r.stimulated], color="#A7B4B8", lw=0.9, zorder=1)
        ax.scatter(np.zeros(len(z)), z.baseline, s=20, color="white", edgecolor="#555", lw=0.8, zorder=2)
        ax.scatter(np.ones(len(z)), z.stimulated, s=20, color=TEAL, edgecolor="white", lw=0.5, zorder=2)
        ax.set(xlim=(-0.35, 1.35), ylim=lim, xticks=[0, 1], xticklabels=["Control", "IFN-γ\n48 h"], ylabel=ylab)
        ax.yaxis.label.set_size(6.3); ax.set_title(title, loc="left", fontsize=7)

    # c: FIXED protein symbols are UPRIGHT ROMAN (not italic!)
    ax = fig.add_subplot(g1[0, 2]); tag(ax, "c", x=-0.1, y=1.04)
    proteins = [g for g in "IFIT1 MX1 HERC5 ISG15 IFIT3 RSAD2 GBP1 IFIT2 PARP9 UBE2L6 PARP14 APOL6".split() if g in set(pro.gene)]
    H = pro.pivot(index="model", columns="gene", values="protein_log2FC")[proteins]
    cmap = LinearSegmentedColormap.from_list("d", ["#3B6AA0", "#F7F7F7", "#B5452E"])
    im = ax.imshow(H.values, cmap=cmap, norm=TwoSlopeNorm(0, -4, 4), aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            v = H.values[i, j]; ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=5.6, color="white" if abs(v) > 3 else "black")
    ax.set(xticks=range(len(proteins)), yticks=range(H.shape[0]), yticklabels=H.index)
    ax.set_xticklabels(proteins, rotation=45, ha="right", fontsize=6.2, style="normal")
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_title("Colorectal organoid proteins after IFN-γ", loc="left", fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015); cb.set_label("log$_2$ fold change", fontsize=6.3); cb.ax.tick_params(labelsize=6); cb.set_ticks([-4, -2, 0, 2, 4])

    ax = fig.add_subplot(g2[0, 0]); tag(ax, "d", x=-0.26, y=1.05)
    cnt = dm.panel_genes_ge_1.value_counts().reindex(range(0, 16), fill_value=0)
    ax.bar(cnt.index, cnt.values, width=0.8, color=BLUE)
    ax.axvline(dm.panel_genes_ge_1.median(), color="black", lw=0.9, ls="--")
    ax.text(dm.panel_genes_ge_1.median() - 0.4, cnt.max() * 1.02, f"median {int(dm.panel_genes_ge_1.median())}", ha="right", va="top", fontsize=6)
    ax.set(xlim=(-0.6, 15.6), xticks=[0, 5, 10, 15], xlabel="Panel genes at ≥1 TPM", ylabel="Cancer cell lines")
    ax.set_title("Panel genes detected", loc="left")

    for k, (df, title, unit) in enumerate([(dm, f"Cancer cell lines (n = {len(dm):,})", 1.6), (px, f"Xenografts, human reads (n = {len(px)})", 9)]):
        ax = fig.add_subplot(g2[0, k + 1]); tag(ax, "ef"[k], x=-0.26, y=1.05)
        rho = spearmanr(df.ISG_RS_disjoint, df.Neut_IFN15)[0]
        ax.scatter(df.ISG_RS_disjoint, df.Neut_IFN15, s=unit, color=TEAL, alpha=0.45 if k == 0 else 0.9, lw=0, rasterized=(k == 0))
        ax.plot([-1, 1], [-1, 1], ls=":", color="#999", lw=0.8)
        ax.text(0.05, 0.95, f"Spearman ρ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=6.3)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], xlabel="ISG.RS score, shared genes removed", ylabel="NeutIFN-15 score", aspect="equal")
        ax.set_title(title, loc="left")
    save_fig(fig, "Figure_6")


def make_fig7():
    """Main Figure 7: 4-cancer (46 tumors: CRC, NSCLC, Melanoma, Bladder) x 28-signature
    Source-Fidelity Atlas & exact specimen-level Phase Diagram + 216-gene IFN screen.
    """
    sum28 = pd.read_csv(NEW_A / "source_fidelity_4cancers_28sigs_summary.tsv", sep="\t")
    ph28 = pd.read_csv(NEW_A / "source_fidelity_4cancers_28sigs_phase.tsv", sep="\t")
    pat28 = pd.read_csv(NEW_A / "source_fidelity_4cancers_28sigs_patients.tsv", sep="\t")
    screen = pd.read_csv(FS / "IFN_source_gene_summary.tsv", sep="\t")

    lineages = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
    lin_labels = ["Neut", "Myel", "Tum/Ep", "T/NK", "B", "Str", "Oth"]

    sig_order = [
        "NeutIFN-15", "ISG.RS", "IFN-gamma-6", "Neutrophil abundance",
        "IMmotion150 Teff", "CD8 exhaustion", "TLS / B-cell", "Ayers 18-gene GEP",
        "IMmotion150 Myeloid", "IMmotion150 Angio", "Pan-F-TBRS (CAF)",
        "Monocyte/macrophage S03", "Monocyte/macrophage S08",
        "Fibroblast S03", "Fibroblast S05",
    ]
    sig_disp = [
        "NeutIFN-15", "ISG.RS", "IFN-γ-6", "Neutrophil abund.",
        "IMmotion150 T-eff", "CD8 exhaustion", "TLS / B-cell", "Ayers 18-gene GEP",
        "IMmotion150 Myeloid", "IMmotion150 Angio", "Pan-F-TBRS (CAF)",
        "Mono./mac. S03 (faith.)", "Mono./mac. S08 (mix)",
        "Fibroblast S03 (faith.)", "Fibroblast S05 (hijack)",
    ]
    parent_box = {
        "NeutIFN-15": "Neutrophil", "ISG.RS": "epithelial", "IFN-gamma-6": None,
        "Neutrophil abundance": "Neutrophil", "IMmotion150 Teff": "T_NK",
        "CD8 exhaustion": "T_NK", "TLS / B-cell": "B", "Ayers 18-gene GEP": "T_NK",
        "IMmotion150 Myeloid": "myeloid", "IMmotion150 Angio": "stroma", "Pan-F-TBRS (CAF)": "stroma",
        "Monocyte/macrophage S03": "myeloid", "Monocyte/macrophage S08": "myeloid",
        "Fibroblast S03": "stroma", "Fibroblast S05": "stroma",
    }

    fig = plt.figure(figsize=(W, 8.45))
    gtop_a = fig.add_gridspec(1, 2, left=0.205, right=0.585, top=0.955, bottom=0.520, wspace=0.10)
    gtop_b = fig.add_gridspec(1, 2, left=0.610, right=0.985, top=0.955, bottom=0.520, wspace=0.10)
    gbot = fig.add_gridspec(1, 2, width_ratios=[1.48, 0.92], left=0.095, right=0.980, top=0.365, bottom=0.068, wspace=0.30)

    cm = LinearSegmentedColormap.from_list("contrib", ["#FAF9F4", "#BCDBD4", "#5DA49F", "#12585B"])
    co_specs = [
        (gtop_a[0, 0], "CRC", "CRC (n = 11)", "a", True),
        (gtop_a[0, 1], "NSCLC", "NSCLC (n = 5)", None, False),
        (gtop_b[0, 0], "Melanoma", "Melanoma (n = 22)", "b", False),
        (gtop_b[0, 1], "Bladder", "Bladder (n = 8)", None, False),
    ]
    for gspec, co, title, letter, show_y in co_specs:
        ax = fig.add_subplot(gspec)
        if letter:
            tag(ax, letter, x=-0.16 if letter == "a" else -0.10, y=1.03)
        sub = sum28.query("cohort == @co and tissue == 'tumor'").pivot(
            index="signature", columns="lineage", values="median_score_share"
        ).reindex(index=sig_order, columns=lineages)
        im = ax.imshow(100 * sub.to_numpy(), aspect="auto", vmin=0, vmax=75, cmap=cm, interpolation="nearest", origin="upper")
        ax.set(xticks=np.arange(7), yticks=np.arange(len(sig_order)), yticklabels=sig_disp if show_y else [])
        ax.set_title(title, loc="left", fontsize=6.9, pad=4)
        ax.set_xticklabels(lin_labels, rotation=48, ha="right", rotation_mode="anchor", fontsize=5.3)
        ax.tick_params(axis="both", length=0, labelsize=5.9)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.65)
        for sep in [3.5, 10.5]:
            ax.axhline(sep, color="white", lw=1.4)
        for j, sname in enumerate(sig_order):
            par = parent_box[sname]
            if par is not None:
                ax.scatter(lineages.index(par), j, marker="s", facecolor="none", edgecolor="#151515", linewidth=0.75, s=26)
    cbar_ax = fig.add_axes([0.65, 0.452, 0.30, 0.011])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal", ticks=[0, 25, 50, 75])
    cb.set_label("Median Shapley score contribution (%) · box = named lineage", fontsize=5.8, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.4, length=2, pad=1)

    # c: EXACT SPECIMEN-LEVEL 4-CANCER x 27-SIGNATURE SOURCE-FIDELITY PHASE DIAGRAM (log10 f_i vs log10 R_i)
    ax = fig.add_subplot(gbot[0, 0]); tag(ax, "c", x=-0.16, y=1.10)
    f_grid = np.logspace(-4.0, -0.005, 400)
    r50 = (1.0 - f_grid) / f_grid
    ax.fill_between(100 * f_grid, r50, 7000, color="#E3F2F0", alpha=0.62, zorder=0)
    ax.fill_between(100 * f_grid, 0.02, r50, color="#F8EAE5", alpha=0.52, zorder=0)
    ax.plot(100 * f_grid, r50, color="#222", ls="--", lw=1.0, zorder=1)

    tpat = pat28[
        (pat28.tissue == "tumor") & (pat28.signature != "IFN-gamma-6") &
        np.isfinite(pat28.parent_rel_density) & (pat28.parent_rna_fraction > 0) &
        (pat28.parent_rel_density > 0)
    ].copy()
    leads_yes = tpat[tpat.parent_leads.astype(bool)]
    leads_no = tpat[~tpat.parent_leads.astype(bool)]
    ax.scatter(
        100 * leads_no.parent_rna_fraction, leads_no.parent_rel_density,
        s=7.5, marker="o", facecolor="white", edgecolor=RUST, lw=0.45, alpha=0.48, zorder=2,
    )
    ax.scatter(
        100 * leads_yes.parent_rna_fraction, leads_yes.parent_rel_density,
        s=8.5, marker="o", facecolor=TEAL, edgecolor="none", alpha=0.42, zorder=3,
    )

    def med_share_specimen(sig, co, tis):
        sub = pat28[(pat28.signature == sig) & (pat28.cohort == co) & (pat28.tissue == tis)].copy()
        sub_v = sub[np.isfinite(sub.parent_rel_density) & (sub.parent_rna_fraction > 0) & (sub.parent_rel_density > 0)]
        med_s = sub.parent_mol_share.median()
        idx = (sub_v.parent_mol_share - med_s).abs().idxmin()
        row = sub_v.loc[idx]
        n50 = int((sub.parent_mol_share >= 0.5).sum())
        return row, med_s, n50, len(sub)

    # Blood -> Tumor trajectory arrows for NeutIFN-15 (CRC & NSCLC, exact median-share specimens)
    for co, col, fill_b in [("CRC", RUST, TEAL), ("NSCLC", "#8F3B27", "white")]:
        b_row, _, _, _ = med_share_specimen("NeutIFN-15", co, "blood")
        t_row, _, _, _ = med_share_specimen("NeutIFN-15", co, "tumor")
        ax.scatter(100 * b_row.parent_rna_fraction, b_row.parent_rel_density, s=34, marker="D",
                   facecolor=fill_b, edgecolor=TEAL, lw=1.05, zorder=6)
        ax.scatter(100 * t_row.parent_rna_fraction, t_row.parent_rel_density, s=30, marker="o",
                   facecolor=RUST if co == "CRC" else "white", edgecolor="black" if co == "CRC" else RUST, lw=0.85, zorder=6)
        ax.annotate("", xy=(100 * t_row.parent_rna_fraction, t_row.parent_rel_density),
                    xytext=(100 * b_row.parent_rna_fraction, b_row.parent_rel_density),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05, shrinkA=4.5, shrinkB=4.5), zorder=5)

    # Highlighted exact median-molecular-share representative specimens (zero flips across R = (1-f)/f)
    annots = [
        ("TLS / B-cell", "CRC", "tumor", "TLS/B-cell (CRC: 10/11 >50%)", (12, -4), BLUE, "left", "o", True),
        ("IMmotion150 Teff", "CRC", "tumor", "IMmotion150 T-eff\n(CRC: 11/11 >50%)", (16, 8), TEAL, "left", "o", True),
        ("IMmotion150 Teff", "Melanoma", "tumor", "T-eff (Mel.: 13/22 >50%)", (16, 22), TEAL, "left", "s", True),
        ("Neutrophil abundance", "CRC", "tumor", "Neut. abund. (CRC: 6/11 >50%)", (20, 12), TEAL, "left", "o", True),
        ("TLS / B-cell", "Bladder", "tumor", "TLS/B (Blad.:\n3/8 >50%)", (-4, -22), BLUE, "left", "^", False),
        ("CD8 exhaustion", "CRC", "tumor", "CD8 exh. (CRC: 4/11)", (-18, -22), BLUE, "right", "o", True),
        ("Ayers 18-gene GEP", "CRC", "tumor", "Ayers GEP (0/11)", (-14, -18), BLUE, "right", "o", True),
        ("NeutIFN-15", "CRC", "blood", "NeutIFN-15 blood\n(CRC 11/11 >50%)", (2, 18), TEAL, "center", None, True),
        ("NeutIFN-15", "CRC", "tumor", "NeutIFN-15 tumor\n(CRC 0/11 >50%)", (-14, 18), RUST, "right", None, True),
        ("Fibroblast S05", "CRC", "tumor", "Fibro. S05 (0/11;\n75% epith.)", (10, -16), "#5B2C6F", "left", "o", True),
        ("ISG.RS", "CRC", "tumor", "ISG.RS (CRC: 7/11)", (-16, -2), RUST, "right", "o", True),
    ]
    for sig, co, tis, txt, offs, col, ha, mk, filled in annots:
        r, med_s, n50, ntot = med_share_specimen(sig, co, tis)
        if mk is not None:
            ax.scatter(
                100 * r.parent_rna_fraction, r.parent_rel_density, s=30, marker=mk,
                facecolor=col if filled else "white", edgecolor="black" if filled else col,
                lw=0.75 if filled else 1.0, zorder=6,
            )
        ax.annotate(txt, xy=(100 * r.parent_rna_fraction, r.parent_rel_density), xytext=offs,
                    textcoords="offset points", fontsize=5.0, color=col, fontweight="bold", ha=ha, va="center",
                    bbox=dict(fc="white", ec="none", alpha=0.84, pad=0.35),
                    arrowprops=dict(arrowstyle="-", color="#444", lw=0.55), zorder=7)

    ax.text(98, 4450, "Parent-lineage fidelity (>50%)\n290/291 (99.7%) parent leads Shapley", ha="right", va="top",
            fontsize=5.2, color="#0A5C57", fontweight="bold")
    ax.text(0.017, 0.036, "Lineage-mixing zone (<50%)\n213/891 (23.9%) plurality lead · ρ = 0.94", ha="left", va="bottom",
            fontsize=5.2, color="#8F3B27", fontweight="bold")
    ax.text(0.085, 2250.0, "R = (1 − f)/f", rotation=-31, fontsize=5.3, color="#333", style="italic", ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set(xlim=(0.014, 110), ylim=(0.028, 5600),
           xlabel="Named lineage share of total captured RNA, f (%)",
           ylabel="Relative panel density, R (parent / remainder)")
    ax.set_xticks([0.02, 0.1, 0.5, 2, 10, 50]); ax.set_xticklabels(["0.02", "0.1", "0.5", "2", "10", "50"])
    ax.set_yticks([0.1, 1, 10, 100, 1000]); ax.set_yticklabels(["0.1×", "1×", "10×", "100×", "1,000×"])
    ax.minorticks_off()
    # Compact legend cleanly above Panel c
    leg_c = [
        Line2D([], [], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor="none", ms=4.2, alpha=0.7, label="Parent leads Shapley"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=RUST, ms=4.2, label="Other lineage leads"),
        Line2D([], [], marker="D", color="none", markerfacecolor=TEAL, markeredgecolor=TEAL, ms=4.0, label="Blood ref."),
    ]
    ax.legend(handles=leg_c, loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=3,
              fontsize=5.2, handletextpad=0.15, columnspacing=0.75, frameon=False)
    ax.set_title("Exact specimen phase diagram (n = 1,180 pairs; 46 tumors)", loc="left", fontsize=6.6, pad=16)

    # d: 216-gene IFN screen (CRC vs NSCLC)
    ax = fig.add_subplot(gbot[0, 1]); tag(ax, "d", x=-0.22, y=1.10)
    v = screen.pivot(index="gene", columns="cohort", values="Neutrophil").dropna() * 100
    cand = screen[(screen.cohort == "CRC") & screen.pass_rule].gene.tolist()
    ax.scatter(v.CRC, v.NSCLC, s=8, color="#B7C8C8", lw=0, zorder=2, label="Other IFN (n = 207)")
    ax.scatter(v.loc[cand].CRC, v.loc[cand].NSCLC, s=18, color=RUST, edgecolor="black", lw=0.4, zorder=3, label="CRC-selected (n = 9)")
    if "IFIT2" in v.index:
        ax.annotate("IFIT2", xy=(v.loc["IFIT2", "CRC"], v.loc["IFIT2", "NSCLC"]), xytext=(10, -2),
                    textcoords="offset points", fontsize=5.6, style="italic", fontweight="bold", color=RUST,
                    arrowprops=dict(arrowstyle="-", color="#555", lw=0.5))
    ax.axhline(50, ls=":", color="0.45", lw=0.75); ax.axvline(50, ls=":", color="0.45", lw=0.75)
    ax.text(97, 53, "0/9 pass in NSCLC", ha="right", va="bottom", fontsize=5.6, color="#555", style="italic")
    ax.text(97, 87, "9-gene clinical\nsummary AUC 0.577", ha="right", va="top", fontsize=5.6, color="#222")
    ax.set(xlim=(-4, 104), ylim=(-4, 104), xticks=[0, 25, 50, 75, 100], yticks=[0, 25, 50, 75, 100],
           xlabel="CRC neutrophil share (%)", ylabel="NSCLC neutrophil share (%)")
    ax.legend(loc="upper left", fontsize=5.3, handletextpad=0.2, borderaxespad=0.15, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    ax.set_title("216 interferon genes screen", loc="left", fontsize=7.0, pad=16)

    save_fig(fig, "Figure_7")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig5()
    make_fig6()
    make_fig7()
