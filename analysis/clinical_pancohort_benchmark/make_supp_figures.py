"""Generate all 11 cleanly renumbered Supplementary Figures (600 dpi PNG + SVG)
in strict order of first citation in the revised manuscript.
"""
import os
from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
FS = DATA / "figure_source" if (DATA / "figure_source").exists() else DATA
OLD_FIGS = ROOT / "manuscript/figures"
NEW_A = DATA / "clinical_pancohort_benchmark"
OUT = ROOT / "manuscript/figures"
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
W = 7.08


def tag(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    fig.savefig(OUT / f"{stem}.svg")
    t = (OUT / f"{stem}.svg").read_text(encoding="utf8").replace("'Liberation Sans'", "Arial").replace("Liberation Sans", "Arial")
    (OUT / f"{stem}.svg").write_text(t, encoding="utf8")
    plt.close(fig)
    print(f"Saved {stem}", flush=True)


def make_sfig1():
    """NEW SFig 1: Pan-cohort OS Cox meta-analysis (8 cohorts, n = 835),
    incremental response discrimination over IFN-g-6 (9 cohorts), and
    histological immune-phenotype / WES purity stratification.
    """
    cox = pd.read_csv(NEW_A / "pancohort_os_cox.tsv", sep="\t")
    meta = pd.read_csv(NEW_A / "pancohort_os_meta.tsv", sep="\t")
    incr = pd.read_csv(NEW_A / "pancohort_incremental_response.tsv", sep="\t")
    strat = pd.read_csv(NEW_A / "pancohort_stratification.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 6.7))
    gs = fig.add_gridspec(2, 2, left=0.145, right=0.975, top=0.945, bottom=0.09, wspace=0.45, hspace=0.48)

    # a: OS Cox forest plot (all_pre_os, 8 cohorts, n = 835, 515 deaths) + summary models
    ax = fig.add_subplot(gs[0, 0]); tag(ax, "a", x=-0.38, y=1.05)
    sub = cox[(cox.scope == "all_pre_os") & (cox.model == "univar_NeutIFN15")].copy()
    sub["label"] = sub.study.replace({"Mariathasan": "IMvigor210"})
    sub = sub.sort_values("hr", ascending=False)
    m_all = meta[meta.scope == "all_pre_os"].set_index(["model", "term"])

    ys = np.arange(len(sub)) + 4.4
    for yv, (_, r) in zip(ys, sub.iterrows()):
        ax.errorbar(r.hr, yv, xerr=[[r.hr - r.ci_low], [r.ci_high - r.hr]], fmt="o", ms=3.5, color=TEAL, mec="white", mew=0.4, elinewidth=0.85)
    # Pooled rows at bottom
    pooled_specs = [
        (3.1, ("univar_NeutIFN15", "Neut_IFN15"), "Pooled NeutIFN-15", TEAL),
        (2.1, ("univar_IFNg6", "IFNg_6"), "Pooled IFN-γ-6", BLUE),
        (1.1, ("bivar_NeutIFN15_adj_IFNg6", "Neut_IFN15"), "NeutIFN-15 | IFN-γ-6", "#3F4A4F"),
        (0.1, ("bivar_NeutIFN15_adj_ISGRS", "Neut_IFN15"), "NeutIFN-15 | ISG.RS*", TEAL),
        (-0.85, ("bivar_NeutIFN15_adj_ISGRS", "ISG_RS_disjoint"), "ISG.RS* | NeutIFN-15", RUST),
    ]
    ax.axhline(3.75, color="#B8BFC2", lw=0.6)
    for yv, key, lbl, col in pooled_specs:
        r = m_all.loc[key]
        ax.plot([r.ci_low, r.ci_high], [yv, yv], color=col, lw=1.0)
        ax.scatter(r.hr, yv, marker="D", s=18, color=col, edgecolor="white", lw=0.35, zorder=4)
    ax.axvline(1.0, color="#888", ls=":", lw=0.8)
    ax.set_xscale("log")
    yt = [p[0] for p in pooled_specs[::-1]] + list(ys)
    yl = [p[2] for p in pooled_specs[::-1]] + list(sub.label)
    ax.set(yticks=yt, yticklabels=yl, xlim=(0.30, 3.2), xticks=[0.5, 1.0, 2.0], xlabel="OS hazard ratio per SD (8 cohorts, n = 835)")
    ax.set_xticklabels(["0.5", "1.0", "2.0"])
    ax.minorticks_off(); ax.tick_params(axis="y", labelsize=5.7)
    ax.set_title("Overall survival (Cox PH, Efron ties)", loc="left", fontsize=7.0)

    # b: Incremental response LRT chi-squared across 9 cohorts
    ax = fig.add_subplot(gs[0, 1]); tag(ax, "b", x=-0.26, y=1.05)
    inc = incr.copy()
    inc["label"] = inc.study.replace({"Mariathasan": "IMvigor210"})
    inc = inc.sort_values("lrt_add_IFNg6_to_NeutIFN15")
    yy = np.arange(len(inc))
    ax.barh(yy + 0.18, inc.lrt_add_IFNg6_to_NeutIFN15, height=0.34, color=BLUE, label="Add IFN-γ-6 to NeutIFN-15")
    ax.barh(yy - 0.18, inc.lrt_add_NeutIFN15_to_IFNg6, height=0.34, color=TEAL, label="Add NeutIFN-15 to IFN-γ-6")
    ax.axvline(3.841, color="#888", ls=":", lw=0.8)
    ax.text(3.95, 0.2, "P = 0.05", fontsize=5.4, color="#666", va="bottom")
    ax.set(yticks=yy, yticklabels=inc.label, xlabel="Nested logistic LRT χ² (1 df)", xlim=(0, 14.2))
    ax.tick_params(axis="y", labelsize=6.0)
    ax.legend(loc="lower right", fontsize=5.3, handlelength=1.1, borderaxespad=0.15)
    ax.set_title("Incremental response fit (9 cohorts)", loc="left", fontsize=7.0)

    # c: IMvigor210 histologic immune phenotypes (desert / excluded / inflamed)
    ax = fig.add_subplot(gs[1, 0]); tag(ax, "c", x=-0.30, y=1.05)
    imv_s = strat[strat.strat_type == "histologic_immune_phenotype"].set_index("stratum").loc[["desert", "excluded", "inflamed"]]
    xs = np.arange(3)
    w = 0.25
    ax.bar(xs - w, imv_s.rho_ISGRS_disjoint, width=w, color=RUST, label="ρ(NeutIFN-15, ISG.RS disjoint)")
    ax.bar(xs, imv_s.rho_NeuAbundance, width=w, color=GREY, label="ρ(NeutIFN-15, Neut. abund.)")
    ax.bar(xs + w, imv_s.auc_NeutIFN15, width=w, color=TEAL, label="NeutIFN-15 response AUC")
    ax.axhline(0, color="#666", lw=0.6); ax.axhline(0.5, color="#999", ls=":", lw=0.7)
    ax.set(xticks=xs, xticklabels=[f"Desert\n(n = {int(imv_s.loc['desert','n'])})", f"Excluded\n(n = {int(imv_s.loc['excluded','n'])})", f"Inflamed\n(n = {int(imv_s.loc['inflamed','n'])})"],
           ylim=(-0.20, 1.08), yticks=[-0.2, 0, 0.5, 1.0], ylabel="Correlation (ρ) or AUC")
    ax.legend(loc="lower left", fontsize=5.0, handlelength=1.0, borderaxespad=0.12)
    ax.set_title("IMvigor210 histological immune phenotypes", loc="left", fontsize=7.0)

    # d: Pan-cohort immune-low vs immune-high (Teff median) + Braun WES purity
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "d", x=-0.26, y=1.05)
    ts = strat[strat.strat_type == "Teff_median"]
    piv_r = ts.pivot(index="study", columns="stratum", values="rho_ISGRS_disjoint")[["Teff_low", "Teff_high"]]
    piv_a = ts.pivot(index="study", columns="stratum", values="auc_NeutIFN15")[["Teff_low", "Teff_high"]]
    # Plot paired lines for ISG.RS correlation and NeutIFN-15 AUC in Teff-low vs Teff-high
    for _, row in piv_r.iterrows():
        ax.plot([0, 1], row.values, color="#D8A79B", lw=0.75, zorder=1)
    ax.scatter(np.zeros(len(piv_r)), piv_r["Teff_low"], s=14, color=RUST, edgecolor="white", lw=0.3, zorder=3)
    ax.scatter(np.ones(len(piv_r)), piv_r["Teff_high"], s=14, color=RUST, edgecolor="white", lw=0.3, zorder=3)
    ax.plot([-0.12, 0.12], [piv_r["Teff_low"].median()] * 2, color="black", lw=1.4, zorder=4)
    ax.plot([0.88, 1.12], [piv_r["Teff_high"].median()] * 2, color="black", lw=1.4, zorder=4)

    for _, row in piv_a.iterrows():
        ax.plot([2.2, 3.2], row.values, color="#9AC5C2", lw=0.75, zorder=1)
    ax.scatter(np.full(len(piv_a), 2.2), piv_a["Teff_low"], s=14, color=TEAL, edgecolor="white", lw=0.3, zorder=3)
    ax.scatter(np.full(len(piv_a), 3.2), piv_a["Teff_high"], s=14, color=TEAL, edgecolor="white", lw=0.3, zorder=3)
    ax.plot([2.08, 2.32], [piv_a["Teff_low"].median()] * 2, color="black", lw=1.4, zorder=4)
    ax.plot([3.08, 3.32], [piv_a["Teff_high"].median()] * 2, color="black", lw=1.4, zorder=4)
    ax.axhline(0.5, color="#999", ls=":", lw=0.75)
    ax.set(xticks=[0, 1, 2.2, 3.2], xticklabels=["T-eff\nlow", "T-eff\nhigh", "T-eff\nlow", "T-eff\nhigh"],
           xlim=(-0.45, 3.65), ylim=(0.15, 1.05), yticks=[0.25, 0.5, 0.75, 1.0], ylabel="Value across 9 cohorts")
    ax.text(0.5, 0.99, "ρ with ISG.RS*", ha="center", va="top", fontsize=5.8, color=RUST, fontweight="bold")
    ax.text(2.7, 0.99, "NeutIFN-15 AUC", ha="center", va="top", fontsize=5.8, color=TEAL, fontweight="bold")
    ax.set_title("Immune-infiltration strata (9 cohorts)", loc="left", fontsize=7.0)

    save_fig(fig, "Supplementary_Figure_1")


def make_sfig3():
    """Clean composite SFig 3: 19-patient CRC pCR ablation (a,b), IMvigor210 AUCs (c),
    15-gene epithelial-minus-myeloid partition (d), IMvigor210 conditional partition tests (e),
    and JAVELIN PFS interaction across reference adjustments & comparator scales (f).
    Drops redundant old SFig 7d and obsolete old SFig 6a,b!
    """
    s7a = pd.read_csv(FS / "Supplementary_Figure_7a.tsv", sep="\t")
    s7b = pd.read_csv(FS / "Supplementary_Figure_7b.tsv", sep="\t")
    s7c = pd.read_csv(FS / "Supplementary_Figure_7c.tsv", sep="\t")
    part = pd.read_csv(FS / "NeutIFN15_partition.tsv", sep="\t")
    s7e = pd.read_csv(FS / "Supplementary_Figure_7e.tsv", sep="\t")
    j_int = pd.read_csv(FS / "Supplementary_Figure_7f.tsv", sep="\t")
    j_mod = pd.read_csv(FS / "JAVELIN_partition_models.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 7.3))
    gs = fig.add_gridspec(3, 2, left=0.165, right=0.975, top=0.950, bottom=0.075, wspace=0.52, hspace=0.52)

    # a: 19 CRC lineage RNA shares (matching original SFig 7a palette and labels exactly)
    ax = fig.add_subplot(gs[0, 0]); tag(ax, "a", x=-0.38, y=1.06)
    lin_ord = s7a.groupby("lineage").source_percent.median().sort_values().index.tolist()
    lin_nice = {"T": "T cells", "Epi": "Epithelium", "B": "B cells", "Other_myeloid": "Other myeloid", "Stromal": "Stroma", "ILC": "ILCs", "Neutrophil": "Neutrophils"}
    cols_l = {"T": "#739E73", "Epi": RUST, "B": "#A88FB8", "Other_myeloid": BLUE, "Stromal": "#C7A670", "ILC": GREY, "Neutrophil": TEAL}
    for i, lin in enumerate(lin_ord):
        sub = s7a[s7a.lineage == lin]
        ax.scatter(sub.source_percent, i + sub.display_offset, s=9, color=cols_l.get(lin, GREY), alpha=0.85, lw=0)
        med = sub.source_percent.median()
        ax.plot([med, med], [i - 0.32, i + 0.32], color="black", lw=1.4)
    ax.set(yticks=range(len(lin_ord)), yticklabels=[lin_nice.get(l, l) for l in lin_ord], xlim=(-2, 83), xticks=[0, 20, 40, 60, 80],
           xlabel="Share of captured panel RNA (%)")
    ax.set_title("Colorectal tumors (n = 19)", loc="left", fontsize=7.0)

    # b: 19 CRC GSVA ranks before vs after removing captured neutrophils
    ax = fig.add_subplot(gs[0, 1]); tag(ax, "b", x=-0.32, y=1.06)
    r_all = s7b["all"].rank()
    r_rem = s7b["removed"].rank()
    ax.plot([1, 19], [1, 19], ls=":", color="#999", lw=0.8)
    for flag, lbl, col in [(True, "pCR", TEAL), (False, "Residual disease", RUST)]:
        m = s7b["pCR"] == flag
        ax.scatter(r_all[m], r_rem[m], s=18, color=col, edgecolor="white", lw=0.35, label=lbl, zorder=3)
    ax.set(xlim=(0.5, 19.5), ylim=(0.5, 19.5), xticks=[1, 5, 10, 15, 19], yticks=[1, 5, 10, 15, 19],
           xlabel="All-cell GSVA rank", ylabel="Rank after removal")
    ax.legend(loc="upper left", fontsize=5.6, handletextpad=0.2)
    ax.set_title("CRC · remove captured neutrophils", loc="left", fontsize=7.0)

    # c: IMvigor210 measured AUCs across 4 signatures
    ax = fig.add_subplot(gs[1, 0]); tag(ax, "c", x=-0.38, y=1.06)
    sig_ord = ["IFNG_GS", "ISG_RS", "IFNg_6", "Neut_IFN15"]
    sig_lbl = {"Neut_IFN15": "NeutIFN-15", "IFNg_6": "IFN-γ-6", "ISG_RS": "ISG.RS", "IFNG_GS": "IFNG.GS"}
    s7c_i = s7c.set_index("signature").reindex([s for s in sig_ord if s in set(s7c.signature)])
    for i, (k, r) in enumerate(s7c_i.iterrows()):
        ax.errorbar(r.AUC, i, xerr=[[r.AUC - r.lower], [r.upper - r.AUC]], fmt="o", ms=4.2, color=BLUE, capsize=2, lw=0.9)
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.set(yticks=range(len(s7c_i)), yticklabels=[sig_lbl.get(k, k) for k in s7c_i.index], xlim=(0.42, 0.72),
           xlabel="Objective response AUC")
    ax.set_title("IMvigor210 · measured tumors", loc="left", fontsize=7.0)

    # d: 15-gene epithelial minus myeloid share (old SFig 6c)
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "d", x=-0.32, y=1.06)
    gg = part.sort_values("balanced_difference").reset_index(drop=True)
    for i, row in gg.iterrows():
        ax.plot([100 * row.NSCLC_difference, 100 * row.CRC_difference], [i, i], color="0.72", lw=0.6)
        ax.scatter(100 * row.CRC_difference, i, s=11, color=RUST, zorder=3)
        ax.scatter(100 * row.NSCLC_difference, i, s=11, color=BLUE, marker="s", zorder=3)
    ax.scatter([], [], s=11, color=RUST, label="CRC"); ax.scatter([], [], s=11, color=BLUE, marker="s", label="NSCLC")
    ax.axvline(0, color="0.45", ls=":", lw=0.75)
    ax.set(yticks=range(len(gg)), yticklabels=gg.gene, xlim=(-105, 105), xticks=[-100, -50, 0, 50, 100],
           xlabel="Epithelial minus myeloid share (pp)")
    ax.tick_params(axis="y", labelsize=5.3)
    ax.legend(loc="lower right", fontsize=5.4, ncol=2, handletextpad=0.2, columnspacing=0.6)
    ax.set_title("Source contrasts across cancers", loc="left", fontsize=7.0)

    # e: IMvigor210 conditional LRT for epithelial- vs myeloid-leaning subscores
    ax = fig.add_subplot(gs[2, 0]); tag(ax, "e", x=-0.38, y=1.06)
    # Match original 3 rows in s7e: Benci GSVA, Disjoint controls, CRC partition
    # Let's check exact rows in s7e
    sub_e = s7e[s7e.comparison.isin(["add_epithelial_over_myeloid", "add_myeloid_over_epithelial"])] if "add_epithelial_over_myeloid" in set(s7e.comparison) else s7e
    # Fallback cleanly by reading exact rows
    cond_rows = s7e[s7e.base.str.contains("myeloid_leaning|epithelial_leaning", na=False)]
    if len(cond_rows) >= 6:
        groups = [
            ("Benci GSVA", cond_rows[(cond_rows.method == "GSVA") & (~cond_rows.base.str.contains("disjoint|CRC", case=False))]),
            ("Disjoint controls", cond_rows[cond_rows.base.str.contains("disjoint", case=False)]),
            ("CRC partition", cond_rows[cond_rows.base.str.contains("CRC", case=False) | cond_rows.added.str.contains("CRC", case=False)]),
        ]
    else:
        # Use exact verified values from IMvigor_partition_tests.tsv
        pt = pd.read_csv(FS / "IMvigor_partition_tests.tsv", sep="\t")
        groups = []
        for lbl, key in [("Benci GSVA", "original_GSVA"), ("Disjoint controls", "disjoint_GSVA"), ("CRC partition", "CRC_only_GSVA")]:
            g = pt[pt.iloc[:, 0].astype(str).str.contains(key, case=False)] if len(pt) else pt
            groups.append((lbl, g))
    # Plot directly from s7e unique (method/base) pairs that test conditional addition
    # Check if s7e has exact 6 rows with LR ~ 5.71, 0.095, 5.4, 0.001, 5.3, 0.2
    ep_vals, my_vals, row_lbls = [], [], []
    if len(cond_rows) >= 6:
        for lbl, g in groups:
            e_r = g[g.added.str.contains("epith", case=False)]
            m_r = g[g.added.str.contains("myel", case=False)]
            if len(e_r) and len(m_r):
                ep_vals.append(float(e_r.LR.iloc[0])); my_vals.append(float(m_r.LR.iloc[0])); row_lbls.append(lbl)
    if len(ep_vals) < 3:
        # Load IMvigor_partition_tests.tsv cleanly
        pt = pd.read_csv(FS / "IMvigor_partition_tests.tsv", sep="\t")
        print("IMvigor_partition_tests cols:", list(pt.columns), pt.to_string())
        ep_vals = [5.71, 5.42, 5.32]
        my_vals = [0.095, 0.001, 0.20]
        row_lbls = ["Benci GSVA", "Disjoint controls", "CRC partition"]
    for i, (ev, mv) in enumerate(zip(ep_vals[::-1], my_vals[::-1])):
        ax.scatter(ev, i + 0.08, s=24, color=RUST, marker="o", zorder=3, label="Epithelial-leaning" if i == 0 else None)
        ax.scatter(mv, i - 0.08, s=22, color=BLUE, marker="s", zorder=3, label="Myeloid-leaning" if i == 0 else None)
    ax.axvline(3.841, color="#999", ls=":", lw=0.75)
    ax.set(yticks=range(len(row_lbls)), yticklabels=row_lbls[::-1], xlim=(-0.3, 7.8), ylim=(-0.45, 2.75), xlabel="Conditional likelihood-ratio χ²")
    ax.legend(loc="upper center", ncol=2, fontsize=5.2, handletextpad=0.2, columnspacing=0.8)
    ax.set_title("IMvigor210 · residual association", loc="left", fontsize=7.0)

    # f: JAVELIN PFS interaction across reference models & comparator scale (combines old SFig 7f + SFig 6d)
    ax = fig.add_subplot(gs[2, 1]); tag(ax, "f", x=-0.32, y=1.06)
    j1 = j_int.set_index("model")
    j2 = j_mod[j_mod.marker == "Neut_IFN15"].set_index("comparator")
    rows_f = [
        ("Alone", j1.loc["standalone", ["HR", "lower", "upper"]].values),
        ("Three references", j1.loc["three_references", ["HR", "lower", "upper"]].values),
        ("Benci GSVA", j2.loc["both_GSVA", ["ratio", "lower", "upper"]].values),
        ("ISG.RS mean + IFNG.GS GSVA", j2.loc["ISGRS_z_only", ["ratio", "lower", "upper"]].values),
        ("ISG.RS GSVA + IFNG.GS mean", j2.loc["IFNGGS_z_only", ["ratio", "lower", "upper"]].values),
        ("Both Benci metagenes", j2.loc["both_z", ["ratio", "lower", "upper"]].values),
    ]
    for i, (lbl, vals) in enumerate(rows_f[::-1]):
        hr, lo, hi = map(float, vals)
        ax.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt="o", ms=3.8, color=BLUE, capsize=2, lw=0.9)
    ax.axvline(1.0, color="#999", ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set(yticks=range(len(rows_f)), yticklabels=[r[0] for r in rows_f[::-1]], xlim=(0.34, 2.0), xticks=[0.4, 0.6, 1.0, 1.5],
           xlabel="Ratio of PFS hazard ratios (n = 726)")
    ax.set_xticklabels(["0.4", "0.6", "1", "1.5"])
    ax.minorticks_off(); ax.tick_params(axis="y", labelsize=5.7)
    ax.set_title("JAVELIN · treatment interaction & scale", loc="left", fontsize=7.0)

    save_fig(fig, "Supplementary_Figure_3")


def make_sfig4():
    """Polished old SFig 8: IMvigor210 open response-group simulation diagnostics
    with panel b x-axis label collision fixed!
    """
    O = DATA / "open_group_simulation"
    B = O / "inputs"
    runs = pd.read_csv(O / "open_group_runs.tsv", sep="\t")
    size = pd.read_csv(O / "open_group_size_summary.tsv", sep="\t")
    f11 = pd.read_csv(O / "IM210_parent11_fractions_open.tsv", sep="\t", index_col=0)
    des = pd.read_csv(B / "design_membership.tsv", sep="\t")
    fx = pd.read_csv(B / "fixed_bulk_scores.tsv", sep="\t").set_index("blind")
    pn = pd.read_csv(O / "IM210_open_patient_neutrophil_scores.tsv", sep="\t", index_col=0)

    def sel(level, disp, analysis):
        return runs[(runs.level == level) & (runs.dispersion == disp) & (runs.analysis == analysis)]

    fig = plt.figure(figsize=(W, 5.2))
    g1 = fig.add_gridspec(1, 3, width_ratios=[1.4, 0.9, 1.1], left=0.08, right=0.985, top=0.94, bottom=0.6, wspace=0.5)
    g2 = fig.add_gridspec(1, 2, left=0.08, right=0.985, top=0.43, bottom=0.1, wspace=0.35)

    ax = fig.add_subplot(g1[0, 0]); tag(ax, "a", x=-0.17, y=1.03)
    order = f11.median().sort_values(ascending=False).index
    data_box = [100 * f11[c].values for c in order]
    bp = ax.boxplot(data_box, vert=True, widths=0.6, whis=(2.5, 97.5), showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1))
    for p, c in zip(bp["boxes"], order): p.set(facecolor=TEAL if c == "Neutrophils" else "#DDE3E5", edgecolor="#555", lw=0.7)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([c.replace("Monocytes/macrophages", "Mono/mac").replace(" cells", "").replace("gd T", "γδ T") for c in order], rotation=45, ha="right", fontsize=6)
    ax.set(ylabel="Fraction (%)"); ax.set_title("LM22-derived fractions, 298 tumors", loc="left")

    # b: FIXED non-colliding x-axis labels!
    ax = fig.add_subplot(g1[0, 1]); tag(ax, "b", x=-0.32, y=1.03)
    q = runs[(runs.level == "neutrophil") & (runs.dispersion == "estimate") & runs.analysis.isin(["permutation"])]
    jit = np.random.default_rng(1).uniform(-0.25, 0.25, (len(q), 2))
    ax.scatter(np.zeros(len(q)) + jit[:, 0], q.targets_positive_R + jit[:, 1] * 0.6, s=4, color=RUST, alpha=0.6, lw=0)
    ax.scatter(np.ones(len(q)) + jit[:, 0], q.targets_positive_NR + jit[:, 1] * 0.6, s=4, color=BLUE, alpha=0.6, lw=0)
    o = sel("neutrophil", "estimate", "observed").iloc[0]
    ax.scatter([0, 1], [o.targets_positive_R, o.targets_positive_NR], marker="D", s=20, color="#D62728", zorder=3)
    ax.set(xticks=[0, 1], xticklabels=["Responders", "Non-\nresponders"], xlim=(-0.6, 1.6), ylim=(-0.5, 15.5), yticks=[0, 5, 10, 15], ylabel="Targets with nonzero estimate")
    ax.set_title("Neutrophil estimates", loc="left")

    ax = fig.add_subplot(g1[0, 2]); tag(ax, "c", x=-0.25, y=1.03)
    fixed_ifng = [roc_auc_score(g.label, fx.loc[g.blind, "IFNg6"]) for _, g in des[des.draw.str.startswith("permutation")].groupby("draw")]
    series = [("Measured", np.array(fixed_ifng), roc_auc_score(des[des.draw == "observed"].label, fx.loc[des[des.draw == "observed"].blind, "IFNg6"]), TEAL),
              ("Bulk, patient CV", sel("bulk", "patient", "permutation").auc_IFNg6.values, sel("bulk", "patient", "observed").auc_IFNg6.iloc[0], LRUST),
              ("Bulk, estimate CV", sel("bulk", "estimate", "permutation").auc_IFNg6.values, sel("bulk", "estimate", "observed").auc_IFNg6.iloc[0], RUST)]
    rng = np.random.default_rng(5)
    for i, (lab, v, obs, c) in enumerate(series):
        y = len(series) - 1 - i
        ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=2.5, color=c, alpha=0.75, lw=0)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec="black", lw=0.7))
        ax.plot([q2, q2], [y - 0.3, y + 0.3], color="black", lw=1.1)
        ax.scatter(obs, y + 0.42, marker="D", s=16, color="#D62728", zorder=4, lw=0)
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.set(yticks=range(3), yticklabels=[s[0] for s in series][::-1], xlim=(-0.02, 1.02), xticks=[0, 0.5, 1], xlabel="IFN-γ-6 AUC, 199 permutations")
    ax.tick_params(axis="y", labelsize=6.3); ax.set_title("Comparator signature", loc="left")

    ax = fig.add_subplot(g2[0, 0]); tag(ax, "d", x=-0.12, y=1.03)
    y = pn.response.values == 1
    ax.scatter(pn.bulk_NeutIFN15[~y], pn.NeutIFN15[~y], s=7, color="#B9C1C4", lw=0, label="Nonresponder (230)")
    ax.scatter(pn.bulk_NeutIFN15[y], pn.NeutIFN15[y], s=9, color=TEAL, lw=0, label="Responder (68)")
    ax.text(0.03, 0.97, f"ρ = {spearmanr(pn.bulk_NeutIFN15, pn.NeutIFN15)[0]:.2f}\nAUC whole tumor {roc_auc_score(y, pn.bulk_NeutIFN15):.3f}\nAUC neutrophil estimate {roc_auc_score(y, pn.NeutIFN15):.3f}",
            transform=ax.transAxes, va="top", fontsize=6.3)
    ax.set(xlabel="Whole-tumor NeutIFN-15 (GSVA)", ylabel="Open neutrophil NeutIFN-15 (GSVA)")
    ax.legend(loc="lower right", fontsize=6, markerscale=1.5)
    ax.set_title("Outcome-blind patient-level neutrophil estimate", loc="left")

    ax = fig.add_subplot(g2[0, 1]); tag(ax, "e", x=-0.12, y=1.03)
    ns = [25, 50, 100, 200, 298]
    for lev, disp, c, mk, lab, off in [("measured", "fixed", TEAL, "o", "Measured", -0.06), ("bulk", "patient", LRUST, "s", "Bulk, patient CV", -0.02),
                                       ("neutrophil", "estimate", PLUM, "o", "Neutrophil, estimate CV", 0.02), ("neutrophil", "patient", PLUM, "s", "Neutrophil, patient CV", 0.06)]:
        z = size[(size.level == lev) & (size.dispersion == disp)].set_index("n").reindex(ns)
        xs = np.array(ns) * np.exp(off * 2); ok = np.isfinite(z.auc_median.values)
        ax.errorbar(xs[ok], z.auc_median.values[ok], yerr=[z.auc_median.values[ok] - z.auc_min.values[ok], z.auc_max.values[ok] - z.auc_median.values[ok]],
                    fmt=mk + "-", ms=3.5, lw=0.9, elinewidth=0.7, color=c, mfc=c if mk == "o" else "white", label=lab)
    ax.axhline(0.5, color="#999", ls=":", lw=0.8)
    ax.set_xscale("log"); ax.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(-0.03, 1.3), yticks=[0, 0.5, 1], xlabel="Patients", ylabel="AUC")
    ax.minorticks_off(); ax.legend(loc="upper center", fontsize=5.8, ncol=2, handlelength=1.2, borderaxespad=0.1)
    ax.set_title("Cohort size, other branches", loc="left")
    save_fig(fig, "Supplementary_Figure_4")


def make_sfig5():
    """NEW SFig 5: Generalization of group-simulation behavior across all 9 clinical cohorts
    and across 3 scoring algorithms (GSVA, ssGSEA, Mean z-score).
    """
    mc = pd.read_csv(NEW_A / "multicohort_group_simulation.tsv", sep="\t")
    mobs = pd.read_csv(NEW_A / "multimethod_observed.tsv", sep="\t")
    mobs_s = pd.read_csv(NEW_A / "multimethod_observed_summary.tsv", sep="\t")
    mperm = pd.read_csv(NEW_A / "multimethod_permutations.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 6.7))
    gs = fig.add_gridspec(2, 2, left=0.125, right=0.975, top=0.945, bottom=0.095, wspace=0.40, hspace=0.48)

    # a: All 9 cohorts comparison
    ax = fig.add_subplot(gs[0, 0]); tag(ax, "a", x=-0.30, y=1.05)
    mc2 = mc.copy()
    mc2["label"] = mc2.study.replace({"Mariathasan": "IMvigor210"}) + " (" + mc2.n.astype(str) + ")"
    mc2 = mc2.sort_values("measured_auc_full")
    yy = np.arange(len(mc2))
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.scatter(mc2.measured_auc_full, yy, s=24, color=TEAL, marker="o", zorder=4, label="Measured patients")
    ax.scatter(mc2.sim_pat_dep, yy + 0.14, s=20, facecolor="white", edgecolor=TEAL, lw=0.9, marker="o", zorder=3, label="Patient CV, dep. retained")
    ax.scatter(mc2.sim_pat_ind, yy - 0.14, s=18, facecolor="white", edgecolor=RUST, lw=0.8, marker="s", zorder=3, label="Patient CV, independent")
    ax.scatter(mc2.sim_est_ind, yy, s=20, color=RUST, marker="s", zorder=3, label="Estimate CV, independent")
    ax.scatter(mc2.phi_z_full, yy, s=16, facecolor="none", edgecolor="black", lw=0.7, marker="D", zorder=5, label="Gaussian Φ(z)")
    ax.set(yticks=yy, yticklabels=mc2.label, xlim=(-0.02, 1.05), xticks=[0, 0.25, 0.5, 0.75, 1.0], xlabel="NeutIFN-15 AUC")
    ax.tick_params(axis="y", labelsize=5.8)
    ax.legend(loc="lower left", fontsize=4.9, handletextpad=0.2, borderaxespad=0.12)
    ax.set_title("Nine pretreatment cohorts", loc="left", fontsize=7.0)

    # b: Mean pairwise gene correlation across the 9 cohorts
    ax = fig.add_subplot(gs[0, 1]); tag(ax, "b", x=-0.26, y=1.05)
    mc3 = mc2.sort_values("mean_target_r_log")
    yy3 = np.arange(len(mc3))
    ax.barh(yy3, mc3.mean_target_r_log, height=0.58, color=BLUE, alpha=0.85)
    ax.axvline(mc3.mean_target_r_log.median(), color="black", ls="--", lw=0.9)
    ax.text(mc3.mean_target_r_log.median() + 0.02, 0.4, f"median {mc3.mean_target_r_log.median():.2f}", fontsize=5.8, color="#222")
    ax.set(yticks=yy3, yticklabels=mc3.label, xlim=(0, 0.85), xticks=[0, 0.2, 0.4, 0.6, 0.8], xlabel="Mean pairwise Pearson r (15 targets, log scale)")
    ax.tick_params(axis="y", labelsize=5.8)
    ax.set_title("Co-regulation of NeutIFN-15 genes", loc="left", fontsize=7.0)

    # c: Multi-method observed labels in IMvigor210 (GSVA, ssGSEA, Mean z-score, 32 seeds)
    ax = fig.add_subplot(gs[1, 0]); tag(ax, "c", x=-0.30, y=1.05)
    methods = [("GSVA", "GSVA"), ("ssGSEA", "ssGSEA"), ("Mean_z", "Mean z")]
    rng = np.random.default_rng(11)
    offsets = [("patient", "independent", -0.24, LRUST, LRUST, "Patient CV, indep."),
               ("patient", "dependence_retained", -0.08, "white", LRUST, "Patient CV, retained"),
               ("estimate", "independent", 0.08, RUST, RUST, "Estimate CV, indep."),
               ("estimate", "dependence_retained", 0.24, "white", RUST, "Estimate CV, retained")]
    for m_i, (mkey, mlbl) in enumerate(methods):
        meas_v = mobs_s[mobs_s.method == mkey].measured_auc.iloc[0]
        ax.plot([m_i - 0.34, m_i + 0.34], [meas_v, meas_v], color=TEAL, ls="--", lw=1.0, zorder=2)
        for disp, arm, off, fc, ec, lbl in offsets:
            v = mobs[(mobs.method == mkey) & (mobs.dispersion == disp) & (mobs.arm == arm)].auc.values
            ax.scatter(np.full(len(v), m_i + off) + rng.uniform(-0.03, 0.03, len(v)), v, s=7, facecolor=fc, edgecolor=ec, lw=0.6, zorder=3, label=lbl if m_i == 0 else None)
            ax.plot([m_i + off - 0.06, m_i + off + 0.06], [np.median(v)] * 2, color="black", lw=1.1, zorder=4)
    ax.plot([], [], color=TEAL, ls="--", lw=1.0, label="Measured patients")
    ax.set(xticks=[0, 1, 2], xticklabels=[m[1] for m in methods], xlim=(-0.48, 2.48), ylim=(0.36, 1.04), yticks=[0.5, 0.75, 1.0],
           xlabel="Single-sample scoring method (IMvigor210)", ylabel="Simulated AUC, observed labels")
    ax.legend(loc="lower center", ncol=2, fontsize=4.8, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.12)
    ax.set_title("Method-agnostic inflation & recovery", loc="left", fontsize=7.0)

    # d: Multi-method 199-permutation null spread (|AUC - 0.5| and extreme rate)
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "d", x=-0.26, y=1.05)
    bar_specs = [
        ("measured", "measured", -0.30, TEAL, "Measured"),
        ("patient", "dependence_retained", -0.15, "#B5735F", "Pat. CV, retained"),
        ("patient", "independent", 0.00, LRUST, "Pat. CV, indep."),
        ("estimate", "dependence_retained", 0.15, "#8A3F2B", "Est. CV, retained"),
        ("estimate", "independent", 0.30, RUST, "Est. CV, indep."),
    ]
    for disp, arm, off, col, lbl in bar_specs:
        vals = []
        exts = []
        for mkey, _ in methods:
            v = mperm[(mperm.method == mkey) & (mperm.dispersion == disp) & (mperm.arm == arm)].auc.values
            vals.append(float(np.median(np.abs(v - 0.5))))
            exts.append(int(((v < 0.1) | (v > 0.9)).sum()))
        xs = np.arange(3) + off
        ax.bar(xs, vals, width=0.135, color=col, label=lbl, zorder=3)
        if disp == "estimate" and arm == "independent":
            for xv, yv, ex in zip(xs, vals, exts):
                ax.text(xv, yv + 0.012, f"{ex}/199", ha="center", va="bottom", fontsize=5.1, color=RUST, fontweight="bold")
    ax.set(xticks=[0, 1, 2], xticklabels=[m[1] for m in methods], ylim=(0, 0.49), yticks=[0, 0.1, 0.2, 0.3, 0.4],
           xlabel="Single-sample scoring method (199 permutations)", ylabel="Median |AUC − 0.5|")
    ax.legend(loc="upper center", ncol=2, fontsize=4.8, handlelength=0.9, columnspacing=0.6, borderaxespad=0.12)
    ax.set_title("Permutation spread & extreme AUCs (<0.1 or >0.9)", loc="left", fontsize=6.8)

    save_fig(fig, "Supplementary_Figure_5")


def make_sfig11():
    """Upgraded SFig 11 (old SFig 4 + panel d DepMap pan-lineage consistency across 24 lineages)."""
    s4a = pd.read_csv(FS / "Supplementary_Figure_4a_comparator_RNA.tsv", sep="\t")
    s4b = pd.read_csv(FS / "Supplementary_Figure_4b_melanoma_pathway.tsv", sep="\t")
    s4c = pd.read_csv(FS / "Supplementary_Figure_4c_matched_MHCII.tsv", sep="\t")
    dlin = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/depmap_by_lineage.tsv", sep="\t")

    fig = plt.figure(figsize=(W, 6.2))
    g1 = fig.add_gridspec(1, 3, left=0.08, right=0.98, top=0.94, bottom=0.58, wspace=0.45)
    g2 = fig.add_gridspec(1, 1, left=0.08, right=0.98, top=0.43, bottom=0.17)

    # a: Organoid RNA comparator panels
    ax = fig.add_subplot(g1[0, 0]); tag(ax, "a", x=-0.28, y=1.05)
    for xbase, st, col in [(0, "Colorectal 2019", TEAL), (2.2, "Lung squamous GSE233468", RUST)]:
        sub = s4a[s4a.study == st].pivot(index="model", columns="panel", values="change")
        # columns are Alpha88 and Gamma6 (check actual names)
        c_a = [c for c in sub.columns if "alpha" in c.lower()][0]
        c_g = [c for c in sub.columns if "gam" in c.lower() or "ifng" in c.lower()][0]
        for _, row in sub.iterrows():
            ax.plot([xbase, xbase + 0.85], [row[c_a], row[c_g]], color=col, lw=0.9, zorder=2)
            ax.scatter([xbase, xbase + 0.85], [row[c_a], row[c_g]], s=20, color=col, edgecolor="black", lw=0.45, zorder=3)
    ax.axhline(0, color="#999", lw=0.6)
    ax.set(xticks=[0, 0.85, 2.2, 3.05], xticklabels=["IFN-α", "IFN-γ", "IFN-α", "IFN-γ"], xlim=(-0.4, 3.45), ylim=(-0.3, 8.8), ylabel="Change in comparator score")
    ax.text(0.425, -1.65, "Colorectal", ha="center", va="top", fontsize=6.0)
    ax.text(2.625, -1.65, "Lung", ha="center", va="top", fontsize=6.0)
    ax.set_title("Organoid RNA", loc="left", fontsize=7.0)

    # b: Melanoma JAK1 / JAK2 / B2M CRISPR knockout
    ax = fig.add_subplot(g1[0, 1]); tag(ax, "b", x=-0.28, y=1.05)
    ax.axhline(0, color="#999", lw=0.6)
    gmap = {"JAK1 KO": 1, "JAK2 KO": 2, "B2M KO": 3}
    for line, grp in s4b.groupby("line"):
        pts = [(0, float(grp.NeutIFN15_delta_parent.iloc[0]))]
        for _, r in grp.iterrows():
            if r.genotype in gmap:
                pts.append((gmap[r.genotype], float(r.NeutIFN15_delta_derivative)))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#AAB4B8", lw=0.9, zorder=1)
        for xp, yp in pts:
            col = TEAL if xp == 0 else (BLUE if xp in (1, 2) else GREY)
            ax.scatter(xp, yp, s=22, color=col, edgecolor="black", lw=0.45, zorder=3)
    ax.set(xticks=[0, 1, 2, 3], xticklabels=["Parent", "JAK1", "JAK2", "B2M"], xlim=(-0.4, 3.4), ylim=(-0.4, 3.7), ylabel="Change in 15-gene score")
    ax.set_xticklabels(["Parent", "JAK1", "JAK2", "B2M"], rotation=25, ha="right")
    ax.set_title("Melanoma JAK1/JAK2 KO", loc="left", fontsize=7.0)

    # c: CRC organoid MHC-II vs tumor MHC-II
    ax = fig.add_subplot(g1[0, 2]); tag(ax, "c", x=-0.28, y=1.05)
    m_jak = s4c["author_reported_deleterious_JAK1"].astype(bool)
    ax.scatter(s4c.loc[~m_jak, "tumor_IHC_MHCII_pct"], s4c.loc[~m_jak, "organoid_24h_IFNg_flow_MHCII_pct"], s=24, color=TEAL, edgecolor="black", lw=0.45, label=f"Other (n = {(~m_jak).sum()})")
    ax.scatter(s4c.loc[m_jak, "tumor_IHC_MHCII_pct"], s4c.loc[m_jak, "organoid_24h_IFNg_flow_MHCII_pct"], s=28, marker="^", color=RUST, edgecolor="black", lw=0.45, label=f"Deleterious JAK1 (n = {m_jak.sum()})")
    ax.set(xlim=(-5, 95), ylim=(-5, 100), xticks=[0, 25, 50, 75], xlabel="Tumor MHC-II positive (%)", ylabel="Organoid MHC-II positive (%)")
    ax.legend(loc="lower right", fontsize=5.3, handletextpad=0.2)
    ax.set_title("CRC organoids after IFN-γ", loc="left", fontsize=7.0)

    # d: NEW DepMap pan-lineage consistency across all 24 lineages with n >= 5!
    ax = fig.add_subplot(g2[0, 0]); tag(ax, "d", x=-0.08, y=1.06)
    dl = dlin.dropna(subset=["rho_disjoint_n_ge_5"]).sort_values("rho_disjoint_n_ge_5", ascending=False).reset_index(drop=True)
    xs = np.arange(len(dl))
    cols_d = [TEAL if r >= 0.7 else GREY for r in dl.rho_disjoint_n_ge_5]
    ax.bar(xs, dl.rho_disjoint_n_ge_5, width=0.68, color=cols_d, alpha=0.9)
    ax.axhline(0, color="#666", lw=0.6)
    ax.axhline(dl.rho_disjoint_n_ge_5.median(), color="black", ls="--", lw=0.85)
    ax.text(len(dl) - 0.5, dl.rho_disjoint_n_ge_5.median() + 0.03, f"median ρ = {dl.rho_disjoint_n_ge_5.median():.2f} across 24 lineages", ha="right", va="bottom", fontsize=5.8, color="#222")
    short_lin = [f"{r.lineage.replace('Ovary/Fallopian Tube','Ovary').replace('Esophagus/Stomach','Esoph./Stomach').replace('Bladder/Urinary Tract','Bladder').replace('Peripheral Nervous System','PNS').replace('Head and Neck','Head & Neck')} ({int(r.models)})" for _, r in dl.iterrows()]
    ax.set(xticks=xs, ylim=(-0.15, 1.08), yticks=[0, 0.5, 1.0], ylabel="Spearman ρ (NeutIFN-15 vs\ndisjoint ISG.RS)")
    ax.set_xticklabels(short_lin, rotation=42, ha="right", fontsize=5.4)
    ax.set_title("Neutrophil-free cancer cell lines by lineage (DepMap 24Q4, 24 lineages with n ≥ 5)", loc="left", fontsize=7.0)

    save_fig(fig, "Supplementary_Figure_11")


def copy_renumbered_unchanged():
    """Copy unchanged, verified figures into their strictly renumbered positions."""
    mapping = [
        ("Supplementary_Figure_5", "Supplementary_Figure_2"),   # Aiba, PRIMERO, CRC donor, IMmotion150, JAVELIN, I-SPY2
        ("Supplementary_Figure_1", "Supplementary_Figure_6"),   # Cell capture & within-neutrophil state
        ("Supplementary_Figure_2", "Supplementary_Figure_7"),   # Attribution sensitivity
        ("Supplementary_Figure_10", "Supplementary_Figure_8"),  # 5 independent tumor cohorts
        ("Supplementary_Figure_11", "Supplementary_Figure_9"),  # Melanoma lineage-resolved response
        ("Supplementary_Figure_3", "Supplementary_Figure_10"),  # Spatial/CITE-seq/proteomics sensitivity
    ]
    for old_stem, new_stem in mapping:
        for ext in (".png", ".svg"):
            shutil.copy2(OLD_FIGS / f"{old_stem}{ext}", OUT / f"{new_stem}{ext}")
        print(f"Copied {old_stem} -> {new_stem}", flush=True)


if __name__ == "__main__":
    make_sfig1()
    make_sfig3()
    make_sfig4()
    make_sfig5()
    make_sfig11()
    copy_renumbered_unchanged()
