"""Generate publication-grade Figure 8, upgraded Supplementary Figure 5 (panels a-f),
and new Supplementary Figure 12 (600 dpi PNG + Arial SVG) matching the exact Nature
Communications palette and house style of make_main_figures.py / make_supp_figures.py.
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
NEW_A = DATA / "clinical_pancohort_benchmark"
P2 = DATA / "fibroblast_s05_validation"
OUT = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript/figures"))
OUT.mkdir(parents=True, exist_ok=True)

fam = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "Liberation Sans"
plt.rcParams.update({
    "font.family": fam, "font.size": 7, "axes.titlesize": 7.4, "axes.titleweight": "bold",
    "axes.labelsize": 7, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
    "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False,
    "legend.fontsize": 5.8, "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
})

TEAL, RUST, BLUE, GREY, GOLD, PLUM = "#007C76", "#BD5940", "#426A96", "#8C979A", "#D9A441", "#7A5C99"
LRUST = "#D9A08F"
W = 7.08  # 180 mm Nature Communications full width


def tag(ax, letter, x=-0.18, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=600)
    fig.savefig(OUT / f"{stem}.svg")
    t = (OUT / f"{stem}.svg").read_text(encoding="utf8").replace("'Liberation Sans'", "Arial").replace("Liberation Sans", "Arial")
    (OUT / f"{stem}.svg").write_text(t, encoding="utf8")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.svg", flush=True)


def make_fig8():
    """Main Figure 8: Non-interferon epithelial hijacking of EcoTyper Fibroblast S05."""
    dm = pd.read_table(P2 / "module1_depmap_per_model.tsv")
    pdx = pd.read_table(P2 / "module1_pdx_per_model.tsv")
    geomx_pat = pd.read_table(P2 / "module2_geomx_patient_summary.tsv")
    vis = pd.read_table(P2 / "module2_visium_hd_summary.tsv")
    m3_main = pd.read_table(P2 / "module3_clinical_bulk_fibro.tsv")
    m3_pheno = pd.read_table(P2 / "module3_imvigor210_phenotype.tsv")

    fig = plt.figure(figsize=(W, 6.75))
    gt = fig.add_gridspec(1, 3, left=0.075, right=0.985, top=0.935, bottom=0.545, wspace=0.40)
    gb = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], left=0.145, right=0.985, top=0.415, bottom=0.090, wspace=0.36)

    # a: Pure cancer cells (zero fibroblasts)
    ax = fig.add_subplot(gt[0, 0]); tag(ax, "a", x=-0.26, y=1.05)
    mes_neural = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other"}
    mel_germ = {"Skin", "Eye", "Testis"}
    dm_epi = dm[~dm["OncotreeLineage"].isin(mes_neural | mel_germ)]
    dm_mes = dm[dm["OncotreeLineage"].isin(mes_neural)]
    groups_a = [
        (f"Epithelial-organ\n(n = {len(dm_epi)})", dm_epi["Fibroblast S05__mean_log2p1"], dm_epi["Fibroblast S03__mean_log2p1"]),
        (f"Breast PDX\n(human, n = {len(pdx)})", pdx["Fibroblast S05__mean_log2p1"], pdx["Fibroblast S03__mean_log2p1"]),
        (f"Sarcoma/CNS\n(n = {len(dm_mes)})", dm_mes["Fibroblast S05__mean_log2p1"], dm_mes["Fibroblast S03__mean_log2p1"]),
    ]
    w = 0.30
    for i, (_, s05_v, s03_v) in enumerate(groups_a):
        ax.boxplot([s05_v], positions=[i - w / 2], widths=0.25, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.1), whiskerprops=dict(lw=0.75), capprops=dict(lw=0.75),
                   boxprops=dict(facecolor=RUST, alpha=0.82, lw=0.6))
        ax.boxplot([s03_v], positions=[i + w / 2], widths=0.25, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.1), whiskerprops=dict(lw=0.75), capprops=dict(lw=0.75),
                   boxprops=dict(facecolor=TEAL, alpha=0.75, lw=0.6))
        pct_gt = (s05_v.values > s03_v.values).mean() * 100
        ax.text(i, 4.98, f"S05 > S03\n{pct_gt:.1f}%", ha="center", va="top", fontsize=5.6,
                color=RUST if pct_gt > 50 else TEAL, fontweight="bold")
    handles_a = [
        Patch(facecolor=RUST, edgecolor="black", lw=0.5, alpha=0.82, label="Fibroblast S05"),
        Patch(facecolor=TEAL, edgecolor="black", lw=0.5, alpha=0.75, label="Fibroblast S03 (ctrl)"),
    ]
    ax.set(xticks=[0, 1, 2], xticklabels=[g[0] for g in groups_a], ylim=(0.0, 5.75), yticks=[0, 1, 2, 3, 4, 5],
           ylabel=r"Mean $\log_2$(1 + TPM or human CPM)")
    ax.tick_params(axis="x", labelsize=5.8)
    ax.legend(handles=handles_a, loc="upper center", ncol=2, fontsize=5.3, handlelength=1.0, columnspacing=0.6, borderaxespad=0.15)
    ax.set_title("Cancer cell lines and PDXs", loc="left", fontsize=7.0)

    # b: GeoMx WTA 10 CRC patients (PanCK+ minus PanCK-)
    ax = fig.add_subplot(gt[0, 1]); tag(ax, "b", x=-0.28, y=1.05)
    gp = geomx_pat[geomx_pat.mapping_mode == "strict_frozen"]
    sigs_b = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"]
    cols_b = [RUST, TEAL, BLUE]
    short_b = ["Fibro.\nS05", "Fibro.\nS03", "Pan-F-\nTBRS"]
    for i, (s, col) in enumerate(zip(sigs_b, cols_b)):
        p_pct = gp[gp.signature == s].pivot(index="patient", columns="mask", values="median_midrank_pct")
        p_loq = gp[gp.signature == s].pivot(index="patient", columns="mask", values="median_frac_loq")
        dp = (p_pct["PanCK+"] - p_pct["PanCK-"]).to_numpy()
        dl = (p_loq["PanCK+"] - p_loq["PanCK-"]).to_numpy()
        ax.boxplot([dp], positions=[i - 0.16], widths=0.24, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.1), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                   boxprops=dict(facecolor=col, alpha=0.82, lw=0.6))
        ax.boxplot([dl], positions=[i + 0.16], widths=0.24, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.1), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                   boxprops=dict(facecolor=col, alpha=0.30, hatch="///", edgecolor=col, lw=0.6))
        ax.scatter(np.full(len(dp), i - 0.16) + np.linspace(-0.04, 0.04, len(dp)), dp, color=col, edgecolor="white", lw=0.3, s=11, zorder=4)
        ax.scatter(np.full(len(dl), i + 0.16) + np.linspace(-0.04, 0.04, len(dl)), dl, color="white", edgecolor=col, lw=0.7, s=11, zorder=4)
        n_pos = int((dp > 0).sum())
        yt = 0.285 if i == 0 else -0.375
        p_txt = "P = 0.002 / 0.008" if i == 2 else "P = 0.002"
        ax.text(i, yt, f"{n_pos}/10 > 0\n{p_txt}", ha="center", va="center", fontsize=5.3, color=col, fontweight="bold")
    handles_b = [
        Patch(facecolor=GREY, edgecolor="black", lw=0.5, alpha=0.80, label="Δ Percentile"),
        Patch(facecolor=GREY, edgecolor="black", lw=0.5, alpha=0.30, hatch="///", label="Δ LOQ frac."),
    ]
    ax.axhline(0, color="#555", ls="--", lw=0.8)
    ax.set(xticks=[0, 1, 2], xticklabels=short_b, ylim=(-0.44, 0.37), yticks=[-0.4, -0.2, 0, 0.2],
           ylabel="PanCK+ minus PanCK− (paired Δ)")
    ax.tick_params(axis="x", labelsize=6.0)
    ax.legend(handles=handles_b, loc="upper right", fontsize=5.3, handlelength=1.1, borderaxespad=0.15)
    ax.set_title("GeoMx CRC (n = 10; 88 paired ROIs)", loc="left", fontsize=7.0)

    # c: Visium HD 8 um mirrored butterfly chart
    ax = fig.add_subplot(gt[0, 2]); tag(ax, "c", x=-0.26, y=1.05)
    pats = ["P1CRC", "P2CRC", "P5CRC"]
    x_c = np.arange(3)
    bw = 0.25
    for si, (sig, col, lbl) in enumerate(zip(sigs_b, cols_b, ["Fibro. S05", "Fibro. S03", "Pan-F-TBRS"])):
        piv = vis[vis.signature == sig].pivot(index="patient", columns="category", values="mol_share").loc[pats] * 100
        epi = piv["epithelial_singlet"].to_numpy()
        fib = piv["fibroblast_singlet"].to_numpy()
        xp = x_c + (si - 1) * bw
        ax.bar(xp, epi, width=bw * 0.86, color=col, alpha=0.88, label=lbl)
        ax.bar(xp, -fib, width=bw * 0.86, color=col, alpha=0.30, hatch="///", edgecolor=col, lw=0.6)
        for k in range(3):
            if si == 0:
                ax.text(xp[k], epi[k] + 2.0, f"{epi[k]:.0f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color=col)
                ax.text(xp[k], -fib[k] - 2.5, f"{fib[k]:.1f}", ha="center", va="top", fontsize=5.0, color=col)
            elif si == 1:
                ax.text(xp[k], -fib[k] - 2.5, f"{fib[k]:.0f}", ha="center", va="top", fontsize=5.4, fontweight="bold", color=col)
    ax.axhline(0, color="black", lw=0.8)
    ax.set(xticks=x_c, xticklabels=["P1", "P2", "P5"], ylim=(-62, 102), yticks=[-50, -25, 0, 25, 50, 75],
           yticklabels=["50", "25", "0", "25", "50", "75"],
           xlabel="CRC Visium HD section (8 µm)", ylabel="UMI share (%)  [↓ Fibro. | ↑ Epith.]")
    ax.legend(loc="upper right", fontsize=5.2, handlelength=0.9, borderaxespad=0.12)
    ax.set_title("Visium HD (all bins in denominator)", loc="left", fontsize=7.0)

    # d: 9 clinical bulk cohorts Spearman decoupling
    ax = fig.add_subplot(gb[0, 0]); tag(ax, "d", x=-0.30, y=1.05)
    studies = ["Mariathasan", "Kim", "Braun", "Zhao", "Gide", "Liu", "Hugo", "Van Allen", "Riaz"]
    sub_pct = m3_main[m3_main.scoring == "pct"].set_index("study").loc[studies]
    y_d = np.arange(len(studies))
    bh = 0.25
    ax.barh(y_d - bh, sub_pct["rho_S03_vs_PanFTBRS"], height=bh, color=TEAL, alpha=0.85, label="ρ(S03, Pan-F-TBRS) [stroma ctrl]")
    ax.barh(y_d, sub_pct["rho_S05_vs_S03"], height=bh, color=PLUM, alpha=0.90, label="ρ(S05, S03) [decoupled/inverted]")
    ax.barh(y_d + bh, sub_pct["rho_S05_vs_Epi4"], height=bh, color=RUST, alpha=0.85, label="ρ(S05, EPCAM/KRT8/18/19)")
    ax.axvline(0, color="black", lw=0.8)
    short_ct = {"Mariathasan": "IMvigor210 (BLCA*)", "Kim": "Kim (STAD*)", "Braun": "Braun (RCC*)", "Zhao": "Zhao (GBM)",
                "Gide": "Gide (SKCM)", "Liu": "Liu (SKCM)", "Hugo": "Hugo (SKCM)", "Van Allen": "Van Allen (SKCM)", "Riaz": "Riaz (SKCM)"}
    ax.set(yticks=y_d, yticklabels=[short_ct[s] for s in studies], xlim=(-0.72, 1.02), ylim=(11.15, -0.6),
           xticks=[-0.6, -0.3, 0, 0.3, 0.6, 0.9], xlabel="Within-cohort Spearman ρ (percentile score)")
    ax.tick_params(axis="y", labelsize=5.8)
    ax.legend(loc="lower right", ncol=1, fontsize=5.1, handlelength=1.0, borderaxespad=0.18)
    ax.set_title("Nine clinical bulk cohorts (*carcinomas)", loc="left", fontsize=7.0)

    # e: IMvigor210 histological immune-phenotype mirror reversal
    ax = fig.add_subplot(gb[0, 1]); tag(ax, "e", x=-0.22, y=1.05)
    ph = m3_pheno[m3_pheno.scoring == "gsva"]
    phens = ["desert", "excluded", "inflamed"]
    x_e = np.arange(3)
    for sig, col, mk, lbl in [
        ("Fibroblast_S05", RUST, "o", r"Fibroblast S05 ($P = 1.1 \times 10^{-4}$)"),
        ("Fibroblast_S03", TEAL, "s", r"Fibroblast S03 ($P = 0.013$)"),
        ("PanF_TBRS", BLUE, "^", r"Pan-F-TBRS ($P = 0.051$)"),
    ]:
        s = ph[ph.signature == sig].set_index("phenotype").loc[phens]
        meds, q25, q75 = s["median"].to_numpy(), s["q25"].to_numpy(), s["q75"].to_numpy()
        ax.errorbar(x_e, meds, yerr=[meds - q25, q75 - meds], fmt=f"-{mk}", color=col, lw=1.35, ms=4.5, capsize=2.5, label=lbl, zorder=3)
    ax.axhline(0, color="#888", ls=":", lw=0.8)
    ax.set(xticks=x_e, xticklabels=["Desert\n(n = 69)", "Excluded\n(n = 113)", "Inflamed\n(n = 62)"],
           xlim=(-0.35, 2.35), ylim=(-0.78, 0.72), yticks=[-0.6, -0.3, 0, 0.3, 0.6],
           xlabel="IMvigor210 histological immune phenotype", ylabel="GSVA score (median & IQR)")
    ax.text(0.97, 0.05, "IMvigor210 response AUC:\nS03 = 0.426 · Pan-F-TBRS = 0.420\nFibroblast S05 = 0.508",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.4, color="#2B363C",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7F8", ec="#C8D1D5", lw=0.6))
    ax.legend(loc="upper left", fontsize=5.3, handlelength=1.4, borderaxespad=0.15)
    ax.set_title("IMvigor210 immune-phenotype reversal", loc="left", fontsize=7.0)

    save_fig(fig, "Figure_8")


def make_upgraded_sfig5():
    """Upgraded Supplementary Fig. 5 (a-f): adds two-sided multi-signature Formula (1)
    generalization across 8 signatures in IMvigor210 (panels e and f) while preserving a-d."""
    mcs = pd.read_csv(NEW_A / "multicohort_group_simulation.tsv", sep="\t")
    mobs = pd.read_csv(NEW_A / "multimethod_observed.tsv", sep="\t")
    mobs_s = pd.read_csv(NEW_A / "multimethod_observed_summary.tsv", sep="\t")
    mperm = pd.read_csv(NEW_A / "multimethod_permutations.tsv", sep="\t")
    m4 = pd.read_table(P2 / "module4_multisig_group_sim.tsv")
    m4s = pd.read_table(P2 / "module4_sensitivity_nb100x_and_loggauss.tsv")

    fig = plt.figure(figsize=(W, 8.95))
    gs = fig.add_gridspec(3, 2, left=0.135, right=0.975, top=0.960, bottom=0.060, wspace=0.38, hspace=0.44)

    # a: 9-cohort observed-label bulk simulation & recovery
    ax = fig.add_subplot(gs[0, 0]); tag(ax, "a", x=-0.30, y=1.05)
    mc2 = mcs.copy()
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
    ax.legend(loc="lower left", fontsize=4.8, handletextpad=0.2, borderaxespad=0.12)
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

    # c: Multi-method observed-label inflation and covariance recovery (32 seeds)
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

    # d: Multi-method 199-permutation null spread
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "d", x=-0.26, y=1.05)
    bar_specs = [
        ("measured", "measured", -0.30, TEAL, "Measured"),
        ("patient", "dependence_retained", -0.15, "#B5735F", "Pat. CV, retained"),
        ("patient", "independent", 0.00, LRUST, "Pat. CV, indep."),
        ("estimate", "dependence_retained", 0.15, "#8A3F2B", "Est. CV, retained"),
        ("estimate", "independent", 0.30, RUST, "Est. CV, indep."),
    ]
    for disp, arm, off, col, lbl in bar_specs:
        vals, exts = [], []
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
    ax.set_title("Permutation spread & extreme AUCs", loc="left", fontsize=7.0)

    # e: NEW Multi-signature two-sided inflation & recovery (1x linear TPM)
    ax = fig.add_subplot(gs[2, 0]); tag(ax, "e", x=-0.30, y=1.05)
    zs = np.linspace(-3.3, 3.5, 250)
    ax.plot(zs, norm.cdf(zs), color="black", lw=1.0, ls="--", label="Analytical Φ(z)")
    ax.axhline(0.5, color="#BBB", ls=":", lw=0.7)
    ax.axvline(0.0, color="#BBB", ls=":", lw=0.7)
    for _, r in m4.iterrows():
        ax.plot([r.welch_z_matched, r.welch_z_matched], [r.measured_auc_matched, r.sim_est_ind_median], color="#CBD2D6", lw=0.75, zorder=2)
    ax.scatter(m4.welch_z_matched, m4.sim_est_ind_median, s=22, marker="s", color=RUST, zorder=4, label="Estimate CV, indep.")
    ax.scatter(m4.welch_z_matched, m4.sim_pat_ind_median, s=18, marker="^", color=GOLD, zorder=3, label="Patient CV, indep.")
    ax.scatter(m4.welch_z_matched, m4.sim_pat_dep_median, s=20, marker="o", facecolor="white", edgecolor=TEAL, lw=0.9, zorder=5, label="Patient CV, retained")
    ax.scatter(m4.welch_z_matched, m4.measured_auc_matched, s=16, marker="o", color=TEAL, zorder=6, label="Measured patients")
    lbl_pos = {
        "NeutIFN-15": (1.84, 1.065, "center"),
        "IFN-gamma-6": (3.04, 0.89, "center"),
        "Ayers 18-gene GEP": (2.15, 0.83, "left"),
        "ISG.RS": (0.78, 0.91, "right"),
        "IMmotion150 Teff": (2.75, 0.49, "center"),
        "Fibroblast S05": (-0.42, 0.62, "right"),
        "Pan-F-TBRS (CAF)": (-1.05, 0.08, "left"),
        "Fibroblast S03": (-1.50, -0.025, "left"),
    }
    for _, r in m4.iterrows():
        lx, ly, ha = lbl_pos[r.signature]
        short = r.signature.replace(" (CAF)", "").replace("IMmotion150 ", "IM150 ").replace("Ayers 18-gene ", "").replace("IFN-gamma-6", "IFN-γ-6")
        if r.signature == "IMmotion150 Teff":
            short += "*"
        ax.text(lx, ly, short, fontsize=5.1, ha=ha, va="center", color="#222")
    ax.set(xlim=(-3.0, 3.65), ylim=(-0.08, 1.11), xticks=[-2, 0, 2], yticks=[0, 0.5, 1.0],
           xlabel="Observed Welch z (IMvigor210, 8 signatures)", ylabel="Simulated AUC (1× TPM NB)")
    ax.legend(loc="upper left", fontsize=4.6, handletextpad=0.2, borderaxespad=0.12)
    ax.set_title("Eight signatures · two-sided 1× TPM NB", loc="left", fontsize=7.0)

    # f: NEW Continuous log-Gaussian exact check (all 8/8 signatures) + 100x NB sensitivity
    ax = fig.add_subplot(gs[2, 1]); tag(ax, "f", x=-0.26, y=1.05)
    m4j = m4.merge(m4s, on="signature").sort_values("log_gauss_meas_auc").reset_index(drop=True)
    ys8 = np.arange(len(m4j))
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    ax.scatter(m4j.log_gauss_meas_auc, ys8 + 0.14, s=22, color=TEAL, zorder=5, label="Measured (log mean z)")
    ax.scatter(m4j.log_gauss_pat_sd_cov, ys8 - 0.14, s=20, facecolor="white", edgecolor=TEAL, lw=0.9, zorder=5, label="Patient cov. restored")
    ax.scatter(m4j.log_gauss_est_se_ind, ys8, s=20, marker="s", color=RUST, zorder=4, label="Estimate SE (log-Gauss.)")
    ax.scatter(m4j.nb100x_est_ind_gsva, ys8, s=18, marker="^", facecolor="white", edgecolor=BLUE, lw=0.85, zorder=4, label="100× count NB (GSVA)")
    s_lbls = [s.replace(" (CAF)", "").replace("IMmotion150 ", "IM150 ").replace("Ayers 18-gene ", "").replace("IFN-gamma-6", "IFN-γ-6") for s in m4j.signature]
    ax.set(yticks=ys8, yticklabels=s_lbls, xlim=(-0.05, 1.06), xticks=[0, 0.25, 0.5, 0.75, 1.0],
           xlabel="AUC (IMvigor210; 32 / 16 seeds)")
    ax.tick_params(axis="y", labelsize=5.7)
    ax.legend(loc="lower center", ncol=2, fontsize=4.5, handletextpad=0.2, columnspacing=0.5, borderaxespad=0.18)
    ax.set_ylim(-1.85, len(m4j) - 0.35)
    ax.set_title("Exact log-Gaussian & 100× count scale", loc="left", fontsize=7.0)

    save_fig(fig, "Supplementary_Figure_5")


def make_sfig12():
    """New Supplementary Fig. 12: DepMap 24-lineage spectrum, IMvigor210 Lund2 mirror
    subtypes, Braun ccRCC WES purity audit, and 9-cohort clinical AUC contrast."""
    dlin = pd.read_table(P2 / "module1_depmap_by_lineage.tsv")
    lund = pd.read_table(P2 / "module3_imvigor210_lund2.tsv")
    braun = pd.read_table(P2 / "module3_braun_purity_patients.tsv").dropna(subset=["purity"])
    rauc = pd.read_table(P2 / "module3_response_auc_9cohorts.tsv")

    fig = plt.figure(figsize=(W, 7.20))
    g1 = fig.add_gridspec(1, 1, left=0.09, right=0.98, top=0.955, bottom=0.635)
    g2 = fig.add_gridspec(1, 3, left=0.09, right=0.98, top=0.470, bottom=0.100, wspace=0.44)

    # a: DepMap 24 lineages S05 minus S03
    ax = fig.add_subplot(g1[0, 0]); tag(ax, "a", x=-0.08, y=1.06)
    dl = dlin[dlin.n_models >= 5].copy()
    dl["delta"] = dl["s05_med_log2p1"] - dl["s03_med_log2p1"]
    dl = dl.sort_values("delta", ascending=False).reset_index(drop=True)
    xs = np.arange(len(dl))
    cols_a = [RUST if v > 0 else TEAL for v in dl.delta]
    ax.bar(xs, dl.delta, width=0.68, color=cols_a, alpha=0.88)
    ax.axhline(0, color="black", lw=0.7)
    short_lin = [f"{r.lineage.replace('Ovary/Fallopian Tube','Ovary').replace('Esophagus/Stomach','Esoph./Stom.').replace('Bladder/Urinary Tract','Bladder').replace('Peripheral Nervous System','PNS').replace('Head and Neck','Head & Neck')} ({int(r.n_models)})" for _, r in dl.iterrows()]
    ax.set(xticks=xs, ylim=(-1.25, 1.88), yticks=[-1, 0, 1], ylabel="Median " + r"$\log_2$(1 + TPM)" + "\n(Fibro. S05 minus S03)")
    ax.set_xticklabels(short_lin, rotation=42, ha="right", fontsize=5.3)
    ax.text(0.99, 0.92, "Epithelial-organ lines: S05 > S03 (up to 100%)   |   Sarcoma / CNS: S03 > S05",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.7, color="#333")
    ax.set_title("Fibroblast S05 minus S03 across 24 non-haematological cancer cell-line lineages (DepMap 24Q4)", loc="left", fontsize=7.0)

    # b: IMvigor210 Lund2 molecular subtypes mirror image
    ax = fig.add_subplot(g2[0, 0]); tag(ax, "b", x=-0.28, y=1.05)
    l_ord = ["UroA", "Genomically unstable", "UroB", "Basal/SCC-like", "Infiltrated"]
    l_short = ["UroA\n(90)", "GU\n(53)", "UroB\n(15)", "Basal\n(56)", "Infilt.\n(84)"]
    lu = lund.set_index("Lund2").loc[l_ord]
    xl = np.arange(len(l_ord))
    ax.axhline(0, color="#888", ls=":", lw=0.75)
    ax.plot(xl, lu.S05_med, "-o", color=RUST, lw=1.3, ms=4.2, label="Fibroblast S05")
    ax.plot(xl, lu.S03_med, "-s", color=TEAL, lw=1.3, ms=4.2, label="Fibroblast S03")
    ax.plot(xl, lu.TBRS_med, marker="^", ls="--", color=BLUE, lw=1.1, ms=3.8, label="Pan-F-TBRS")
    ax.set(xticks=xl, xticklabels=l_short, xlim=(-0.4, 4.4), ylim=(-0.62, 0.66), yticks=[-0.5, 0, 0.5],
           xlabel="IMvigor210 Lund2 subtype", ylabel="Median GSVA score")
    ax.tick_params(axis="x", labelsize=5.4)
    ax.legend(loc="upper left", fontsize=5.0, handlelength=1.2, borderaxespad=0.12)
    ax.text(0.97, 0.04, "S05 " + r"$P = 6.4 \times 10^{-22}$" + "\nS03 " + r"$P = 1.4 \times 10^{-24}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.2, color="#333")
    ax.set_title("Lund2 subtype mirror", loc="left", fontsize=7.0)

    # c: Braun ccRCC WES tumor purity audit (n = 117)
    ax = fig.add_subplot(g2[0, 1]); tag(ax, "c", x=-0.28, y=1.05)
    for col_name, col, lbl in [
        ("Fibroblast_S05__gsva", RUST, "S05 (ρ = −0.12, NS)"),
        ("Fibroblast_S03__gsva", TEAL, "S03 (ρ = −0.23, P = 0.014)"),
        ("PanF_TBRS__gsva", BLUE, "Pan-F-TBRS (ρ = −0.23, P = 0.012)"),
    ]:
        xv = braun["purity"].to_numpy()
        yv = braun[col_name].to_numpy()
        if col_name != "PanF_TBRS__gsva":
            ax.scatter(xv, yv, s=8, color=col, alpha=0.42, lw=0)
        m, b = np.polyfit(xv, yv, 1)
        xline = np.linspace(xv.min(), xv.max(), 50)
        ax.plot(xline, m * xline + b, color=col, lw=1.35, ls="--" if col_name == "PanF_TBRS__gsva" else "-", label=lbl)
    ax.axhline(0, color="#999", ls=":", lw=0.7)
    ax.set(xlim=(0.08, 0.96), ylim=(-1.05, 1.08), xticks=[0.2, 0.5, 0.8], yticks=[-0.8, 0, 0.8],
           xlabel="WES tumor purity (Braun, n = 117)", ylabel="Bulk GSVA score")
    ax.legend(loc="lower left", fontsize=4.8, handlelength=1.2, borderaxespad=0.12)
    ax.set_title("Braun ccRCC purity", loc="left", fontsize=7.0)

    # d: 9-cohort clinical response AUC contrast (S05 vs S03, GSVA)
    ax = fig.add_subplot(g2[0, 2]); tag(ax, "d", x=-0.28, y=1.05)
    rg = rauc[rauc.scoring == "gsva"]
    piv_a = rg.pivot(index="study", columns="signature", values="auc")
    st_ord = piv_a["Fibroblast_S03"].sort_values().index.tolist()
    y9 = np.arange(len(st_ord))
    ax.axvline(0.5, color="#999", ls=":", lw=0.8)
    for yi, st in enumerate(st_ord):
        v3 = piv_a.loc[st, "Fibroblast_S03"]
        v5 = piv_a.loc[st, "Fibroblast_S05"]
        ax.plot([v3, v5], [yi, yi], color="#B7C0C4", lw=0.9, zorder=2)
    ax.scatter(piv_a.loc[st_ord, "Fibroblast_S03"], y9, s=22, color=TEAL, zorder=4, label="Fibroblast S03")
    ax.scatter(piv_a.loc[st_ord, "Fibroblast_S05"], y9, s=22, color=RUST, marker="s", zorder=4, label="Fibroblast S05")
    ax.set(yticks=y9, yticklabels=[s.replace("Mariathasan", "IMvigor210") for s in st_ord],
           xlim=(0.18, 0.72), xticks=[0.25, 0.50, 0.70], xlabel="Objective response AUC (GSVA)")
    ax.tick_params(axis="y", labelsize=5.5)
    ax.legend(loc="lower right", fontsize=5.0, handletextpad=0.2, borderaxespad=0.12)
    ax.set_title("Response AUC shift (9 cohorts)", loc="left", fontsize=7.0)

    save_fig(fig, "Supplementary_Figure_12")


if __name__ == "__main__":
    make_fig8()
    make_upgraded_sfig5()
    make_sfig12()
