"""Generate Supplementary Figures 16 and 17 matching the exact unified NC visual grammar.
  - Supplementary_Figure_16: Pan-TCGA 30-cancer zero-scRNA composition calibration (n=8,620, Median-Ratio vs NNLS,
    12 unseen carcinomas, 8 non-epithelial negative controls) + real-world TCGA physical-bulk pruning audit (n=7,179).
  - Supplementary_Figure_17: Outcome-blind bulk deconvolution rescue ceiling across granulocyte-inclusive tumors
    (n=264 LOCO pairs) and real physical bulk BRCA24 (n=24 paired scRNA-bulk).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon

ROOT = Path(r"e:\public_oncology_ideas_20261121")
PAN  = ROOT / "data" / "pan_literature_audit" / "results"
OUT  = ROOT / "manuscript" / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

TEAL  = "#00778B"
RUST  = "#C83E4D"
GOLD  = "#E09F3E"
PLUM  = "#6D597A"
SBLUE = "#3D7EA6"
GREEN = "#2A9D8F"
AMBER = "#E76F51"
DARK  = "#1D2A3A"
GRAY  = "#7F8C8D"


def save_both(fig, stem):
    for ext in ("png", "svg"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {stem}.png + .svg", flush=True)


def make_sfig_16():
    cal = pd.read_csv(PAN / "tcga_30cancers_sota_epic_quantiseq.tsv", sep="\t")
    ltpm = pd.read_csv(PAN / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t")
    cal = cal.merge(
        ltpm[["cancer", "tpm_medr_lk", "tpm_qseq_lk", "tpm_epic_mrna_lk", "tpm_epic_cell_lk"]],
        on="cancer", how="left",
    )
    pr  = pd.read_csv(PAN / "tcga_pruning_deep_diagnostics.tsv", sep="\t")

    fig = plt.figure(figsize=(18.4, 13.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.36, left=0.065, right=0.975, top=0.945, bottom=0.070)

    # ---- a: All 30 TCGA cancers: Length-normalized TPM comparison (MedR vs quanTIseq vs EPIC) + RSEM NNLS ----
    ax_a = fig.add_subplot(gs[0, 0])
    cal_s = cal.sort_values("tpm_medr_lk", ascending=True).reset_index(drop=True)
    ya = np.arange(len(cal_s))
    ax_a.axvline(0, color="#555555", ls=":", lw=0.9)
    for i, r in cal_s.iterrows():
        v_nn = r["nnls_rho_imm_vs_meth_leuk"]
        v_mr = r["tpm_medr_lk"]
        v_qs = r["tpm_qseq_lk"]
        v_ep = r["tpm_epic_mrna_lk"]
        if np.isfinite(v_nn) and np.isfinite(v_mr):
            ax_a.plot([v_nn, v_mr], [i, i], color="#CCCCCC", lw=1.0, zorder=1)
        is_epi = r["group"] == "Epithelial_carcinoma"
        clr = TEAL if (is_epi and r["seen_in_9sc"]) else (SBLUE if is_epi else PLUM)
        if np.isfinite(v_ep):
            ax_a.scatter([v_ep], [i], s=22, marker="^", color=RUST, alpha=0.78, zorder=2)
        if np.isfinite(v_nn):
            ax_a.scatter([v_nn], [i], s=22, facecolors="white", edgecolors="#666666", lw=0.9, zorder=3)
        if np.isfinite(v_qs):
            ax_a.scatter([v_qs], [i], s=26, marker="D", color=GOLD, edgecolors="#444444", lw=0.45, alpha=0.92, zorder=4)
        if np.isfinite(v_mr):
            ax_a.scatter([v_mr], [i], s=36, color=clr, edgecolors="white", lw=0.5, zorder=5)
    lbls_a = [f"{r['cancer']} (n={r['n_tumors']})" + ("*" if (r['group']=='Epithelial_carcinoma' and not r['seen_in_9sc']) else ("†" if r['group']!='Epithelial_carcinoma' else "")) for _, r in cal_s.iterrows()]
    ax_a.set_yticks(ya); ax_a.set_yticklabels(lbls_a, fontsize=6.9)
    ax_a.set_xlim(-0.34, 0.90)
    ax_a.set_xlabel(r"Within-cancer Spearman $\rho$ (immune $\hat{f}$ vs 450K DNA-meth leukocyte; Len-TPM)")
    ax_a.set_title("a   TCGA 30-cancer calibration on GENCODE v22 Len-TPM (n = 8,577)", loc="left", pad=8)
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=6.2, label="sigorigin med-ratio: 10 seen epi (+0.630)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SBLUE, markersize=6.2, label="sigorigin med-ratio: 12 unseen* (+0.590)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PLUM, markersize=6.2, label="sigorigin med-ratio: 8 non-epi† (+0.358)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=GOLD, markeredgecolor="#444444", markersize=5.2, label="quanTIseq 1.22.0 Len-TPM (22 epi +0.555; P=0.21)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#666666", markersize=5.2, label="sigorigin NNLS RSEM (22 epi +0.448)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=RUST, markersize=5.5, label="EPIC 1.1.7 Len-TPM mRNA (22 epi +0.370)"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="#DDDDDD")

    # ---- b: Biological negative control: Epithelial mRNA-mass fraction across 22 carcinomas vs 8 non-epithelial cancers ----
    ax_b = fig.add_subplot(gs[0, 1])
    cal_b = cal.sort_values("medr_med_epi", ascending=True).reset_index(drop=True)
    yb = np.arange(len(cal_b))
    cols_b = [PLUM if r["group"] != "Epithelial_carcinoma" else (TEAL if r["seen_in_9sc"] else SBLUE) for _, r in cal_b.iterrows()]
    ax_b.barh(yb, 100.0 * cal_b["medr_med_epi"], height=0.72, color=cols_b, alpha=0.88, edgecolor="white", lw=0.4)
    for i, r in cal_b.iterrows():
        v = 100.0 * r["medr_med_epi"]
        if r["group"] != "Epithelial_carcinoma" or r["cancer"] in ("ACC", "LIHC"):
            ax_b.text(v + 1.2, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold",
                      color=PLUM if r["group"] != "Epithelial_carcinoma" else "#444444")
    ax_b.set_yticks(yb); ax_b.set_yticklabels(cal_b["cancer"].tolist(), fontsize=6.9)
    ax_b.set_xlim(0, 102)
    ax_b.set_xlabel("Median-Ratio estimated epithelial mRNA-mass fraction (%)")
    ax_b.set_title("b   Biological specificity: 22 carcinomas vs 8 non-epithelial solid cancers", loc="left", pad=8)
    epi_m = 100.0 * cal.loc[cal["group"] == "Epithelial_carcinoma", "medr_med_epi"].median()
    ne_m  = 100.0 * cal.loc[cal["group"] != "Epithelial_carcinoma", "medr_med_epi"].median()
    p_neg = mannwhitneyu(cal.loc[cal["group"] == "Epithelial_carcinoma", "medr_med_epi"],
                         cal.loc[cal["group"] != "Epithelial_carcinoma", "medr_med_epi"]).pvalue
    ax_b.text(0.98, 0.05,
              f"22 epithelial carcinomas: med {epi_m:.1f}%\n"
              f"8 non-epithelial solid cancers: med {ne_m:.1f}%\n"
              f"SARC 0.2% · GBM 0.8% · PCPG 0.8% · LGG 1.5%\n"
              r"Mann–Whitney $P = 6.5 \times 10^{-6}$",
              transform=ax_b.transAxes, fontsize=7.3, fontweight="bold", va="bottom", ha="right",
              bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.95))

    # ---- c: TCGA physical-bulk pruning payoff (n=34 pruned non-epi cores across 7,179 epithelial tumors) ----
    ax_c = fig.add_subplot(gs[1, 0]); ax_c.axis("off")
    ax_c.set_title("c   TCGA physical-bulk pruning audit (n = 34 non-epithelial cores, 7,179 tumors)", loc="left", pad=18)
    sgs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.34)

    def pair_sub(sax, ov, pv, ttl, ylab, pstr, good="up", ylim=None):
        for a, b in zip(ov, pv):
            col = TEAL if ((b > a and good == "up") or (b < a and good == "down")) else RUST
            sax.plot([0, 1], [a, b], color=col, alpha=0.40, lw=1.0, zorder=2)
        sax.scatter(np.zeros(len(ov)), ov, s=22, color="#666666", alpha=0.8, zorder=3)
        sax.scatter(np.ones(len(pv)),  pv, s=24, color=TEAL, alpha=0.9, zorder=4)
        m0, m1 = np.median(ov), np.median(pv)
        sax.plot([0, 1], [m0, m1], color="#111111", lw=2.3, marker="D", markersize=5.2, zorder=6)
        sax.text(-0.08, m0, f"{m0:+.2f}", ha="right", va="center", fontsize=7.5, fontweight="bold")
        sax.text(1.08,  m1, f"{m1:+.2f}", ha="left",  va="center", fontsize=7.5, fontweight="bold", color=TEAL)
        sax.set_xticks([0, 1]); sax.set_xticklabels(["Unpruned", "LOCO-pruned"], fontsize=8.0)
        sax.set_xlim(-0.44, 1.44)
        if ylim: sax.set_ylim(*ylim)
        sax.set_ylabel(ylab, fontsize=7.9); sax.set_title(ttl, fontsize=8.4, fontweight="bold", pad=5)
        sax.text(0.5, 0.96, pstr, transform=sax.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
        sax.spines["top"].set_visible(False); sax.spines["right"].set_visible(False)

    pair_sub(fig.add_subplot(sgs[0, 0]), pr["o_epiA"].values, pr["p_epiA"].values,
             "Canonical epithelial anchor (n = 34)", r"TCGA median $\rho$ (↓ better)",
             "All: P = 0.0065\nEpi-contam (n=20): P = 0.0020", "down", (-0.32, 0.34))
    pair_sub(fig.add_subplot(sgs[0, 1]), pr["o_parA"].values, pr["p_parA"].values,
             "Target parent-lineage anchor (n = 34)", r"TCGA median $\rho$ (↑ better)",
             r"All: $P = 6.2 \times 10^{-5}$" + "\n" + r"Epi-contam (n=20): $P = 3.6 \times 10^{-5}$", "up", (-0.10, 1.05))

    # ---- d: DNA-methylation Leukocyte Fraction shift on epithelial-contaminated immune signatures + honest stroma contrast ----
    ax_d = fig.add_subplot(gs[1, 1])
    SHOW_D = [
        ("3CA_Mac_MP7_StressHSP",   "3CA Mac Stress/HSP [Myel]",  GOLD),
        ("3CA_CD8_MP10_HSP",        "3CA CD8 HSP [T/NK]",         TEAL),
        ("Senbabaoglu_NK_cells",    "Senbabaoglu NK [T/NK]",      GOLD),
        ("Senbabaoglu_CD8_T_cells", "Senbabaoglu CD8 T [T/NK]",   TEAL),
        ("3CA_B_MP1_Plasma",        "3CA Plasma B [B]",           TEAL),
        ("Jiang2018_TIDE_Tex",      "Jiang TIDE Tex [T/NK]",      GOLD),
        ("3CA_CD4_MP6_IFN",         "3CA CD4 IFN [T/NK]",         TEAL),
        ("3CA_CD8_MP4_IFN",         "3CA CD8 IFN [T/NK]",         TEAL),
        ("3CA_Mac_MP4_IFN",         "3CA Mac IFN [Myel]",         TEAL),
        ("NeutIFN-15",              "NeutIFN-15 [Neut, RED]",     RUST),
        ("Fibroblast S06",          "EcoTyper Fib S06 [Stroma]*", PLUM),
        ("3CA_Fib_MP20_MHCII",      "3CA Fib MHCII [Stroma]†",    PLUM),
    ]
    pr_map = pr.set_index("signature")
    yd = np.arange(len(SHOW_D))[::-1]
    ax_d.axvline(0, color="#666666", ls=":", lw=0.9)
    ax_d.axhline(1.5, color="#CCCCCC", ls="--", lw=1.0)
    for idx_r, (sk, lbl, clr) in enumerate(SHOW_D):
        yy = yd[idx_r]
        r = pr_map.loc[sk]
        v0, v1 = float(r["o_lk_z"]), float(r["p_lk_z"])
        ax_d.annotate("", xy=(v1, yy), xytext=(v0, yy),
                      arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.35", color=clr, lw=1.9), zorder=4)
        ax_d.scatter([v0], [yy], s=36, facecolors="white", edgecolors="#555555", lw=1.2, zorder=5)
        ax_d.scatter([v1], [yy], s=42, color=clr, edgecolors="white", lw=0.5, zorder=6)
        delta = v1 - v0
        tx = max(v0, v1) + 0.018 if delta >= 0 else min(v0, v1) - 0.018
        ha = "left" if delta >= 0 else "right"
        ax_d.text(tx, yy, f"{delta:+.2f}", va="center", ha=ha, fontsize=7.0, fontweight="bold", color=clr)
    ax_d.set_yticks(yd); ax_d.set_yticklabels([x[1] for x in SHOW_D], fontsize=7.6)
    ax_d.set_xlim(-0.20, 0.82)
    ax_d.set_xlabel(r"TCGA 22-carcinoma z-score $\rho$ vs 450K DNA-meth leukocyte fraction (○ unpruned → ● pruned)")
    ax_d.set_title("d   DNA-methylation leukocyte shift on pruned immune & stromal cores", loc="left", pad=8)
    ax_d.text(0.02, 0.40,
              "15 epi-contaminated immune cores:\n"
              "DNA-meth leuk z-score +0.465 → +0.578\n"
              "(Wilcoxon P = 0.035)\n"
              "*Fib S06: DNA pur +0.22 → +0.03 (CAF −0.04→+0.29)\n"
              "†Fib MHCII: 7/7 HLA/CD74 dropped → leuk +0.59→+0.33",
              transform=ax_d.transAxes, fontsize=6.7, va="center", ha="left",
              bbox=dict(boxstyle="round,pad=0.26", fc="#FAFAFA", ec="#CCCCCC", alpha=0.96))

    save_both(fig, "Supplementary_Figure_16")


def make_sfig_17():
    dec_g = pd.read_csv(PAN / "granulocyte_tumors_deconv_bayesprism.tsv", sep="\t")
    dec_b = pd.read_csv(PAN / "brca24_physical_bulk_deconv_bayesprism.tsv", sep="\t")

    fig = plt.figure(figsize=(18.4, 13.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.35, left=0.068, right=0.975, top=0.945, bottom=0.075)

    # ---- a: Scatter of Eq. (1) molecular share vs official BayesPrism 2.2.3 across 264 LOCO pairs ----
    ax_a = fig.add_subplot(gs[0, 0])
    tier_col = {"GREEN": GREEN, "AMBER": GOLD, "RED": RUST}
    for t in ["RED", "AMBER", "GREEN"]:
        s = dec_g[dec_g["tl"] == t]
        ax_a.scatter(100.0 * s["med_mol_share"], s["prho_bp_upd"], s=26, color=tier_col[t],
                     alpha=0.72, edgecolors="white", lw=0.35, label=f"{t} (n={len(s)})", zorder=4)
    ax_a.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_a.axvline(20, color=RUST, ls="--", lw=1.0, alpha=0.7); ax_a.axvline(50, color=GREEN, ls="--", lw=1.0, alpha=0.7)
    ax_a.set_xlim(-3, 103); ax_a.set_ylim(-0.62, 1.05)
    ax_a.set_xlabel("Eq. (1) named-parent molecular share in tumor (%)")
    ax_a.set_ylabel(r"BayesPrism 2.2.3 partial $\rho$ (parent intrinsic | epi)")
    ax_a.set_title("a   Eq. (1) share tracks official BayesPrism 2.2.3 recovery (CRC + NSCLC, n = 264)", loc="left", pad=8)
    ax_a.text(0.98, 0.04,
              r"BayesPrism 2.2.3 (Gibbs $Z$): $\rho = +0.411$ ($P = 3.6 \times 10^{-12}$)" + "\n"
              r"BayesPrism 2.2.3 (Upd $\psi$): $\rho = +0.407$ ($P = 5.8 \times 10^{-12}$)" + "\n"
              r"Prospective bulk-NNLS tier: G $+0.81$ vs R $+0.59$ ($P = 3.0 \times 10^{-6}$)" + "\n"
              r"RefPost: $\rho = +0.520$ ($P = 1.2 \times 10^{-19}$) · SubHiRes: $+0.359$",
              transform=ax_a.transAxes, fontsize=6.7, fontweight="bold", va="bottom", ha="right",
              bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.95))
    ax_a.legend(loc="lower left", fontsize=7.3, frameon=True, edgecolor="#DDDDDD")

    # ---- b: Conditional epithelial bleed-through rho(X, E | P) across GREEN / AMBER / RED in CRC + NSCLC ----
    ax_b = fig.add_subplot(gs[0, 1])
    tier_ord = ["GREEN", "AMBER", "RED"]
    xb = np.arange(3); bw = 0.22
    for mi, (col, lbl, clr) in enumerate([
        ("true_rho_PE",       r"True biological $\rho(P,E)$",      "#B0B7C3"),
        ("bleed_epi_direct",  r"Direct bulk $\rho(X,E|P)$",        "#6C757D"),
        ("bleed_epi_bp_upd",  r"BayesPrism 2.2.3 $\rho(X,E|P)$",   TEAL),
        ("bleed_epi_refpost", r"RefPost $\rho(X,E|P)$",            SBLUE),
    ]):
        meds = [dec_g.loc[dec_g["tl"] == t, col].median() for t in tier_ord]
        q25s = [dec_g.loc[dec_g["tl"] == t, col].quantile(0.25) for t in tier_ord]
        q75s = [dec_g.loc[dec_g["tl"] == t, col].quantile(0.75) for t in tier_ord]
        offs = (mi - 1.5) * bw * 0.90
        ax_b.bar(xb + offs, meds, width=bw * 0.80, color=clr, alpha=0.88, edgecolor="white", label=lbl, zorder=3)
        ax_b.errorbar(xb + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", lw=0.9, capsize=2.2, zorder=4)
        for xi, mv, qv in zip(xb + offs, meds, q75s):
            ax_b.text(xi, qv + 0.022, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=clr if mi >= 2 else "#444444")
    ax_b.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_b.set_xticks(xb); ax_b.set_xticklabels(["GREEN (n=83)", "AMBER (n=60)", "RED (n=121)"], fontsize=8.3)
    ax_b.set_ylim(-0.10, 1.05)
    ax_b.set_ylabel(r"Conditional epithelial bleed-through $\rho(X,E|P)$ & true $\rho(P,E)$")
    ax_b.set_title("b   Conditional bleed-through ρ(X,E|P) separates GREEN vs RED beyond biology", loc="left", pad=8)
    ax_b.legend(loc="upper left", fontsize=6.8, frameon=True, edgecolor="#DDDDDD", ncol=2)
    ax_b.text(0.98, 0.97,
              r"BP $\rho(X,E|P)$: G $+0.11$ vs R $+0.33$ ($P = 2.7 \times 10^{-5}$)" + "\n"
              r"Bulk-NNLS tier: G $+0.15$ vs R $+0.31$ ($P = 3.3 \times 10^{-3}$)",
              transform=ax_b.transAxes, fontsize=6.6, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))

    # ---- c: Real physical bulk BRCA24 (n=24): BayesPrism 2.2.3 conditional bleed-through rho(X,E|P) vs mol_share ----
    ax_c = fig.add_subplot(gs[1, 0])
    for t in ["RED", "AMBER", "GREEN"]:
        s = dec_b[dec_b["tl_brca"] == t]
        ax_c.scatter(100.0 * s["brca_sc_mol_share"], s["bleed_epi_bp_upd"], s=34, color=tier_col[t],
                     alpha=0.82, edgecolors="white", lw=0.45, label=f"{t} (n={len(s)})", zorder=4)
    ax_c.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_c.axvline(20, color=RUST, ls="--", lw=1.0, alpha=0.7); ax_c.axvline(50, color=GREEN, ls="--", lw=1.0, alpha=0.7)
    bmap = dec_b.set_index("signature")
    for sk, (lbl, (xt, yt), ha) in {
        "3CA_Fib_MP6_CellCycle":   ("3CA Fib CellCycle",  (25, 0.78), "left"),
        "Fibroblast S05":          ("Fib S05",            (39, 0.68), "left"),
        "Monocyte/macrophage S05": ("Mono/Mac S05",       (40, 0.52), "left"),
        "Fibroblast S03":          ("Fib S03",            (66, -0.32), "center"),
    }.items():
        if sk not in bmap.index: continue
        x0 = 100.0 * float(bmap.loc[sk, "brca_sc_mol_share"])
        y0 = float(bmap.loc[sk, "bleed_epi_bp_upd"])
        if not np.isfinite(y0): continue
        ax_c.annotate(f"{lbl} ({y0:+.2f})", xy=(x0, y0), xytext=(xt, yt), fontsize=6.9, fontweight="bold" if sk in ("3CA_Fib_MP6_CellCycle", "Fibroblast S05") else "normal",
                      ha=ha, va="center", color=DARK, bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6))
    ax_c.set_xlim(-4, 104); ax_c.set_ylim(-0.62, 0.98)
    ax_c.set_xlabel("Matched breast scRNA named-parent molecular share (%, n = 24)")
    ax_c.set_ylabel(r"BRCA24 physical bulk BayesPrism conditional bleed $\rho(X,E|P)$")
    ax_c.set_title("c   BRCA24 physical bulk (n = 24): conditional ρ(X,E|P) & paired bleed reduction", loc="left", pad=8)
    ax_c.text(0.98, 0.96,
              r"BP cond. $\rho(X,E|P)$: $\rho = -0.186$ ($P = 0.048$; MW $P = 0.082$)" + "\n"
              r"Paired $\Delta$bleed (BP−Direct): G $-0.157$ vs R $-0.038$ ($P = 0.0026$)" + "\n"
              r"RefPost $\rho(X,E|P)$: $\rho = -0.270$ ($P = 0.0037$; MW $P = 0.033$)" + "\n"
              r"Note: true biological $\rho(P,E)$ is G $+0.252$ vs R $+0.549$",
              transform=ax_c.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))
    ax_c.legend(loc="lower left", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")

    # ---- d: BRCA24 n=24 par|epi comparison across Direct, BayesPrism 2.2.3, RefPost, SubHiRes ----
    ax_d = fig.add_subplot(gs[1, 1])
    xd = np.arange(3); bw = 0.19
    for mi, (col, lbl, clr) in enumerate([
        ("par_epi_direct",             "Direct bulk",                    "#8D99AE"),
        ("prho_bp_upd",                "BayesPrism 2.2.3 (Gibbs+upd ψ)", TEAL),
        ("par_epi_refpost",            "RefPost (fixed ref)",            SBLUE),
        ("prho_sub_nn_par_ctrl_epi",   "SubHiRes (zero-scRNA f)",        PLUM),
    ]):
        meds = [dec_b.loc[dec_b["tl_brca"] == t, col].median() for t in tier_ord]
        q25s = [dec_b.loc[dec_b["tl_brca"] == t, col].quantile(0.25) for t in tier_ord]
        q75s = [dec_b.loc[dec_b["tl_brca"] == t, col].quantile(0.75) for t in tier_ord]
        offs = (mi - 1.5) * bw
        ax_d.bar(xd + offs, meds, width=bw * 0.88, color=clr, alpha=0.88, edgecolor="white", label=lbl, zorder=3)
        ax_d.errorbar(xd + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", lw=0.9, capsize=2.2, zorder=4)
        for xi, mv, qv in zip(xd + offs, meds, q75s):
            ax_d.text(xi, qv + 0.022, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=clr if mi > 0 else "#444444")
    ax_d.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_d.set_xticks(xd); ax_d.set_xticklabels(["GREEN (n=44)", "AMBER (n=24)", "RED (n=46)"], fontsize=8.3)
    ax_d.set_ylim(-0.22, 0.82)
    ax_d.set_ylabel(r"BRCA24 physical bulk partial $\rho$ (parent intrinsic | epi)")
    ax_d.set_title("d   BRCA24 physical bulk (n = 24): directional level & paired BayesPrism gain", loc="left", pad=8)
    ax_d.legend(loc="upper right", fontsize=6.8, frameon=True, edgecolor="#DDDDDD")
    ax_d.text(0.02, 0.96,
              "BP level: G +0.290 vs R +0.129 (MW P = 0.12)\n"
              "Paired BP−Direct gain: G +0.142 vs R +0.039 (P = 0.049)\n"
              "Bulk-MedR tier level: G +0.338 vs R +0.150 (P = 0.36)",
              transform=ax_d.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))

    save_both(fig, "Supplementary_Figure_17")


if __name__ == "__main__":
    make_sfig_16()
    make_sfig_17()
    print("DONE Supplementary Figures 16 & 17!")
