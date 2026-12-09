"""
Generate the complete Route B Inverted-Pyramid 7-Figure Suite (Figure_1..7.{png,svg})
and archive Supplementary Figures 13-15 into manuscript/figures/.
Reads exclusively from official data/ and archive/pre_routeB_20261209/figures/.
"""
import os, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr, norm
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(os.environ.get("NEUTIFN_ROOT", r"e:\public_oncology_ideas_20261121"))
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_20261209" / "results"
FS   = DATA / "figure_source"
NEW_A = DATA / "nc_upgrade_20261205"
ARCH_FIGS = ROOT / "archive" / "pre_routeB_20261209" / "figures"
OUT  = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

TEAL, RUST, BLUE, GREY, GOLD, PLUM = "#007C76", "#BD5940", "#426A96", "#8C979A", "#D9A441", "#7A5C99"
LRUST = "#D9A08F"

DT_COLORS = {
    "Lineage_identity":              "#00798C",
    "Within_lineage_shared_pathway": "#D1495B",
    "EcoTyper_state":                "#EDAE49",
    "Within_lineage_state_other":    "#5C6B73",
    "Composite_clinical":            "#7B5EA7",
}
DT_LABELS = {
    "Lineage_identity":              "Lineage identity (n=60)",
    "Within_lineage_shared_pathway": "Within-lineage shared pathway (n=43)",
    "EcoTyper_state":                "EcoTyper state member list (n=17)",
    "Within_lineage_state_other":    "Within-lineage state (other, n=15)",
    "Composite_clinical":            "Composite clinical (n=5)",
}
LIN_COLORS = {
    "Neutrophil": "#00798C",
    "myeloid":    "#EDAE49",
    "epithelial": "#D1495B",
    "T_NK":       "#30638E",
    "B":          "#7B5EA7",
    "stroma":     "#66A182",
    "other":      "#B8C0C8",
}

def save_both(fig, stem, dpi=300):
    fig.savefig(OUT / f"{stem}.png", dpi=dpi)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.png and {stem}.svg", flush=True)


# =====================================================================
# FIGURE 1: Pan-Literature Eq. (2) Law, Neutrophils & 3-Modality Audit
# =====================================================================
def make_figure_1(master, tum):
    fig = plt.figure(figsize=(18.0, 13.6))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25, left=0.068, right=0.97, top=0.955, bottom=0.565)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.28, width_ratios=[1.05, 1.05],
                               left=0.175, right=0.955, top=0.465, bottom=0.085)

    # a: Phase diagram
    ax_a = fig.add_subplot(gs_top[0, 0])
    valid = tum[(tum["signature"] != "IFN-gamma-6") & (tum["parent_rna_fraction"] > 0) &
                np.isfinite(tum["parent_rel_density"]) & (tum["parent_rel_density"] > 0)]
    gt50_bg = valid[valid["parent_mol_share"] > 0.5]
    le50_bg = valid[valid["parent_mol_share"] <= 0.5]
    ax_a.scatter(le50_bg["parent_rna_fraction"], le50_bg["parent_rel_density"], s=3, color="#E8B4BC", alpha=0.14, rasterized=True, zorder=1)
    ax_a.scatter(gt50_bg["parent_rna_fraction"], gt50_bg["parent_rel_density"], s=3, color="#A8DADC", alpha=0.18, rasterized=True, zorder=1)
    f_grid = np.logspace(-4.1, -0.04, 400)
    ax_a.plot(f_grid, (1.0 - f_grid) / f_grid, "k--", lw=1.6, zorder=4)

    s140 = master[master["signature"] != "IFN-gamma-6"].copy()
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = s140[(s140["design_type"] == dt) & (s140["med_f"] > 0) & (s140["med_R"] > 0)]
        ax_a.scatter(sub["med_f"], sub["med_R"], s=44, c=DT_COLORS[dt], edgecolors="white", linewidths=0.6, alpha=0.92, zorder=5)

    callouts_a = {
        "Bagaev_Neutrophil_signature": ("Bagaev Neutrophil",   (0.45, 2.3),  "right"),
        "Patil2022_Plasma_B":          ("Patil Plasma B",      (0.32, 0.72), "right"),
        "Bagaev_CAF":                  ("Bagaev CAF",          (0.35, 2.8),  "right"),
        "Bagaev_T_cells":              ("Bagaev T cells",      (1.55, 0.42), "left"),
        "NeutIFN-15":                  ("NeutIFN-15",          (0.42, 3.2),  "right"),
        "NeuMap_hPreNeu_cycle_top20":  ("NeuMap hPreNeu",      (0.45, 4.8),  "right"),
        "Fibroblast S05":              ("EcoTyper Fib S05",    (0.30, 0.34), "right"),
        "Chu2023_CD8_Tstr_HSP":        ("Chu CD8 Tstr (HSP)",  (2.45, 2.55), "left"),
        "Chu2023_CD8_Tisg_IFN":        ("Chu CD8 Tisg (IFN)",  (0.32, 0.25), "right"),
        "Jiang2018_TIDE_MDSC":         ("Jiang TIDE MDSC",     (0.42, 0.65), "right"),
        "3CA_Cancer_MP12_EMTI":        ("3CA Cancer EMT-I",    (1.30, 0.25), "left"),
    }
    for sig_name, (lbl, (fx, ry), ha) in callouts_a.items():
        row = s140[s140["signature"] == sig_name]
        if len(row) == 0: continue
        x0, y0 = float(row["med_f"].iloc[0]), float(row["med_R"].iloc[0])
        ax_a.annotate(lbl, xy=(x0, y0), xytext=(x0 * fx, y0 * ry), fontsize=7.6,
                      fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP") else "normal",
                      ha=ha, va="center", color="#1A1A1A",
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3), zorder=7)
    ax_a.set_xscale("log"); ax_a.set_yscale("log")
    ax_a.set_xlim(1.2e-4, 1.35); ax_a.set_ylim(0.025, 950)
    ax_a.set_xlabel(r"Named-parent RNA fraction in tumor ($f_c$, log scale)")
    ax_a.set_ylabel(r"Relative expression density ($R_c$, log scale)")
    ax_a.set_title("a   Pan-literature Eq. (1) phase diagram (140 signatures × 145 tumors)", loc="left", pad=8)
    ax_a.text(0.025, 0.035,
              "19,022 defined pairs (9 cancers)\n"
              r"Spearman $\rho$(mol, Shapley) = 0.908" + "\n"
              "Above 50% curve: parent leads 5,802/5,955 (97.4%)",
              transform=ax_a.transAxes, fontsize=7.6, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.93))
    leg_a = [Line2D([0], [0], color="k", ls="--", lw=1.4, label=r"$R_{50}=(1-f_c)/f_c$ (50% share)")] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DT_COLORS[k], markersize=6.5, label=DT_LABELS[k])
        for k in ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other", "Composite_clinical"]
    ]
    ax_a.legend(handles=leg_a, loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    # b: Within-lineage-to-bulk law
    ax_b = fig.add_subplot(gs_top[0, 1])
    order_dt = ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other"]
    short_dt = ["Lineage\nidentity\n(n=60)", "Within-lineage\nshared pathway\n(n=43)", "EcoTyper\nstate lists\n(n=17)", "Within-lineage\nstate (other)\n(n=15)"]
    rng = np.random.default_rng(42)
    positions = np.arange(4)
    box_data = [100.0 * s140.loc[s140["design_type"] == dt, "pct_parent_leads"].values for dt in order_dt]
    bp = ax_b.boxplot(box_data, positions=positions, widths=0.44, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=2.0), whiskerprops=dict(color="#555555", lw=1.0),
                      capprops=dict(color="#555555", lw=1.0), boxprops=dict(linewidth=1.0, edgecolor="#333333"))
    for patch, dt in zip(bp["boxes"], order_dt):
        patch.set_facecolor(DT_COLORS[dt]); patch.set_alpha(0.32)
    for idx, dt in enumerate(order_dt):
        vals = 100.0 * s140.loc[s140["design_type"] == dt, "pct_parent_leads"].values
        ax_b.scatter(idx + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22, color=DT_COLORS[dt], edgecolors="white", lw=0.4, alpha=0.88, zorder=4)
        ax_b.text(idx, 102, f"med {np.median(vals):.1f}%\nR={s140.loc[s140['design_type']==dt, 'med_R'].median():.1f}×",
                  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DT_COLORS[dt])
    ax_b.axhline(50, color="#666666", ls=":", lw=1.0); ax_b.axhline(25, color="#D1495B", ls=":", lw=0.9, alpha=0.7)
    ax_b.plot([0, 0, 1, 1], [117, 121, 121, 117], color="#222222", lw=1.1)
    ax_b.text(0.5, 123, "Mann-Whitney\n" + r"$P = 3.8 \times 10^{-7}$" + "\n" + r"($R$: $P = 1.7 \times 10^{-10}$)",
              ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
    pair_txt = (
        "Same-paper paired contrasts (% parent leads):\n"
        "• Chu Nat Med 2023:  CD8 Tex 71% → Tstr 14% / Tisg 17%\n"
        "• Gavish 3CA Nat 23: Fib CAF1 83% → IFN 18% / Cycle 7%\n"
        "• Gavish 3CA Nat 23: CD8 Cyto 74% → IFN 20% / HSP 28%\n"
        "• Jiang TIDE NM 18:  CAF 79% → Tex 24% / MDSC 0.7%\n"
        "• Bagaev CC 2021:    Neut 57%* → Gran. traffic 22%*"
    )
    ax_b.text(0.99, 0.985, pair_txt, transform=ax_b.transAxes, fontsize=7.2, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.38", facecolor="#FBFBFB", edgecolor="#CCCCCC", alpha=0.96))
    ax_b.set_xticks(positions); ax_b.set_xticklabels(short_dt)
    ax_b.set_ylim(-4, 158); ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Primary tumors where named parent leads Shapley (%)")
    ax_b.set_title("b   Within-lineage-to-bulk provenance divide (140 named-parent signatures)", loc="left", pad=8)

    # c: Complete Neutrophil & NETs field audit (n=72 gran-inclusive tumors)
    ax_c = fig.add_subplot(gs_bot[0, 0])
    GRAN_COHORTS = {"CRC", "NSCLC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill"}
    tum_gran = tum[tum["cohort"].isin(GRAN_COHORTS)]
    neut_sigs = master[master["domain_group"] == "Neutrophil_and_NETs"]["signature"].tolist()
    gran_neut = tum_gran[tum_gran["signature"].isin(neut_sigs)]
    lin_order = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
    sh_cols = [f"sh_{l}" for l in lin_order]
    neut_mean = gran_neut.groupby("signature")[sh_cols].mean()
    neut_leads = gran_neut.groupby("signature")["parent_leads"].mean()
    neut_R = gran_neut.groupby("signature")["parent_rel_density"].median()
    order_n = neut_mean["sh_Neutrophil"].sort_values(ascending=True).index.tolist()
    neut_mean = neut_mean.loc[order_n]
    PRETTY_NEUT = {
        "Bagaev_Neutrophil_signature":  "Bagaev Neutrophil (CC 2021)",
        "Neutrophil abundance":         "Becht Neutrophil abund. (GB 2016)",
        "Danaher_Neutrophils":          "Danaher Neutrophils (JITC 2017)",
        "Zhang2022_NETs_neut31":        "Zhang NETs-neut31 (JITC 2022)",
        "Senbabaoglu_Neutrophils":      "Senbabaoglu Neutrophils (GB 2016)",
        "Bagaev_Granulocyte_traffic":   "Bagaev Granulocyte traffic (CC 2021)",
        "Zhang2022_NETs_19":            "Zhang NETs-19 (JITC 2022)",
        "Veglia2021_PMN_MDSC_50":       "Veglia PMN-MDSC (JEM 2021)",
        "Rooney2015_Neutrophils":       "Rooney Neutrophils (Cell 2015)",
        "Bolli2026_NeutPred_pos37":     "Bolli NeutPred pos37* (CC 2026)",
        "NeuMap_hImmunoSilent_top20":   "NeuMap hImmunoSilent (Nature)",
        "Zhang2022_NETs_lit38":         "Zhang NETs-lit38 (JITC 2022)",
        "NeuMap_hImmunosupp_CCL3_top20":"NeuMap hImmunosupp-CCL3 (Nature)",
        "NeutIFN-15":                   "NeutIFN-15 (Cancer Cell 2024)",
        "NeuMap_hIFN_top20":            "NeuMap hIFN (Nature)",
        "NeuMap_hImmature_top20":       "NeuMap hImmature (Nature)",
        "NeuMap_hAPC_Ig_top20":         "NeuMap hAPC-Ig (Nature)",
        "NeuMap_hPreNeu_cycle_top20":   "NeuMap hPreNeu-cycle (Nature)",
    }
    y_pos = np.arange(len(order_n))
    left_acc = np.zeros(len(order_n))
    for lin, col in zip(lin_order, sh_cols):
        vals = 100.0 * neut_mean[col].values
        ax_c.barh(y_pos, vals, left=left_acc, height=0.72, color=LIN_COLORS[lin], edgecolor="white", linewidth=0.35)
        left_acc += vals
    for i, sig_name in enumerate(order_n):
        pl, rv = 100.0 * neut_leads.loc[sig_name], neut_R.loc[sig_name]
        ax_c.text(101.5, i, f"{pl:4.1f}%  ({rv:4.1f}×)" if rv < 99 else f"{pl:4.1f}%  ({rv:3.0f}×)",
                  va="center", ha="left", fontsize=7.4,
                  fontweight="bold" if sig_name in ("NeutIFN-15", "Bagaev_Neutrophil_signature", "NeuMap_hPreNeu_cycle_top20") else "normal",
                  color="#005F73" if pl >= 40 else ("#9B2226" if pl < 10 else "#333333"))
    ax_c.set_yticks(y_pos); ax_c.set_yticklabels([PRETTY_NEUT.get(s, s) for s in order_n], fontsize=8.0)
    for lbl_obj, sig_name in zip(ax_c.get_yticklabels(), order_n):
        if sig_name == "NeutIFN-15":
            lbl_obj.set_fontweight("bold"); lbl_obj.set_color("#B5172E")
    ax_c.set_xlim(0, 130); ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Mean 7-lineage Shapley score share across 72 granulocyte-inclusive tumors (%)")
    ax_c.text(101.5, len(order_n) - 0.15, "Neut leads (R)", fontsize=7.5, fontweight="bold", color="#333333")
    ax_c.set_title("c   Complete neutrophil & NETs field audit (18 signatures, 9 studies, n=72)", loc="left", pad=10)
    leg_c = [Patch(facecolor=LIN_COLORS[l], label=l.replace("T_NK", "T/NK").replace("myeloid", "Myeloid").replace("epithelial", "Epithelial").replace("stroma", "Stroma").replace("other", "Other")) for l in lin_order]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.45, -0.21), ncol=7, fontsize=7.5, frameon=False)

    # d: 3-modality confirmation across 132 non-epithelial signatures
    ax_d = fig.add_subplot(gs_bot[0, 1])
    ne = master[master["named_parent"] != "epithelial"].copy()
    norm_gmx = TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=0.18)
    sc_d = ax_d.scatter(100.0 * ne["pct_epi_leads"], ne["depmap_epi_med_mean_log2"],
                        c=ne["diff_med_pct_pos_minus_neg"], cmap="RdBu_r", norm=norm_gmx,
                        s=48, edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4)
    cbar = plt.colorbar(sc_d, ax=ax_d, pad=0.025, shrink=0.84)
    cbar.set_label("Intact CRC GeoMx: PanCK+ minus PanCK− (midrank pct)", fontsize=8.0)
    callouts_d = {
        "3CA_Fib_MP6_CellCycle":      ("3CA Fib CellCycle (10/10)",   (56, 7.22), "left"),
        "Chu2023_CD8_Tstr_HSP":       ("Chu CD8 Tstr (HSP)",          (37, 6.50), "right"),
        "Leader2021_Tcycle":          ("Leader Tcycle (9/10)",        (58, 6.08), "left"),
        "NeuMap_hPreNeu_cycle_top20": ("NeuMap hPreNeu (10/10)",      (56, 5.28), "left"),
        "Monocyte/macrophage S08":    ("EcoTyper Mac S08 (10/10)",    (56, 4.55), "left"),
        "Fibroblast S04":             ("EcoTyper Fib S04 (10/10)",    (55, 3.85), "left"),
        "Jiang2018_TIDE_MDSC":        ("Jiang TIDE MDSC",             (66, 3.12), "left"),
        "Fibroblast S05":             ("EcoTyper Fib S05 (10/10)",    (56, 1.45), "left"),
        "NeutIFN-15":                 ("NeutIFN-15",                  (40, 2.52), "left"),
        "Chu2023_CD8_Tisg_IFN":       ("Chu CD8 Tisg",                (14, 4.35), "right"),
        "Fibroblast S03":             ("Fibroblast S03 (0/10)",       (22, 1.05), "left"),
        "Bagaev_T_cells":             ("Bagaev/Danaher/Rooney\nidentity anchors", (15, 0.28), "left"),
    }
    for sig_name, (lbl, (xt, yt), ha) in callouts_d.items():
        row = ne[ne["signature"] == sig_name]
        if len(row) == 0: continue
        x0, y0 = 100.0 * float(row["pct_epi_leads"].iloc[0]), float(row["depmap_epi_med_mean_log2"].iloc[0])
        ax_d.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.3,
                      fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle") else "normal",
                      ha=ha, va="center", color="#1A1A1A",
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3), zorder=6)
    ax_d.set_xlim(-3, 84); ax_d.set_ylim(-0.3, 7.9)
    ax_d.set_xlabel("9-cancer scRNA tumors led by epithelial cells (%, n=145)")
    ax_d.set_ylabel(r"DepMap 24Q4 (889 pure epithelial lines): mean $\log_2(1+\mathrm{TPM})$")
    ax_d.set_title("d   Three-modality confirmation across 132 non-epithelial signatures", loc="left", pad=10)
    ax_d.text(0.025, 0.965,
              r"scRNA vs DepMap: $\rho = +0.795$ ($P = 5.7 \times 10^{-30}$)" + "\n"
              r"scRNA vs GeoMx:  $\rho = +0.689$ ($P = 7.2 \times 10^{-20}$)" + "\n"
              r"DepMap vs GeoMx: $\rho = +0.426$ ($P = 3.5 \times 10^{-7}$)" + "\n"
              "Parentheses: CRC GeoMx PanCK+ > PanCK− patients",
              transform=ax_d.transAxes, fontsize=7.3, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    save_both(fig, "Figure_1")


# =====================================================================
# FIGURE 2: 9-Cancer Heatmap + Bidirectional GeoMx Mirror + BRCA24 Bulk
# =====================================================================
def make_figure_2(master, pat, brca):
    fig = plt.figure(figsize=(18.2, 10.6))
    gs_l = gridspec.GridSpec(1, 1, figure=fig, left=0.145, right=0.545, top=0.935, bottom=0.135)
    gs_r = gridspec.GridSpec(2, 1, figure=fig, hspace=0.40, left=0.64, right=0.975, top=0.935, bottom=0.105)

    # a: 9-cancer + 2-blood Shapley leadership heatmap
    ax_h = fig.add_subplot(gs_l[0, 0])
    HEAT_SIGS = [
        ("Bagaev_T_cells",              "Bagaev T cells [T/NK]"),
        ("IMmotion150 Teff",            "IMmotion150 T-eff [T/NK]"),
        ("Chu2023_CD8_Tex",             "Chu CD8 Tex [T/NK]"),
        ("Chu2023_CD8_Tisg_IFN",        "Chu CD8 Tisg-IFN [T/NK]"),
        ("Chu2023_CD8_Tstr_HSP",        "Chu CD8 Tstr-HSP [T/NK]"),
        ("Leader2021_Tcycle",           "Leader Tcycle [T/NK]"),
        ("TLS / B-cell",                "Curated TLS/B-cell [B]"),
        ("Patil2022_Plasma_B",          "Patil Plasma B [B]"),
        ("Cabrita2020_TLS_Nature",      "Cabrita TLS-Nature [B]"),
        ("3CA_B_MP8_IFN",               "3CA B-cell IFN [B]"),
        ("3CA_Fib_MP1_CAF1",            "3CA Fib CAF1 [Stroma]"),
        ("Bagaev_CAF",                  "Bagaev CAF [Stroma]"),
        ("Kieffer2020_ecm_myCAF",       "Kieffer ecm-myCAF [Stroma]"),
        ("Fibroblast S03",              "EcoTyper Fib S03 [Stroma]"),
        ("3CA_Fib_MP7_IFN",             "3CA Fib IFN [Stroma]"),
        ("Fibroblast S05",              "EcoTyper Fib S05 [Stroma]"),
        ("3CA_Fib_MP6_CellCycle",       "3CA Fib CellCycle [Stroma]"),
        ("Bagaev_Macrophages",          "Bagaev Macrophages [Myel]"),
        ("3CA_Mac_MP3_CellCycle",       "3CA Mac CellCycle [Myel]"),
        ("Jiang2018_TIDE_MDSC",         "Jiang TIDE MDSC [Myel]"),
        ("Bagaev_Neutrophil_signature", "Bagaev Neutrophil [Neut]"),
        ("Neutrophil abundance",        "Becht Neut abund. [Neut]"),
        ("Zhang2022_NETs_19",           "Zhang NETs-19 [Neut]"),
        ("NeutIFN-15",                  "NeutIFN-15 [Neut]"),
        ("NeuMap_hPreNeu_cycle_top20",  "NeuMap hPreNeu [Neut]"),
        ("3CA_Cancer_MP12_EMTI",        "3CA Cancer EMT-I [Epi]"),
    ]
    COL_SPECS = [
        ("Blood\nCRC\n(11)", "blood", "CRC"), ("Blood\nNSCLC\n(5)", "blood", "NSCLC"),
        ("CRC*\n(11)", "tumor", "CRC"), ("NSCLC*\n(22)", "tumor", "NSCLC"),
        ("PDAC*\n(16)", "tumor", "PDAC"), ("HNSCC*\n(23)", "tumor", "HNSCC"),
        ("Breast\n(26)", "tumor", "Breast"), ("Melan.\n(22)", "tumor", "Melanoma"),
        ("Ovar.\n(11)", "tumor", "Ovarian"), ("Blad.\n(8)", "tumor", "Bladder"),
        ("ccRCC\n(6)", "tumor", "ccRCC"),
    ]
    mat = np.full((len(HEAT_SIGS), len(COL_SPECS)), np.nan)
    lead_tag = [["" for _ in COL_SPECS] for _ in HEAT_SIGS]
    TAG_MAP = {"epithelial": "E", "myeloid": "M", "stroma": "S", "T_NK": "T", "B": "B", "Neutrophil": "N", "other": "O"}
    for ri, (sig_name, _) in enumerate(HEAT_SIGS):
        sub_s = pat[pat["signature"] == sig_name]
        for ci, (_, tis, canc) in enumerate(COL_SPECS):
            g = sub_s[(sub_s["tissue"] == tis) & (sub_s["cancer"] == canc)]
            if len(g) == 0: continue
            pct_lead = 100.0 * g["parent_leads"].mean()
            mat[ri, ci] = pct_lead
            if pct_lead < 50:
                lead_tag[ri][ci] = TAG_MAP.get(g["leading_lineage"].mode().iloc[0], "")

    im = ax_h.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    cb = plt.colorbar(im, ax=ax_h, pad=0.02, shrink=0.68)
    cb.set_label("Named parent leads Shapley (%)", fontsize=8.0)
    for ri in range(len(HEAT_SIGS)):
        for ci in range(len(COL_SPECS)):
            v = mat[ri, ci]
            if np.isnan(v): continue
            tc = "white" if v >= 58 else "#1B1B1B"
            tag = lead_tag[ri][ci]
            ax_h.text(ci, ri, f"{v:.0f}" if tag == "" else f"{v:.0f}\n({tag})", ha="center", va="center",
                      fontsize=6.2, color=tc, fontweight="bold" if v >= 70 else "normal", linespacing=0.86)
    ax_h.axvline(1.5, color="#111111", lw=1.7); ax_h.axvline(5.5, color="#555555", ls="--", lw=1.0)
    for y_div in [5.5, 9.5, 16.5, 19.5, 24.5]:
        ax_h.axhline(y_div, color="white", lw=1.8)
    ax_h.set_xticks(np.arange(len(COL_SPECS))); ax_h.set_xticklabels([c[0] for c in COL_SPECS], fontsize=7.3)
    ax_h.set_yticks(np.arange(len(HEAT_SIGS))); ax_h.set_yticklabels([x[1] for x in HEAT_SIGS], fontsize=7.7)
    for lbl_obj, (sig_name, _) in zip(ax_h.get_yticklabels(), HEAT_SIGS):
        if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle", "Jiang2018_TIDE_MDSC", "3CA_Cancer_MP12_EMTI"):
            lbl_obj.set_fontweight("bold")
    ax_h.set_title("a   Cross-cancer provenance across 161 specimens (2 blood + 9 cancers)", loc="left", pad=8)
    ax_h.text(0.0, -0.14,
              "*Granulocyte-inclusive scRNA cohorts (n = 72 tumors, left of dashed line).\n"
              "Hijacker letter when <50%: E = Epithelial, M = Myeloid, S = Stroma, T = T/NK, B = B/Plasma, N = Neutrophil, O = Other.",
              transform=ax_h.transAxes, fontsize=7.2, color="#444444")

    # b: Bidirectional intact CRC GeoMx mirror (PanCK+ non-epi vs PanCK- malignant EMT vs faithful anchors)
    ax_g = fig.add_subplot(gs_r[0, 0])
    MIRROR_SIGS = [
        ("3CA_Fib_MP6_CellCycle",      "3CA Fib CellCycle [Stroma]",      "#D1495B"),
        ("NeuMap_hPreNeu_cycle_top20", "NeuMap hPreNeu-cycle [Neut]",     "#D1495B"),
        ("3CA_CD8_MP2_CellCycle",      "3CA CD8 CellCycle [T/NK]",        "#D1495B"),
        ("3CA_Mac_MP3_CellCycle",      "3CA Mac CellCycle [Myel]",        "#D1495B"),
        ("3CA_B_MP3_CellCycle",        "3CA B CellCycle [B]",             "#D1495B"),
        ("Fibroblast S05",             "EcoTyper Fib S05 [Stroma]",       "#D1495B"),
        ("Leader2021_Tcycle",          "Leader Tcycle [T/NK]",            "#D1495B"),
        ("Monocyte/macrophage S08",    "EcoTyper Mac S08 [Myel]",         "#D1495B"),
        ("Fibroblast S04",             "EcoTyper Fib S04 [Stroma]",       "#D1495B"),
        # Faithful stroma/myeloid controls
        ("Fibroblast S03",             "EcoTyper Fib S03 [Stroma ctrl]",  "#00798C"),
        ("Bagaev_Macrophages",         "Bagaev Macrophages [Myel ctrl]",  "#00798C"),
        ("Bagaev_CAF",                 "Bagaev CAF [Stroma ctrl]",        "#00798C"),
        # Reverse flip: Epithelial-named EMT hijacked by PanCK- stroma!
        ("Bagaev_EMT_signature",       "Bagaev EMT [Epi → Stroma!]",      "#7B5EA7"),
        ("Mariathasan2018_EMT2",       "Mariathasan EMT2 [Epi → Stroma!]", "#7B5EA7"),
        ("3CA_Cancer_MP12_EMTI",       "3CA Cancer EMT-I [Epi → Stroma!]","#7B5EA7"),
    ]
    m_map = master.set_index("signature")
    yg = np.arange(len(MIRROR_SIGS))[::-1]
    ax_g.axvline(0, color="#222222", lw=1.0)
    for i, (sk, lbl, col) in enumerate(MIRROR_SIGS):
        val = float(m_map.loc[sk, "diff_med_pct_pos_minus_neg"])
        npos = int(m_map.loc[sk, "n_patients_panck_pos_gt_neg_pct"])
        ax_g.barh(yg[i], val, height=0.70, color=col, alpha=0.88, edgecolor="white", lw=0.4)
        if val >= 0:
            ax_g.text(val + 0.008, yg[i], f"{npos}/10 PanCK+", va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)
        else:
            ax_g.text(val - 0.008, yg[i], f"{10 - npos}/10 PanCK−", va="center", ha="right", fontsize=7.0, fontweight="bold", color=col)
    ax_g.set_yticks(yg); ax_g.set_yticklabels([x[1] for x in MIRROR_SIGS], fontsize=7.4)
    ax_g.set_xlim(-0.46, 0.28)
    ax_g.set_xlabel("Intact CRC GeoMx (n = 10): PanCK+ minus PanCK− midrank percentile")
    ax_g.set_title("b   Bidirectional spatial flipping in intact FFPE tissue (GeoMx WTA)", loc="left", pad=8)
    leg_g = [
        Patch(facecolor="#D1495B", label="Non-epi hijacked → PanCK+"),
        Patch(facecolor="#00798C", label="Faithful stroma/myeloid → PanCK−"),
        Patch(facecolor="#7B5EA7", label="Epi EMT hijacked → PanCK−"),
    ]
    ax_g.legend(handles=leg_g, loc="lower right", fontsize=6.9, frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    # c: 24 matched physical bulk vs scRNA breast tumors (GSE176078) + HSP dissociation decoupling
    ax_br = fig.add_subplot(gs_r[1, 0])
    b_ne = brca[brca["named_parent"] != "epithelial"].copy()
    is_hsp = b_ne["signature"].apply(lambda s: any(k in s for k in ("Tstr", "Stress", "HSP")))
    is_ifn = b_ne["signature"].apply(lambda s: ("IFN" in s or "Tisg" in s) and not any(k in s for k in ("Tstr", "Stress", "HSP")))
    other_m = (~is_hsp) & (~is_ifn)

    ax_br.axhline(0, color="#888888", ls=":", lw=0.9)
    ax_br.scatter(100.0 * b_ne.loc[other_m, "brca_sc_par_mol_share"], b_ne.loc[other_m, "rho_bulk_vs_scAll"],
                  s=36, color="#426A96", alpha=0.68, edgecolors="white", lw=0.4, label="Other non-epithelial signatures (n=111)")
    ax_br.scatter(100.0 * b_ne.loc[is_ifn, "brca_sc_par_mol_share"], b_ne.loc[is_ifn, "rho_bulk_vs_scAll"],
                  s=44, color="#EDAE49", alpha=0.92, edgecolors="#222222", lw=0.5, label="IFN/ISG signatures (coupled bulk–scRNA)")
    ax_br.scatter(100.0 * b_ne.loc[is_hsp, "brca_sc_par_mol_share"], b_ne.loc[is_hsp, "rho_bulk_vs_scAll"],
                  s=58, marker="s", color="#D1495B", alpha=0.95, edgecolors="#222222", lw=0.6, label="Stress/HSP states (dissociation decoupled!)")

    call_br = {
        "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr (ρ=−0.04)", (28, -0.04), "left"),
        "3CA_CD8_MP10_HSP":     ("3CA CD8 HSP (ρ=−0.14)",  (28, -0.15), "left"),
        "3CA_Fib_MP4_Stress":   ("3CA Fib Stress (ρ=+0.09)",(30, 0.08), "left"),
        "NeutIFN-15":           ("NeutIFN-15\n(sc 0.3%, bulk ρ=0.70)", (20, 0.72), "left"),
        "Fibroblast S05":       ("Fib S05 (epi ρ=+0.51,\nstroma ρ=−0.09)", (27, 0.49), "left"),
        "Bagaev_T_cells":       ("Bagaev T cells\n(sc 96%, f ρ=+0.56)", (64, 0.25), "left"),
    }
    for sk, (lbl, (xt, yt), ha) in call_br.items():
        r = b_ne[b_ne["signature"] == sk]
        if len(r) == 0: continue
        x0, y0 = 100.0 * float(r["brca_sc_par_mol_share"].iloc[0]), float(r["rho_bulk_vs_scAll"].iloc[0])
        ax_br.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.0,
                       fontweight="bold" if sk in ("Chu2023_CD8_Tstr_HSP", "NeutIFN-15", "Fibroblast S05") else "normal",
                       ha=ha, va="center", color="#1A1A1A",
                       bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.84),
                       arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3))
    ax_br.set_xlim(-4, 104); ax_br.set_ylim(-0.24, 0.88)
    ax_br.set_xlabel("Matched breast scRNA named-parent molecular share (%, n = 24)")
    ax_br.set_ylabel(r"Physical bulk vs scRNA total score ($\rho$)")
    ax_br.set_title("c   24 matched bulk–scRNA breast tumors (GSE176078) & HSP decoupling", loc="left", pad=8)
    ax_br.legend(loc="lower right", fontsize=6.8, frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    ax_br.text(0.98, 0.96,
               r"Parent mol share vs bulk $f_c$ tracking:" + "\n" + r"$\rho = +0.360$ ($P = 2.2 \times 10^{-5}$, n=132)",
               transform=ax_br.transAxes, fontsize=7.1, va="top", ha="right",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.93))
    save_both(fig, "Figure_2")


# =====================================================================
# FIGURE 3: Two-Sided Eq. (1) Simulation Bias (32 OA Sigs + Mechanism)
# =====================================================================
def make_figure_3(sim):
    con  = pd.read_csv(DATA / "open_group_simulation/inputs/contrasts.tsv", sep="\t")
    runs = pd.read_csv(DATA / "open_group_simulation/open_group_runs.tsv", sep="\t")
    size = pd.read_csv(DATA / "open_group_simulation/open_group_size_summary.tsv", sep="\t")
    dobs = pd.read_csv(DATA / "review_20261204/mechanism/dependence_observed.tsv", sep="\t")

    fig = plt.figure(figsize=(18.2, 10.6))
    gs_l = gridspec.GridSpec(1, 1, figure=fig, left=0.135, right=0.505, top=0.935, bottom=0.135)
    gs_r = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.42, left=0.58, right=0.975, top=0.935, bottom=0.10)

    # a: 32 flagship OA signatures two-sided collapse & recovery
    ax_s = fig.add_subplot(gs_l[0, 0])
    sim_s = sim.sort_values("meas_logz_auc", ascending=True).reset_index(drop=True)
    ys = np.arange(len(sim_s))
    ax_s.axvspan(0.0, 0.10, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_s.axvspan(0.90, 1.00, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_s.axvline(0.50, color="#777777", ls="--", lw=1.0, zorder=1)
    for i, r in sim_s.iterrows():
        ax_s.plot([r["meas_logz_auc"], r["lg_est_se_indep"]], [i, i], color="#D1495B", alpha=0.45, lw=1.3, zorder=2)
    ax_s.scatter(sim_s["nb_est_cv_indep"], ys, s=24, marker="s", color="#EDAE49", alpha=0.85, edgecolors="#8A5A00", lw=0.4, zorder=3, label="Group-sim (1× NB GSVA, est CV)")
    ax_s.scatter(sim_s["lg_est_se_indep"], ys, s=36, marker="^", color="#D1495B", edgecolors="#6A040F", lw=0.5, zorder=4, label="Group-sim (log-Gaussian, est SE)")
    ax_s.scatter(sim_s["lg_pat_cov_dep"],  ys, s=32, marker="D", color="#00798C", edgecolors="white", lw=0.4, zorder=5, label="Restored patient var + cov")
    ax_s.scatter(sim_s["meas_logz_auc"],   ys, s=44, marker="o", facecolors="none", edgecolors="#111111", lw=1.25, zorder=6, label="Measured patient AUC")
    PRETTY_SIM = {
        "Bagaev_Proliferation_rate": "Bagaev Proliferation", "NeuMap_hPreNeu_cycle_top20": "NeuMap hPreNeu-cycle",
        "IFN-gamma-6": "IFN-γ-6 (Ayers)", "IMmotion150 Teff": "IMmotion150 T-eff",
        "Chu2023_CD8_Tstr_HSP": "Chu CD8 Tstr (HSP)", "Rooney2015_CYT": "Rooney CYT",
        "NeutIFN-15": "NeutIFN-15", "Ayers 18-gene GEP": "Ayers 18-gene GEP",
        "NeuMap_hIFN_top20": "NeuMap hIFN", "ISG.RS": "Benci ISG.RS",
        "Chu2023_CD8_Tisg_IFN": "Chu CD8 Tisg (IFN)", "Chu2023_CD8_Tex": "Chu CD8 Tex",
        "Patil2022_Plasma_B": "Patil Plasma B", "Fibroblast S05": "EcoTyper Fib S05",
        "Bagaev_T_cells": "Bagaev T cells", "TLS / B-cell": "Curated TLS / B-cell",
        "Bagaev_Macrophages": "Bagaev Macrophages", "Jiang2018_TIDE_MDSC": "Jiang TIDE MDSC",
        "Cabrita2020_TLS_Nature": "Cabrita TLS (Nature)", "3CA_Mac_MP7_StressHSP": "3CA Mac Stress/HSP",
        "Danaher_Neutrophils": "Danaher Neutrophils", "Zhang2022_NETs_lit38": "Zhang NETs-lit38",
        "3CA_Mac_MP6_MAC1": "3CA Mac MAC1", "Zhang2022_NETs_19": "Zhang NETs-19",
        "Neutrophil abundance": "Becht Neutrophil abund.", "Bagaev_Neutrophil_signature": "Bagaev Neutrophil",
        "Chakravarthy2018_CECM_up50": "Chakravarthy C-ECM", "Fibroblast S03": "EcoTyper Fib S03",
        "Bagaev_CAF": "Bagaev CAF", "Kieffer2020_ecm_myCAF": "Kieffer ecm-myCAF",
        "Pan-F-TBRS (CAF)": "Mariathasan Pan-F-TBRS", "Bagaev_EMT_signature": "Bagaev EMT",
    }
    ax_s.set_yticks(ys); ax_s.set_yticklabels([PRETTY_SIM.get(s, s) for s in sim_s["signature"]], fontsize=7.8)
    for lo, sn in zip(ax_s.get_yticklabels(), sim_s["signature"]):
        if sn in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20", "Zhang2022_NETs_lit38"):
            lo.set_fontweight("bold")
    ax_s.set_xlim(-0.04, 1.04)
    ax_s.set_xlabel("ROC AUC in IMvigor210 (n = 298; 32 seeds per signature)")
    ax_s.set_title("a   Two-sided Eq. (2) simulation collapse & recovery (32 OA signatures)", loc="left", pad=8)
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.48, -0.09), ncol=2, fontsize=7.4, frameon=True, edgecolor="#DDDDDD")
    ax_s.text(0.02, 0.985,
              "27/32 extreme (≥0.90 or ≤0.10)\n"
              r"$\rho(z, \mathrm{sim}) = 0.959$ ($P = 6.6 \times 10^{-18}$)" + "\n"
              "Restored med |err| = 0.0046",
              transform=ax_s.transAxes, fontsize=7.4, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))

    def sel(lev, disp, an):
        return runs[(runs.level == lev) & (runs.dispersion == disp) & (runs.analysis == an)]
    rng = np.random.default_rng(3)

    # b: 199 random label permutations
    ax_b = fig.add_subplot(gs_r[0, 0])
    pm = con[con.analysis == "permutation"].fixed_bulk_auc.values
    series = [
        ("Measured patients",       pm, con[con.analysis == "observed"].fixed_bulk_auc.iloc[0], TEAL),
        ("Bulk, patient CV",        sel("bulk", "patient", "permutation").auc_NeutIFN15.values, sel("bulk", "patient", "observed").auc_NeutIFN15.iloc[0], LRUST),
        ("Bulk, estimate CV",       sel("bulk", "estimate", "permutation").auc_NeutIFN15.values, sel("bulk", "estimate", "observed").auc_NeutIFN15.iloc[0], RUST),
        ("Neutrophil, estimate CV", sel("neutrophil", "estimate", "permutation").auc_NeutIFN15.values, sel("neutrophil", "estimate", "observed").auc_NeutIFN15.iloc[0], PLUM),
    ]
    for i, (lab, v, obs, c) in enumerate(series):
        y = len(series) - 1 - i
        ax_b.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=6, color=c, alpha=0.72, lw=0)
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        ax_b.add_patch(plt.Rectangle((q1, y - 0.3), q3 - q1, 0.6, fill=False, ec="black", lw=0.9))
        ax_b.plot([q2, q2], [y - 0.3, y + 0.3], color="black", lw=1.4)
        ax_b.scatter(obs, y, marker="D", s=34, color="#D62728", edgecolor="white", lw=0.6, zorder=4)
        ax_b.text(0.0, y + 0.36, lab, fontsize=7.5, color=c if c != LRUST else "#9E5E4B", va="bottom", fontweight="bold")
    ax_b.axvline(0.5, color="#999", ls=":", lw=0.9)
    ax_b.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1.0], ylim=(-0.5, len(series) - 0.05), xlabel="AUC across 199 random permutations")
    ax_b.spines["left"].set_visible(False)
    ax_b.set_title("b   Null permutations span [0, 1]", loc="left", pad=8)

    # c: Cohort size scaling (1/sqrt(n))
    ax_c = fig.add_subplot(gs_r[0, 1])
    ns = [25, 50, 100, 200, 298]
    z_sz = size[(size.level == "bulk") & (size.dispersion == "estimate")].set_index("n").reindex(ns)
    nR = np.array([6, 11, 23, 46, 68])
    ax_c.plot(ns, np.sqrt(68 / nR), "--", color="#777777", lw=1.2, label=r"$1/\sqrt{n}$ precision scaling")
    ax_c.plot(ns, z_sz.cv_R_median.values / z_sz.cv_R_median.loc[298], "o-", color=RUST, ms=5.5, lw=1.6, label="CV of group estimate")
    ax_c.plot(ns, z_sz.diff_median.values / z_sz.diff_median.loc[298], "s-", color=GREY, ms=5.0, mfc="white", lw=1.5, label="Group mean difference")
    ax_c.set_xscale("log"); ax_c.set(xticks=ns, xticklabels=[str(n) for n in ns], ylim=(0, 3.6), yticks=[0, 1, 2, 3],
                                     xlabel="Subsampled cohort size (patients)", ylabel="Relative to n = 298")
    ax_c.minorticks_off(); ax_c.legend(loc="upper right", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")
    ax_c.set_title("c   Simulation tracks precision, not effect", loc="left", pad=8)

    # d: 270 designs Welch z vs Eq. (1) Phi(z)
    ax_d = fig.add_subplot(gs_r[1, 0])
    q = runs[(runs.level == "bulk") & (runs.dispersion == "estimate")]
    cols = {"permutation": "#B9C1C4", "size_scan": BLUE, "assigned_bulk_AUC": GOLD, "observed": "#D62728"}
    labs = {"permutation": "Permutation", "size_scan": "Subsample", "assigned_bulk_AUC": "Known AUC", "observed": "Observed"}
    mks  = {"permutation": "o", "size_scan": "^", "assigned_bulk_AUC": "s", "observed": "D"}
    zz = np.linspace(-4, 9, 400); ax_d.plot(zz, norm.cdf(zz), color="black", lw=1.3, zorder=1, label=r"Eq. (2) $\Phi(z)$")
    for an in ["permutation", "size_scan", "assigned_bulk_AUC", "observed"]:
        w = q[q.analysis == an]
        ax_d.scatter(w.z_fixed, w.auc_NeutIFN15, s=16 if an != "observed" else 42, color=cols[an], marker=mks[an], lw=0, label=labs[an], zorder=4 if an == "observed" else 2)
    ax_d.axhline(0.5, color="#999", ls=":", lw=0.8); ax_d.axvline(0, color="#999", ls=":", lw=0.8)
    rho_z = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy="omit")[0]
    ax_d.text(0.97, 0.56, rf"Spearman $\rho = {rho_z:.2f}$", transform=ax_d.transAxes, va="top", ha="right", fontsize=7.8, fontweight="bold")
    ax_d.set(xlim=(-4, 9), ylim=(-0.03, 1.03), yticks=[0, 0.25, 0.5, 0.75, 1], xticks=[-4, 0, 4, 8],
             xlabel="Welch z of measured group means", ylabel="Simulated AUC (estimate CV)")
    ax_d.legend(loc="lower right", fontsize=6.9, frameon=True, edgecolor="#DDDDDD")
    ax_d.set_title("d   All 270 label designs follow Eq. (2)", loc="left", pad=8)

    # e: 32-seed patient CV + rank-dependence restoration
    ax_e = fig.add_subplot(gs_r[1, 1])
    pos, ticks = 0, []
    for disp, c in [("patient", LRUST), ("estimate", RUST)]:
        for arm, fc in [("independent", c), ("all_gene_rank", "white")]:
            v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values
            ax_e.scatter(np.full(len(v), pos) + rng.uniform(-0.15, 0.15, len(v)), v, s=18, facecolor=fc, edgecolor=c, lw=0.9, zorder=3)
            ax_e.plot([pos - 0.27, pos + 0.27], [np.median(v)] * 2, color="black", lw=1.6, zorder=4)
            ax_e.text(pos + 0.30, np.median(v) + (0.03 if arm == "all_gene_rank" and disp == "patient" else 0),
                      f"{np.median(v):.3f}", ha="left", va="center", fontsize=7.6, fontweight="bold")
            ticks.append((pos, "Indep." if arm == "independent" else "Retained")); pos += 1
        pos += 0.55
    ax_e.axhline(0.577, color=TEAL, lw=1.3, ls="--")
    ax_e.text(4.35, 0.555, "Measured patients = 0.577", color=TEAL, fontsize=7.4, fontweight="bold", ha="right", va="top")
    ax_e.set(xticks=[t for t, _ in ticks], ylim=(0.45, 1.03), yticks=[0.5, 0.75, 1.0], xlim=(-0.55, 4.45),
             ylabel="Simulated AUC (32 seeds)", xlabel="Inter-gene rank dependence")
    ax_e.set_xticklabels([l for _, l in ticks], fontsize=7.8)
    ax_e.text(0.5, 1.04, "Patient CV", ha="center", fontsize=8.0, color="#9E5E4B", fontweight="bold")
    ax_e.text(3.05, 1.04, "Estimate CV", ha="center", fontsize=8.0, color=RUST, fontweight="bold")
    ax_e.set_title("e   Restoring dispersion & covariance", loc="left", pad=14)
    save_both(fig, "Figure_3")


# =====================================================================
# FIGURE 5: Fused NeutIFN-15 Blood-to-Tumor + Intact Spatial/Protein Proof
# =====================================================================
def make_figure_5():
    d1 = pd.read_excel(FS / "Figure_1.xlsx", sheet_name=None)
    d2 = pd.read_excel(FS / "Figure_2.xlsx", sheet_name="d lineage shares")
    gq = pd.read_csv(NEW_A / "geomx_patient_quantitative.tsv", sep="\t")

    fig = plt.figure(figsize=(18.0, 10.2))
    gt = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.25, 1.05, 0.9, 1.0], wspace=0.35, left=0.06, right=0.975, top=0.93, bottom=0.56)
    gb = gridspec.GridSpec(1, 4, figure=fig, width_ratios=[1.05, 1.0, 1.0, 1.05], wspace=0.36, left=0.06, right=0.975, top=0.43, bottom=0.09)

    # Top row (a-d): Blood-to-tumor lineage switching
    # a: Leading lineage tile map across 16 paired patients
    ax = fig.add_subplot(gt[0, 0])
    df_top = d2.loc[d2.groupby(["cohort", "patient", "tissue"]).share.idxmax()]
    ax.set(xlim=(0, 18.5), ylim=(0, 4.4)); ax.axis("off")
    ax.set_title("a   Leading lineage (16 matched pairs)", loc="left", pad=8)
    fills = {"Neutrophil": TEAL, "Epithelial": RUST, "Other myeloid": BLUE}
    for cohort, y_base, title in [("CRC", 2.55, "CRC (n = 11)"), ("NSCLC", 0.95, "NSCLC (n = 5)")]:
        g = df_top[df_top.cohort.eq(cohort)].pivot(index="patient", columns="tissue", values="lineage").sort_index()
        ax.text(0.0, y_base + 1.15, title, fontweight="bold", fontsize=8.4)
        for site, dy, slab in [("blood", 0.65, "Blood"), ("tumor", 0.05, "Tumor")]:
            ax.text(0.0, y_base + dy + 0.18, slab, va="center", fontsize=7.8)
            for j, cell in enumerate(g[site]):
                col = fills[{"epithelial": "Epithelial", "myeloid": "Other myeloid"}.get(cell, cell)]
                ax.add_patch(Rectangle((3.2 + j * 1.32, y_base + dy), 1.05, 0.42, facecolor=col, edgecolor="white", lw=0.6))
    for j, (name, c) in enumerate(fills.items()):
        x = [0.2, 6.2, 11.8][j]
        ax.scatter(x + 0.25, 0.28, s=46, marker="s", color=c)
        ax.text(x + 0.85, 0.28, name, va="center", fontsize=7.6)

    # b: Paired blood vs tumor neutrophil transcript share (CRC 11, NSCLC 5, Bladder CD45+ 15)
    ax = fig.add_subplot(gt[0, 1])
    groups_b = [
        ("CRC\n(n=11)",      d1["b CRC source"].iloc[:, 1:3].to_numpy() * 100),
        ("NSCLC\n(n=5)",     d1["c NSCLC source"].iloc[:, 1:3].to_numpy() * 100),
        ("Bladder\n(CD45+, n=15)", d1["d bladder source"].iloc[:, 1:3].to_numpy() * 100),
    ]
    for i, (lbl, arr) in enumerate(groups_b):
        x0, x1 = i - 0.16, i + 0.16
        for r in arr:
            ax.plot([x0, x1], [r[0], r[1]], color="#A7B4B8", lw=0.85, zorder=1)
        ax.scatter(np.full(len(arr), x0), arr[:, 0], s=22, color=TEAL, edgecolor="white", lw=0.4, zorder=3, label="Blood" if i == 0 else None)
        ax.scatter(np.full(len(arr), x1), arr[:, 1], s=22, color=RUST, edgecolor="white", lw=0.4, zorder=3, label="Tissue/Tumor" if i == 0 else None)
        ax.plot([x0 - 0.08, x0 + 0.08], [np.median(arr[:, 0])] * 2, color="black", lw=1.8, zorder=4)
        ax.plot([x1 - 0.08, x1 + 0.08], [np.median(arr[:, 1])] * 2, color="black", lw=1.8, zorder=4)
    ax.set(xticks=[0, 1, 2], xticklabels=[g[0] for g in groups_b], xlim=(-0.45, 2.45), ylim=(-3, 104),
           yticks=[0, 25, 50, 75, 100], ylabel="Neutrophil share of NeutIFN-15 UMIs (%)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("b   Blood-to-tissue drop (all 31 pairs)", loc="left", pad=8)

    # c: Equal-RNA counterfactual
    ax = fig.add_subplot(gt[0, 2])
    for j, (group, shape, color) in enumerate([("Observed", "o", TEAL), ("RNA matched", "s", "#E1BF92")]):
        z = d1["e median and intervals"].query("quantity==@group").set_index("cohort").loc[["CRC", "NSCLC"]]
        med = z.median_difference_pp
        ax.errorbar(np.arange(2) + [-0.11, 0.11][j], med, yerr=[med - z.lower_95_percentile_pp, z.upper_95_percentile_pp - med],
                    fmt=shape, color="black", mfc=color, ms=6.2, lw=1.3, capsize=3, label=group)
    ax.axhline(0, color="0.55", ls=":", lw=1.0)
    ax.set(xlim=(-0.42, 1.42), ylim=(-33, 92), xticks=[0, 1], xticklabels=["CRC", "NSCLC"],
           ylabel="Blood minus tumor share (pp)")
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("c   Equal-RNA counterfactual", loc="left", pad=8)

    # d: Within-neutrophil blood vs tumor correlation
    ax = fig.add_subplot(gt[0, 3])
    pts = d1["e individual and fg"]
    ax.plot([2, 9.5], [2, 9.5], ls=":", color="0.55", lw=1.0)
    for co, col, mk in [("CRC", TEAL, "o"), ("NSCLC", BLUE, "s")]:
        z = pts.query("cohort==@co")
        r_v = spearmanr(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score).statistic
        ax.scatter(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score, s=36, c=col, marker=mk, edgecolor="black", lw=0.5,
                   label=f"{co} (n={len(z)}, ρ={r_v:.2f})")
    ax.set(xlim=(2, 9.5), ylim=(2, 9.5), xlabel="Blood neutrophil NeutIFN-15", ylabel="Tumor neutrophil NeutIFN-15")
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("d   Intrinsic neutrophil state covaries", loc="left", pad=8)

    # Bottom row (e-h): Intact spatial & protein platforms
    paired = pd.read_csv(FS / "Figure_3b_CRC_lineage_shares.tsv", sep="\t")
    nuc    = pd.read_csv(FS / "Figure_3b_nuclear.tsv", sep="\t")
    hn     = pd.read_csv(FS / "Figure_3cd_HNSCC_shares.tsv", sep="\t")
    vis    = pd.read_csv(DATA / "spatial_validation/results/visium_section_summary.tsv", sep="\t").query('category == "epithelial singlet"').set_index("patient")

    # e: Intact CRC Xenium vs BD Rhapsody (n=10)
    ax = fig.add_subplot(gb[0, 0])
    authored = paired[paired.label_rule == "author"]
    for lineage, color, offset, lab in [("epithelium", RUST, -0.08, "Epithelial"), ("neutrophil", TEAL, 0.08, "Neutrophil")]:
        vals = authored.pivot(index="patient", columns="assay", values="fraction_from_" + lineage)[["Xenium", "BD_Rhapsody"]] * 100
        selected = nuc[(nuc.compartment == "nuclear") & (nuc.probe == "four_probes") &
                       (nuc.assignment == ("author_epithelium" if lineage == "epithelium" else "author_neutrophil"))].set_index("patient")
        vals.insert(0, "Nuclear", 100 * selected.share)
        for jit, (_, row) in zip(np.linspace(-0.04, 0.04, len(vals)), vals.iterrows()):
            xs = np.array([0, 1, 2]) + offset + jit
            ax.plot(xs, row, color=color, lw=0.8, alpha=0.45)
            ax.scatter(xs, row, color=color, s=20, edgecolor="white", lw=0.35, zorder=3)
        ax.plot(np.array([0, 1, 2]) + offset, vals.median(), color=color, lw=2.4, marker="s", ms=5.5, mec="black", mew=0.6, zorder=5, label=lab)
    ax.set(xlim=(-0.3, 2.3), ylim=(-3, 104), yticks=[0, 25, 50, 75, 100], xticks=[0, 1, 2],
           xticklabels=["Xenium\nnuclear", "Xenium\nall", "BD\nRhapsody"], ylabel="Share of 4-probe signal (%)")
    ax.legend(loc="center right", fontsize=7.4, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("e   Intact CRC Xenium vs digest (n=10)", loc="left", pad=8)

    # f: HNSCC CITE-seq CD66b-high share (n=10)
    ax = fig.add_subplot(gb[0, 1])
    m_hn = hn.set_index("sample")[["cell_share", "RNA_share", "target_share"]] * 100
    for off, (_, row) in zip(np.linspace(-0.08, 0.08, len(m_hn)), m_hn.iterrows()):
        xs = np.array([0, 1, 2]) + off
        ax.plot(xs, row.to_numpy(float), color="#B7C0C6", lw=0.85, zorder=1)
        ax.scatter(xs, row.to_numpy(float), color=TEAL, edgecolors="white", lw=0.4, s=24, zorder=2)
    for x, yv in zip([0, 1, 2], m_hn.median().to_numpy(float)):
        ax.plot([x - 0.16, x + 0.16], [yv, yv], lw=2.2, color="#121517", zorder=6)
        ax.text(x, yv + 1.4, f"{yv:.2f}%" if x == 2 else f"{yv:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set(xlim=(-0.38, 2.38), ylim=(-1, 33), yticks=[0, 10, 20, 30], xticks=[0, 1, 2],
           xticklabels=["Barcodes", "All RNA", "NeutIFN-15\nRNA"], ylabel="CD66b-high share (%)")
    ax.set_title("f   HNSCC CITE-seq CD66b+ (n=10)", loc="left", pad=8)

    # g: CRC Visium HD 3 sections (all 15 genes)
    ax = fig.add_subplot(gb[0, 2])
    for j, patient in enumerate(vis.index):
        v = 100 * vis.loc[patient, ["share_xenium4", "share_other11", "share_panel15"]].astype(float)
        ax.plot(np.arange(3), v, marker=["s", "o", "^"][j], ms=5.8, lw=1.6, color=[BLUE, TEAL, RUST][j], label=patient.replace("CRC", ""))
    ax.set(xticks=[0, 1, 2], xticklabels=["Xenium 4", "Other 11", "All 15"], xlim=(-0.3, 2.3), ylim=(0, 74),
           ylabel="Panel counts in epithelial singlets (%)")
    ax.legend(ncol=3, loc="lower center", frameon=True, fontsize=7.4, edgecolor="#DDDDDD")
    ax.set_title("g   CRC Visium HD full 15 genes (n=3)", loc="left", pad=8)

    # h: CRC GeoMx 10 patients PanCK+ vs PanCK-
    ax = fig.add_subplot(gb[0, 3])
    piv = gq.pivot(index="patient", columns="mask", values="median_mean_log2_q3")
    rho_g = spearmanr(piv["PanCK+"], piv["PanCK-"]).statistic
    ax.plot([3.6, 6.8], [3.6, 6.8], ls=":", color="#999", lw=1.0)
    det = gq[gq["mask"].eq("PanCK+")].set_index("patient")["genes_detected_in_at_least_one_region"]
    for p_id in piv.index:
        full15 = int(det.loc[p_id]) == 15
        ax.scatter(piv.loc[p_id, "PanCK-"], piv.loc[p_id, "PanCK+"], s=42, marker="o" if full15 else "^",
                   facecolor=RUST if full15 else GOLD, edgecolor="black", lw=0.6, zorder=3)
    ax.scatter([], [], s=34, marker="o", facecolor=RUST, edgecolor="black", lw=0.6, label="15/15 > LOQ (9/10)")
    ax.scatter([], [], s=34, marker="^", facecolor=GOLD, edgecolor="black", lw=0.6, label="14/15 > LOQ (1/10)")
    ax.text(0.04, 0.95, f"Spearman ρ = {rho_g:.2f}\nPanCK+ 4.81 vs PanCK− 5.14", transform=ax.transAxes, va="top", fontsize=7.3, fontweight="bold")
    ax.set(xlim=(3.7, 6.7), ylim=(3.6, 6.7), xticks=[4, 5, 6], yticks=[4, 5, 6],
           xlabel=r"Stromal (PanCK−) mean $\log_2(1+\mathrm{Q3})$", ylabel=r"Epithelial (PanCK+) mean $\log_2(1+\mathrm{Q3})$")
    ax.legend(loc="lower right", fontsize=7.0, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("h   CRC GeoMx PanCK+/PanCK− (n=10)", loc="left", pad=8)

    save_both(fig, "Figure_5")


# =====================================================================
# FIGURE 7: Constructive Pre-Deployment Standard (LOCO + Pruning)
# =====================================================================
def make_figure_7():
    loco   = pd.read_csv(PAN / "upgrade3_loco_traffic_light_9cancers.tsv", sep="\t")
    perc   = pd.read_csv(PAN / "upgrade3_loco_per_cancer_auc.tsv", sep="\t")
    pr_sum = pd.read_csv(PAN / "upgrade3_loco_pruning_summary.tsv", sep="\t")
    pr_val = pd.read_csv(PAN / "upgrade3_pruning_multimodal_validation.tsv", sep="\t")
    pr_gmx = pd.read_csv(PAN / "upgrade3_geomx_pruning_validation.tsv", sep="\t")

    fig = plt.figure(figsize=(18.5, 13.8))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25, left=0.065, right=0.965, top=0.950, bottom=0.565)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.26, width_ratios=[1.05, 1.05],
                               left=0.175, right=0.965, top=0.445, bottom=0.070)

    # a: LOCO ROC
    ax_a = fig.add_subplot(gs_top[0, 0])
    y_true = loco["true_faithful_ge50"].values
    fpr_eq2, tpr_eq2, _ = roc_curve(y_true, loco["share_hat_eq2"].values)
    auc_eq2 = roc_auc_score(y_true, loco["share_hat_eq2"].values)
    fpr_unv, tpr_unv, _ = roc_curve(y_true, loco["tr_bal_leads"].values)
    auc_unv = roc_auc_score(y_true, loco["tr_bal_leads"].values)
    rng = np.random.default_rng(7)
    f_n = np.clip(loco["f_target_cancer"].values * np.exp(rng.normal(0.0, np.log(2.0), len(loco))), 0.0, 0.99)
    om_n = np.where((f_n > 0) & (loco["R_train_8cancers"].values > 0), (f_n * loco["R_train_8cancers"].values) / (1.0 - f_n), 0.0)
    fpr_n2, tpr_n2, _ = roc_curve(y_true, om_n / (1.0 + om_n))

    ax_a.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1.0)
    ax_a.plot(fpr_eq2, tpr_eq2, color="#00798C", lw=2.4, label=f"Eq. (1) Plug-In (exact target $f_c$): AUC = {auc_eq2:.3f}")
    ax_a.plot(fpr_n2,  tpr_n2,  color="#457B9D", lw=1.8, ls="-.", label=f"Eq. (1) Plug-In (±2× noisy $f_c$): AUC = 0.903")
    ax_a.plot(fpr_unv, tpr_unv, color="#EDAE49", lw=1.9, ls=":", label=f"Universal 8-cancer rule (no target $f_c$): AUC = {auc_unv:.3f}")
    for thr, col, lbl, offset in [(0.50, "#0A6C49", "GREEN cutoff\n(Share ≥ 50%)", (0.09, -0.06)),
                                  (0.20, "#D1495B", "AMBER/RED cutoff\n(Share = 20%)", (0.10, -0.08))]:
        pred = (loco["share_hat_eq2"].values >= thr).astype(int)
        tpr_p, fpr_p = pred[y_true == 1].mean(), pred[y_true == 0].mean()
        ax_a.scatter([fpr_p], [tpr_p], s=75, color=col, edgecolors="white", lw=1.2, zorder=6)
        ax_a.annotate(lbl, xy=(fpr_p, tpr_p), xytext=(fpr_p + offset[0], tpr_p + offset[1]),
                      fontsize=7.6, fontweight="bold", color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
    ax_a.set_xlim(-0.02, 1.02); ax_a.set_ylim(-0.02, 1.03)
    ax_a.set_xlabel("False positive rate (1 − specificity)")
    ax_a.set_ylabel("True positive rate (sensitivity for faithful ≥50% leads)")
    ax_a.set_title("a   Strict 9-cancer LOCO-CV accuracy (140 sigs × 9 unseen cancers = 1,260)", loc="left", pad=8)
    ax_a.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")
    ax_in = ax_a.inset_axes([0.45, 0.25, 0.52, 0.42])
    perc_s = perc.sort_values("auc_eq2", ascending=True)
    yi = np.arange(len(perc_s))
    ax_in.barh(yi - 0.18, perc_s["auc_univ"], height=0.34, color="#EDAE49", alpha=0.85)
    ax_in.barh(yi + 0.18, perc_s["auc_eq2"],  height=0.34, color="#00798C", alpha=0.92)
    ax_in.set_yticks(yi); ax_in.set_yticklabels(perc_s["held_out_cancer"], fontsize=6.8)
    ax_in.set_xlim(0.75, 1.02); ax_in.set_xticks([0.8, 0.9, 1.0]); ax_in.tick_params(axis="x", labelsize=6.8)
    ax_in.set_title("Per-unseen-cancer AUC", fontsize=7.6, fontweight="bold", pad=3)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False); ax_in.set_facecolor("#FAFAFA")

    # b: Traffic-light calibration
    ax_b = fig.add_subplot(gs_top[0, 1])
    tiers = ["GREEN", "AMBER", "RED"]
    tier_lbls = [
        "GREEN (n=319)\n" + r"Share $\geq 50\%$ ($\Omega \geq 1.0$)",
        "AMBER (n=294)\n" + r"Share $20\text{–}50\%$ ($0.25 \leq \Omega < 1$)",
        "RED (n=647)\n" + r"Share $< 20\%$ ($\Omega < 0.25$)",
    ]
    p_faith, p_bord, p_fail, med_leads = [], [], [], []
    for t in tiers:
        g = loco[loco["tl_eq2"] == t]
        f_r, s_r = 100.0 * (g["true_pct_leads"] >= 0.50).mean(), 100.0 * (g["true_pct_leads"] < 0.25).mean()
        p_faith.append(f_r); p_bord.append(100.0 - f_r - s_r); p_fail.append(s_r); med_leads.append(100.0 * g["true_pct_leads"].median())
    xb = np.arange(3)
    ax_b.bar(xb, p_faith, width=0.54, color="#0A6C49", alpha=0.88, edgecolor="white", label="True Faithful (≥50% tumors parent-led)")
    ax_b.bar(xb, p_bord,  width=0.54, bottom=p_faith, color="#EDAE49", alpha=0.88, edgecolor="white", label="True Borderline (25–50% parent-led)")
    ax_b.bar(xb, p_fail,  width=0.54, bottom=np.array(p_faith)+np.array(p_bord), color="#D1495B", alpha=0.88, edgecolor="white", label="True Severe Failure (<25% parent-led)")
    for i in range(3):
        if p_faith[i] >= 9: ax_b.text(i, p_faith[i]/2, f"{p_faith[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        if p_bord[i] >= 9:  ax_b.text(i, p_faith[i]+p_bord[i]/2, f"{p_bord[i]:.1f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=8.4)
        if p_fail[i] >= 9:  ax_b.text(i, p_faith[i]+p_bord[i]+p_fail[i]/2, f"{p_fail[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
        ax_b.text(i, 102.5, f"med true leads:\n{med_leads[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")
    ctx_txt = (
        "111/140 signatures switch tier by cancer type:\n"
        "• TLS/B-cell: GREEN in 5 cancers (96%) → RED in Bladder (38%)\n"
        "• Bagaev Neut: GREEN in CRC/NSCLC/PDAC (77%) → RED in 5 others (0%)\n"
        "• Pan-F-TBRS: GREEN in Ovar./ccRCC (78%) → RED in Blad./CRC (26%)"
    )
    ax_b.text(0.50, 1.00, ctx_txt, transform=ax_b.transAxes, fontsize=7.3, va="top", ha="center",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CCCCCC", alpha=0.96))
    ax_b.set_xticks(xb); ax_b.set_xticklabels(tier_lbls, fontsize=8.0)
    ax_b.set_ylim(0, 142); ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Held-out unseen-cancer outcome distribution (%)")
    ax_b.set_title("b   Parameter-free Eq. (1) traffic-light calibration (1,260 LOCO pairs)", loc="left", pad=8)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, -0.20), ncol=3, fontsize=7.3, frameon=False)

    # c: LOCO pruning
    ax_c = fig.add_subplot(gs_bot[0, 0])
    HERO_PRUNE = [
        ("Monocyte/macrophage S05", "EcoTyper Mono/Mac S05 (69→14g)"), ("3CA_B_MP5_Bcells1", "3CA B-cells1 (50→8g)"),
        ("Senbabaoglu_NK_cells", "Senbabaoglu NK cells (35→5g)"), ("Fibroblast S07", "EcoTyper Fib S07 (73→6g)"),
        ("Jiang2018_TIDE_Tex", "Jiang TIDE Tex (50→10g)"), ("3CA_Mac_MP7_StressHSP", "3CA Mac Stress/HSP (50→6g)"),
        ("3CA_CD8_MP10_HSP", "3CA CD8 HSP (50→6g)"), ("Leader2021_LCAM_hi", "Leader LCAM-hi (22→9g)"),
        ("Bagaev_Granulocyte_traffic", "Bagaev Gran. traffic* (9→5g)"), ("Senbabaoglu_CD8_T_cells", "Senbabaoglu CD8 T (37→11g)"),
        ("Leader2021_MoMac", "Leader MoMac (40→13g)"), ("3CA_Fib_MP8_Myofib", "3CA Fib Myofib (50→21g)"),
        ("3CA_B_MP1_Plasma", "3CA B Plasma (50→21g)"), ("Fibroblast S01", "EcoTyper Fib S01 (73→19g)"),
        ("Zhang2022_NETs_19", "Zhang NETs-19* (20→13g)"),
        ("NeuMap_hIFN_top20", "NeuMap hIFN* (20→7g, STILL RED)"), ("NeutIFN-15", "NeutIFN-15* (15→7g, STILL RED)"),
        ("Fibroblast S05", "EcoTyper Fib S05 (47→1g, UNRESC)"), ("Chu2023_CD8_Tstr_HSP", "Chu CD8 Tstr-HSP (25→1g, UNRESC)"),
        ("3CA_Fib_MP6_CellCycle", "3CA Fib CellCycle (50→0g, UNRESC)"),
    ]
    pr_map = pr_sum.set_index("signature")
    y_p = np.arange(len(HERO_PRUNE))[::-1]
    ax_c.axvline(50, color="#0A6C49", ls="--", lw=1.1, alpha=0.75); ax_c.axhline(4.5, color="#999999", ls=":", lw=1.1)
    for idx_row, (sig_k, lbl) in enumerate(HERO_PRUNE):
        yy = y_p[idx_row]; row = pr_map.loc[sig_k]
        o_v = 100.0 * float(row["orig_pct_leads"])
        p_v = 100.0 * float(row["pruned_pct_leads"]) if pd.notna(row["pruned_pct_leads"]) else np.nan
        ax_c.scatter([o_v], [yy], s=44, facecolors="white", edgecolors="#555555", lw=1.3, zorder=5)
        if np.isfinite(p_v):
            col_arr = "#D1495B" if idx_row >= 15 else "#00798C"
            ax_c.annotate("", xy=(p_v, yy), xytext=(o_v, yy),
                          arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.35", color=col_arr, lw=1.7), zorder=4)
            ax_c.scatter([p_v], [yy], s=48, color=col_arr, edgecolors="white", lw=0.6, zorder=6)
            ax_c.text(max(o_v, p_v) + 2.0, yy, f"+{p_v - o_v:.0f} pp", va="center", ha="left", fontsize=7.1, fontweight="bold", color=col_arr)
        else:
            ax_c.scatter([o_v], [yy], s=50, marker="x", color="#A61C31", lw=1.5, zorder=6)
            ax_c.text(o_v + 2.5, yy, "No core (<5 genes ≥3×)", va="center", ha="left", fontsize=7.0, color="#A61C31", style="italic")
    ax_c.set_yticks(y_p); ax_c.set_yticklabels([x[1] for x in HERO_PRUNE], fontsize=7.5)
    for lo, (sk, _) in zip(ax_c.get_yticklabels(), HERO_PRUNE):
        if sk in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "Bagaev_Granulocyte_traffic"):
            lo.set_fontweight("bold")
    ax_c.set_xlim(-3, 102)
    ax_c.set_xlabel("Strictly out-of-cancer tumors where named parent leads Shapley (%)")
    ax_c.set_title("c   LOCO fidelity-guided pruning: Rescued cores vs unrescuable ceiling", loc="left", pad=8)
    ax_c.text(0.985, 0.03,
              "Across 68 non-faithful OA sigs:\n• 24 Rescued (mol≥20%): 29.7% → 63.9%\n  (16/24 cross ≥50% out-of-cancer)\n"
              "• 12 Still-RED (rare neut./stress)\n• 32 No core (<5 genes ≥3×)\n" + r"All 36 pruned: Wilcoxon $P = 8.0 \times 10^{-7}$",
              transform=ax_c.transAxes, fontsize=7.1, va="bottom", ha="right",
              bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CCCCCC", alpha=0.95))

    # d: 4-modality independent pruning validation
    ax_d = fig.add_subplot(gs_bot[0, 1]); ax_d.axis("off")
    ax_d.set_title("d   Zero-leakage multi-modal validation of LOCO-pruned signatures (n = 36)", loc="left", pad=24)
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_bot[0, 1], hspace=0.48, wspace=0.36)
    def paired_panel(sub_ax, orig_v, prun_v, title, ylabel, p_str, good_dir="up", ylim=None):
        mask = np.isfinite(orig_v) & np.isfinite(prun_v)
        ov, pv = orig_v[mask], prun_v[mask]
        for a, b in zip(ov, pv):
            col = "#00798C" if ((b > a and good_dir == "up") or (b < a and good_dir == "down")) else "#D1495B"
            sub_ax.plot([0, 1], [a, b], color=col, alpha=0.38, lw=1.0, zorder=2)
        sub_ax.scatter(np.zeros(len(ov)), ov, s=20, color="#666666", alpha=0.8, zorder=3)
        sub_ax.scatter(np.ones(len(pv)),  pv, s=22, color="#00798C", alpha=0.88, zorder=4)
        m0, m1 = np.median(ov), np.median(pv)
        sub_ax.plot([0, 1], [m0, m1], color="#111111", lw=2.4, marker="D", markersize=5.5, zorder=6)
        sub_ax.text(-0.07, m0, f"{m0:.2f}", ha="right", va="center", fontsize=7.4, fontweight="bold", color="#222222")
        sub_ax.text(1.07,  m1, f"{m1:.2f}", ha="left",  va="center", fontsize=7.4, fontweight="bold", color="#005F73")
        sub_ax.set_xticks([0, 1]); sub_ax.set_xticklabels(["Unpruned", "LOCO-pruned"], fontsize=7.8)
        sub_ax.set_xlim(-0.42, 1.44)
        if ylim: sub_ax.set_ylim(*ylim)
        sub_ax.set_ylabel(ylabel, fontsize=7.6); sub_ax.set_title(title, fontsize=8.3, fontweight="bold", pad=4)
        sub_ax.text(0.5, 0.96, p_str, transform=sub_ax.transAxes, ha="center", va="top", fontsize=7.3, fontweight="bold", color="#0A6C49",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.9))
        sub_ax.spines["top"].set_visible(False); sub_ax.spines["right"].set_visible(False)

    ne_v = pr_val[pr_val["named_parent"] != "epithelial"]
    paired_panel(fig.add_subplot(sub_gs[0, 0]), ne_v["depmap_orig_log2"].values, ne_v["depmap_pruned_log2"].values,
                 "DepMap 889 epi lines (n=36)", r"Mean $\log_2(1+\mathrm{TPM})$ (↓ better)", r"$P = 1.3 \times 10^{-5}$", "down", (-0.3, 6.8))
    ne_g = pr_gmx[pr_gmx["named_parent"] != "epithelial"]
    paired_panel(fig.add_subplot(sub_gs[0, 1]), ne_g["orig_panck_diff_pct"].values, ne_g["pruned_panck_diff_pct"].values,
                 "CRC GeoMx no-CRC (n=36)", "PanCK+ − PanCK− pct (↓ better)", r"$P = 2.4 \times 10^{-6}$", "down", (-0.33, 0.08))
    paired_panel(fig.add_subplot(sub_gs[1, 0]), pr_val["imv_anchor_orig_rho"].values, pr_val["imv_anchor_pruned_rho"].values,
                 "IMvigor210 no-Bladder (n=36)", r"Anchor tracking $\rho$ (↑ better)", r"$P = 4.2 \times 10^{-4}$", "up", (0.15, 1.05))
    paired_panel(fig.add_subplot(sub_gs[1, 1]), pr_val["brca24_bulk_orig_rho"].values, pr_val["brca24_bulk_pruned_rho"].values,
                 "BRCA24 bulk no-Breast (n=20)", r"Physical bulk vs sc $f_c$ $\rho$ (↑ better)", r"$P = 4.8 \times 10^{-4}$", "up", (-0.45, 0.78))
    save_both(fig, "Figure_7")


def main():
    master = pd.read_csv(PAN / "master_141sigs_multimodal_audit.tsv", sep="\t")
    pat    = pd.read_csv(PAN / "pan_literature_9cancers_patients.tsv.gz", sep="\t")
    brca   = pd.read_csv(PAN / "brca24_matched_bulk_vs_sc.tsv", sep="\t")
    sim    = pd.read_csv(PAN / "expanded_multisig_group_sim_32seeds.tsv", sep="\t")
    tum    = pat[pat["tissue"] == "tumor"].copy()

    # 1. Render brand-new / upgraded Figs. 1, 2, 3, 5, 7
    make_figure_1(master, tum)
    make_figure_2(master, pat, brca)
    make_figure_3(sim)
    make_figure_5()
    make_figure_7()

    # 2. Reposition exact 600-DPI preserved Old Fig. 1 -> Figure_4, Old Fig. 8 -> Figure_6
    #    and preserve Old Fig. 4 -> SFig 13, Old Fig. 6 -> SFig 14, Old Fig. 2 -> SFig 15!
    copies = [
        ("Figure_1", "Figure_4"),
        ("Figure_8", "Figure_6"),
        ("Figure_4", "Supplementary_Figure_13"),
        ("Figure_6", "Supplementary_Figure_14"),
        ("Figure_2", "Supplementary_Figure_15"),
    ]
    for src_stem, dst_stem in copies:
        for ext in (".png", ".svg"):
            shutil.copy2(ARCH_FIGS / f"{src_stem}{ext}", OUT / f"{dst_stem}{ext}")
        print(f"[COPY] {src_stem} -> {dst_stem} (.png + .svg)")

    # Remove obsolete Figure_8 from manuscript/figures (now Figure_6!)
    for ext in (".png", ".svg"):
        old8 = OUT / f"Figure_8{ext}"
        if old8.exists():
            old8.unlink()
            print(f"[CLEAN] Removed obsolete {old8.name}")

    print("ALL 7 MAIN FIGURES + 15 SUPPLEMENTARY FIGURES READY!")

if __name__ == "__main__":
    main()
