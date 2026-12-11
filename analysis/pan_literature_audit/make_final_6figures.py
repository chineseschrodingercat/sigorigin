"""
Generate the final unified wide-screen 6-Figure Suite (Figure_1..6.{png,svg})
for Nature Communications submission, incorporating all editorial computational
upgrades (cross-patient variance bridge, zero-scRNA Bulk-NNLS LOCO, state-preserving
vs lineage-abundance pruning stratification, exact BRCA24 X-Y match, uniform neutral
NeutIFN-15 styling, carcinoma vs non-epithelial separation, and fused NeutIFN-15
clinical + blood-tumor + spatial case study).

Reads exclusively from official data/ directories and writes to manuscript/figures/.
Removes obsolete Figure_7.{png,svg} while preserving Supplementary_Figure_1..15.{png,svg}.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon
from scipy.stats import spearmanr, norm
from sklearn.metrics import roc_curve, roc_auc_score

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
def _pick_dir(*cands):
    for c in cands:
        if c.exists():
            return c
    return cands[0]
PAN  = _pick_dir(DATA / "pan_literature_audit" / "results", DATA / "pan_literature_audit", Path(__file__).resolve().parent / "reference_tables")
FS   = _pick_dir(DATA / "figure_source", DATA)
NEW_A = _pick_dir(DATA / "clinical_pancohort_benchmark", DATA / "clinical_pancohort_benchmark")
P2   = _pick_dir(DATA / "fibroblast_s05_validation", DATA / "fibroblast_s05_validation")
OUT  = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

fam = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [fam, "DejaVu Sans", "Arial"],
    "font.size": 8.9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

# Unified Nature Communications house palette
TEAL  = "#00798C"
GREEN = "#0A6C49"
RUST  = "#D1495B"
LRUST = "#E5989B"
BLUE  = "#30638E"
SBLUE = "#457B9D"
GOLD  = "#EDAE49"
AMBER = "#D97706"
PLUM  = "#7B5EA7"
GREY  = "#6C757D"
DARK  = "#1E252B"

DT_COLORS = {
    "Lineage_identity":              TEAL,
    "Within_lineage_shared_pathway": RUST,
    "EcoTyper_state":                GOLD,
    "Within_lineage_state_other":    "#5C6B73",
    "Composite_clinical":            PLUM,
}
DT_LABELS = {
    "Lineage_identity":              "Lineage identity (n=60)",
    "Within_lineage_shared_pathway": "Within-lineage shared pathway (n=43)",
    "EcoTyper_state":                "EcoTyper state member list (n=17)",
    "Within_lineage_state_other":    "Within-lineage state (other, n=15)",
    "Composite_clinical":            "Composite clinical (n=5)",
}
LIN_COLORS = {
    "Neutrophil": TEAL,
    "myeloid":    GOLD,
    "epithelial": RUST,
    "T_NK":       BLUE,
    "B":          PLUM,
    "stroma":     "#66A182",
    "other":      "#B8C0C8",
}


def to_pct(arr):
    """Safely convert [0,1] proportion or [0,100] percentage array to [0,100]."""
    a = np.asarray(arr, dtype=float)
    fin = a[np.isfinite(a)]
    return a * 100.0 if (len(fin) > 0 and np.nanmax(fin) <= 1.5) else a


def fmt_p(p):
    """Format P-value cleanly in matplotlib math notation."""
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"{mant:.1f} \times 10^{{{exp}}}"
    return f"{p:.3f}"


def save_both(fig, stem, dpi=300):
    fig.savefig(OUT / f"{stem}.png", dpi=dpi)
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.png and {stem}.svg", flush=True)


# =====================================================================
# FIGURE 1: Conceptual Schematic + Abundance-Specificity Landscape +
#           Design-Class Divide (with Cross-Patient Variance) +
#           Neutrophil Field Audit + 3-Modality Confirmation
# =====================================================================
def make_figure_1(master, tum, bridge):
    fig = plt.figure(figsize=(18.4, 16.0))
    gs_sch = gridspec.GridSpec(1, 1, figure=fig, left=0.025, right=0.975, top=0.985, bottom=0.835)
    gs_mid = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25, left=0.068, right=0.970, top=0.790, bottom=0.465)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.27, width_ratios=[1.05, 1.05],
                               left=0.175, right=0.955, top=0.385, bottom=0.068)

    # ---- a: Conceptual overview schematic ----
    ax_s = fig.add_subplot(gs_sch[0, 0])
    ax_s.set_xlim(0, 100); ax_s.set_ylim(0, 26); ax_s.axis("off")
    ax_s.text(0.0, 24.8, "a   How single-cell gene signatures lose cellular specificity in bulk tumors and the sigorigin audit",
              fontsize=10.5, fontweight="bold", color=DARK, va="top", ha="left")

    def sbox(x, y, w, h, title, body, fc, ec, tc=DARK, title_c=None):
        ax_s.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                      facecolor=fc, edgecolor=ec, lw=1.2))
        ax_s.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=8.8,
                  fontweight="bold", color=title_c or tc)
        ax_s.text(x + w / 2, y + h / 2 - 1.5, body, ha="center", va="center", fontsize=7.8,
                  color=tc, linespacing=1.28)

    def sarr(x0, y0, x1, y1, col="#4A5568"):
        ax_s.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                       mutation_scale=11, lw=1.4, color=col, shrinkA=0, shrinkB=0))

    # Block 1: Two classes of scRNA-derived signatures
    sbox(0.5, 11.4, 23.0, 9.6,
         "Lineage-identity signature",
         "Defined across all tumor lineages\n"
         r"High specificity: $R_c \gg 10\times$ (e.g. CD3D, MS4A1)" + "\n"
         "Retains parent provenance in bulk",
         "#EBF8FA", TEAL, title_c=TEAL)
    sbox(0.5, 0.8, 23.0, 9.6,
         "Within-lineage shared-pathway state",
         "Defined inside one sorted/clustered lineage\n"
         r"Shared IFN, stress/HSP or cycle genes: $R_c \approx 1\text{–}3\times$" + "\n"
         "Vulnerable to abundant background cells",
         "#FDF2F4", RUST, title_c=RUST)

    sarr(24.0, 16.2, 27.6, 14.5, TEAL)
    sarr(24.0, 5.6,  27.6, 8.2,  RUST)

    # Block 2: Whole-tumor bulk mixture identity
    sbox(28.0, 1.8, 28.0, 18.6,
         "Whole-tumor bulk mixture (Eq. 1)",
         r"Named-parent molecular share:  $S_c = \frac{\Omega_c}{1+\Omega_c}$,  $\Omega_c = \frac{f_c}{1-f_c} R_c$" + "\n\n"
         r"• Rare lineage (small $f_c$) + shared genes (low $R_c$)" + "\n"
         r"  → abundant epithelium / myeloid / stroma dominate ($\Omega_c \ll 1$)" + "\n"
         "• Cross-patient variance shifts to non-parent lineages\n"
         "  (90.2% parent var. for identity vs 28.8% for shared pathway)",
         "#F8FAFC", "#475569", title_c=DARK)

    sarr(56.5, 11.2, 60.0, 11.2, DARK)

    # Block 3: sigorigin pre-deployment audit
    sbox(60.5, 11.4, 39.0, 9.6,
         "Primary gate · Cellular provenance (sigorigin)",
         r"Input: gene list + target $f_c$ (scRNA or zero-scRNA bulk median-ratio / NNLS $\hat{f}_c$)" + "\n"
         "→ GREEN (≥50%, PPV 95.0%) · AMBER (20–50%) · RED (<20%, 87.4% <50% leads)\n"
         "→ Fold-specific pruning screen + BayesPrism deconvolution recovery guide",
         "#EEF7F3", GREEN, title_c=GREEN)
    sbox(60.5, 0.8, 39.0, 9.6,
         "Companion gate · Clinical evaluation unit (Eq. 2)",
         "Checks whether biomarker ROC/AUC is evaluated on measured patients\n"
         "vs profiles simulated from outcome-stratified group summaries (SE ≠ SD)\n"
         r"→ Flags group-simulation inflation: $\mathrm{AUC} \approx \Phi(z) \to 0\ \mathrm{or}\ 1$ as $n$ grows",
         "#F4F1F8", PLUM, title_c=PLUM)

    # ---- b: Abundance-specificity landscape ----
    ax_a = fig.add_subplot(gs_mid[0, 0])
    valid = tum[(tum["signature"] != "IFN-gamma-6") & (tum["parent_rna_fraction"] > 0) &
                np.isfinite(tum["parent_rel_density"]) & (tum["parent_rel_density"] > 0)]
    leads_bg = valid[valid["parent_leads"] == True]
    nonleads_bg = valid[valid["parent_leads"] == False]
    ax_a.scatter(nonleads_bg["parent_rna_fraction"], nonleads_bg["parent_rel_density"], s=3, color="#E8B4BC", alpha=0.14, rasterized=True, zorder=1)
    ax_a.scatter(leads_bg["parent_rna_fraction"], leads_bg["parent_rel_density"], s=3, color="#A8DADC", alpha=0.18, rasterized=True, zorder=1)
    f_grid = np.logspace(-4.1, -0.04, 400)
    ax_a.plot(f_grid, (1.0 - f_grid) / f_grid, "k--", lw=1.6, zorder=4)

    s140 = master[master["signature"] != "IFN-gamma-6"].copy()
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = s140[(s140["design_type"] == dt) & (s140["med_f"] > 0) & (s140["med_R"] > 0)]
        ax_a.scatter(sub["med_f"], sub["med_R"], s=44, c=DT_COLORS[dt], edgecolors="white", linewidths=0.6, alpha=0.92, zorder=5)

    callouts_a = {
        "Bagaev_Neutrophil_signature": ("Bagaev Neutrophil",   (0.42, 2.3),  "right"),
        "Patil2022_Plasma_B":          ("Patil Plasma B",      (0.32, 0.72), "right"),
        "Bagaev_CAF":                  ("Bagaev CAF",          (0.34, 2.9),  "right"),
        "Bagaev_T_cells":              ("Bagaev T cells",      (1.55, 0.40), "left"),
        "NeutIFN-15":                  ("NeutIFN-15",          (0.42, 3.3),  "right"),
        "NeuMap_hPreNeu_cycle_top20":  ("NeuMap hPreNeu",      (0.45, 5.0),  "right"),
        "Fibroblast S05":              ("EcoTyper Fib S05",    (0.30, 0.34), "right"),
        "Chu2023_CD8_Tstr_HSP":        ("Chu CD8 Tstr (HSP)",  (3.25, 3.30), "left"),
        "Chu2023_CD8_Tisg_IFN":        ("Chu CD8 Tisg (IFN)",  (0.32, 0.25), "right"),
        "Jiang2018_TIDE_MDSC":         ("Jiang TIDE MDSC",     (0.40, 0.65), "right"),
        "3CA_Cancer_MP12_EMTI":        ("3CA Cancer EMT-I",    (1.30, 0.25), "left"),
    }
    for sig_name, (lbl, (fx, ry), ha) in callouts_a.items():
        row = s140[s140["signature"] == sig_name]
        if len(row) == 0: continue
        x0, y0 = float(row["med_f"].iloc[0]), float(row["med_R"].iloc[0])
        ax_a.annotate(lbl, xy=(x0, y0), xytext=(x0 * fx, y0 * ry), fontsize=7.6,
                      fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP") else "normal",
                      ha=ha, va="center", color=DARK,
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3), zorder=7)
    ax_a.set_xscale("log"); ax_a.set_yscale("log")
    ax_a.set_xlim(1.2e-4, 1.35); ax_a.set_ylim(0.014, 950)
    ax_a.set_xlabel(r"Named-parent RNA fraction in tumor ($f_c$, log scale)")
    ax_a.set_ylabel(r"Relative expression density ($R_c$, log scale)")
    ax_a.set_title("b   Abundance–specificity landscape (140 signatures × 145 solid tumors)", loc="left", pad=8)
    def_v = tum[(tum["signature"] != "IFN-gamma-6") & (tum["parent_rna_fraction"] > 0) & np.isfinite(tum["parent_rel_density"])]
    rho_ms = spearmanr(def_v["parent_mol_share"], def_v["parent_score_share"]).statistic
    gt50 = def_v[def_v["parent_mol_share"] > 0.5]
    le50 = def_v[def_v["parent_mol_share"] <= 0.5]
    ax_a.text(0.025, 0.035,
              f"{len(def_v):,} defined pairs ({len(valid):,} with R > 0 plotted)\n"
              rf"Molecular share vs Shapley share: $\rho = {rho_ms:.3f}$" + "\n"
              f">50% mol share: parent leads {int(gt50['parent_leads'].sum()):,}/{len(gt50):,} ({100*gt50['parent_leads'].mean():.1f}%)\n"
              f"≤50% mol share: parent leads {int(le50['parent_leads'].sum()):,}/{len(le50):,} ({100*le50['parent_leads'].mean():.1f}%)",
              transform=ax_a.transAxes, fontsize=7.2, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    leg_a = [
        Line2D([0], [0], color="k", ls="--", lw=1.4, label=r"$R_{50}=(1-f_c)/f_c$ (50% mol share)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#A8DADC", markersize=5.5, label="Specimens: parent leads Shapley"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E8B4BC", markersize=5.5, label="Specimens: other lineage leads"),
    ] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=DT_COLORS[k], markersize=6.5, label=DT_LABELS[k])
        for k in ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other", "Composite_clinical"]
    ]
    ax_a.legend(handles=leg_a, loc="upper right", fontsize=6.7, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    # ---- c: All 5 design classes (sum = 140) + Cross-patient variance inset ----
    ax_b = fig.add_subplot(gs_mid[0, 1])
    order_dt = ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other", "Composite_clinical"]
    short_dt = [
        "Lineage\nidentity\n(n=60)",
        "Shared\npathway\n(n=43)",
        "EcoTyper\nstate list\n(n=17)",
        "Other\nstate\n(n=15)",
        "Composite\nclinical\n(n=5)",
    ]
    rng = np.random.default_rng(42)
    positions = np.arange(len(order_dt))
    s140["pct_leads_100"] = to_pct(s140["pct_parent_leads"].values)
    box_data = [s140.loc[s140["design_type"] == dt, "pct_leads_100"].values for dt in order_dt]
    bp = ax_b.boxplot(box_data, positions=positions, widths=0.46, patch_artist=True, showfliers=False,
                      medianprops=dict(color="#111111", lw=2.0), whiskerprops=dict(color="#555555", lw=1.0),
                      capprops=dict(color="#555555", lw=1.0), boxprops=dict(linewidth=1.0, edgecolor="#333333"))
    for patch, dt in zip(bp["boxes"], order_dt):
        patch.set_facecolor(DT_COLORS[dt]); patch.set_alpha(0.32)
    br_by_dt = bridge.groupby("design_type")["med_crosspat_var_share"].median() * 100.0
    for idx, dt in enumerate(order_dt):
        vals = s140.loc[s140["design_type"] == dt, "pct_leads_100"].values
        ax_b.scatter(idx + rng.uniform(-0.15, 0.15, len(vals)), vals, s=21, color=DT_COLORS[dt], edgecolors="white", lw=0.4, alpha=0.88, zorder=4)
        var_med = br_by_dt.loc[dt]
        ax_b.text(idx, 102, f"{np.median(vals):.1f}%\nR={s140.loc[s140['design_type']==dt, 'med_R'].median():.1f}×\nvar {var_med:.0f}%",
                  ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=DT_COLORS[dt], linespacing=1.05)
    ax_b.axhline(50, color="#666666", ls=":", lw=1.0); ax_b.axhline(25, color=RUST, ls=":", lw=0.9, alpha=0.7)
    from scipy.stats import mannwhitneyu
    p_mw_l = mannwhitneyu(s140.loc[s140["design_type"] == "Lineage_identity", "pct_leads_100"],
                          s140.loc[s140["design_type"] == "Within_lineage_shared_pathway", "pct_leads_100"]).pvalue
    p_mw_r = mannwhitneyu(s140.loc[s140["design_type"] == "Lineage_identity", "med_R"],
                          s140.loc[s140["design_type"] == "Within_lineage_shared_pathway", "med_R"]).pvalue
    ax_b.plot([0, 0, 1, 1], [123, 127, 127, 123], color="#222222", lw=1.1)
    ax_b.text(0.5, 128.5, "Mann–Whitney\n" + rf"$P = {fmt_p(p_mw_l)}$" + "\n" + rf"($R_c$: $P = {fmt_p(p_mw_r)}$)",
              ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=DARK)
    m_br = s140[["signature", "med_mol_share"]].merge(bridge, on="signature")
    rho_var, _ = spearmanr(m_br["med_mol_share"], m_br["med_crosspat_var_share"])
    pm = s140.set_index("signature")["pct_leads_100"]
    tg_n = tum[tum["cohort"].isin({"CRC", "NSCLC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill"})]
    bn_p = 100.0 * tg_n.loc[tg_n["signature"] == "Bagaev_Neutrophil_signature", "parent_leads"].mean()
    bg_p = 100.0 * tg_n.loc[tg_n["signature"] == "Bagaev_Granulocyte_traffic", "parent_leads"].mean()
    pair_txt = (
        "Same-paper paired contrasts (% parent leads):\n"
        f"• Chu 2023:  CD8 Tex {pm['Chu2023_CD8_Tex']:.0f}% → Tstr {pm['Chu2023_CD8_Tstr_HSP']:.0f}% / Tisg {pm['Chu2023_CD8_Tisg_IFN']:.0f}%\n"
        f"• Gavish 23: Fib CAF1 {pm['3CA_Fib_MP1_CAF1']:.0f}% → IFN {pm['3CA_Fib_MP7_IFN']:.0f}% / Cycle {pm['3CA_Fib_MP6_CellCycle']:.0f}%\n"
        f"• Jiang 18:  CAF {pm['Jiang2018_TIDE_CAF']:.0f}% → Tex {pm['Jiang2018_TIDE_Tex']:.0f}% / MDSC {pm['Jiang2018_TIDE_MDSC']:.1f}%\n"
        f"• Bagaev 21: Neut {bn_p:.0f}%* → Gran. traffic {bg_p:.0f}%*\n"
        "• Controlled derivation (20 pairs, k=20): +25.6 pp (SFig. 20)\n"
        f"Cross-patient var. share vs Eq. (1): ρ = {rho_var:.3f} (n=134)"
    )
    ax_b.text(0.99, 0.985, pair_txt, transform=ax_b.transAxes, fontsize=6.9, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.36", facecolor="#FBFBFB", edgecolor="#CCCCCC", alpha=0.96))
    ax_b.set_xticks(positions); ax_b.set_xticklabels(short_dt, fontsize=7.8)
    ax_b.set_ylim(-5, 165); ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Solid tumors where named parent leads Shapley (%)")
    ax_b.set_title("c   Within-lineage-to-bulk provenance divide (all 5 classes, n = 140)", loc="left", pad=8)
    ax_b.text(0.01, -0.17, "*Evaluated across n = 72 granulocyte-inclusive tumors (145 solid tumors: 112 primary, 33 metastatic). Top: median % leads, R_c, cross-patient var. share.",
              transform=ax_b.transAxes, fontsize=6.9, color="#444444")

    # ---- d: Complete Neutrophil & NETs field audit (uniform neutral styling!) ----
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
        "Bagaev_Neutrophil_signature":  "Bagaev Neutrophil (2021)",
        "Neutrophil abundance":         "Becht Neutrophil abund. (2016)",
        "Danaher_Neutrophils":          "Danaher Neutrophils (2017)",
        "Zhang2022_NETs_neut31":        "Zhang NETs-neut31 (2022)",
        "Senbabaoglu_Neutrophils":      "Senbabaoglu Neutrophils (2016)",
        "Bagaev_Granulocyte_traffic":   "Bagaev Granulocyte traffic (2021)",
        "Zhang2022_NETs_19":            "Zhang NETs-19 (2022)",
        "Veglia2021_PMN_MDSC_50":       "Veglia PMN-MDSC (2021)",
        "Rooney2015_Neutrophils":       "Rooney Neutrophils (2015)",
        "Bolli2026_NeutPred_pos37":     "Bolli NeutPred pos37 (2026)",
        "NeuMap_hImmunoSilent_top20":   "NeuMap hImmunoSilent (2026)",
        "Zhang2022_NETs_lit38":         "Zhang NETs-lit38 (2022)",
        "NeuMap_hImmunosupp_CCL3_top20":"NeuMap hImmunosupp-CCL3 (2026)",
        "NeutIFN-15":                   "NeutIFN-15 (2024)",
        "NeuMap_hIFN_top20":            "NeuMap hIFN (2026)",
        "NeuMap_hImmature_top20":       "NeuMap hImmature (2026)",
        "NeuMap_hAPC_Ig_top20":         "NeuMap hAPC-Ig (2026)",
        "NeuMap_hPreNeu_cycle_top20":   "NeuMap hPreNeu-cycle (2026)",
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
                  color="#005F73" if pl >= 40 else ("#9B2226" if pl < 10 else "#333333"))
    ax_c.set_yticks(y_pos); ax_c.set_yticklabels([PRETTY_NEUT.get(s, s) for s in order_n], fontsize=8.0, color=DARK)
    ax_c.set_xlim(0, 131); ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Mean 7-lineage Shapley score share across 72 granulocyte-inclusive tumors (%)")
    ax_c.text(101.5, len(order_n) - 0.15, "Neut leads (R)", fontsize=7.5, fontweight="bold", color="#333333")
    ax_c.set_title("d   Neutrophil and NETs field audit (18 signatures, 9 studies, n = 72)", loc="left", pad=10)
    leg_c = [Patch(facecolor=LIN_COLORS[l], label=l.replace("T_NK", "T/NK").replace("myeloid", "Myeloid").replace("epithelial", "Epithelial").replace("stroma", "Stroma").replace("other", "Other")) for l in lin_order]
    ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.45, -0.22), ncol=7, fontsize=7.5, frameon=False)

    # ---- e: De-cluttered 3-modality confirmation across 131 single-lineage non-epithelial signatures ----
    ax_d = fig.add_subplot(gs_bot[0, 1])
    ne = s140[s140["named_parent"] != "epithelial"].copy()
    ne["pct_epi_100"] = to_pct(ne["pct_epi_leads"].values)
    norm_gmx = TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=0.18)
    sc_d = ax_d.scatter(ne["pct_epi_100"], ne["depmap_epi_med_mean_log2"],
                        c=ne["diff_med_pct_pos_minus_neg"], cmap="RdBu_r", norm=norm_gmx,
                        s=48, edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4)
    cbar = plt.colorbar(sc_d, ax=ax_d, pad=0.025, shrink=0.84)
    cbar.set_label("Intact CRC GeoMx: PanCK+ minus PanCK− (midrank pct)", fontsize=8.0)
    # 9 clean, well-spaced callouts (zero crowding)
    callouts_d = {
        "3CA_Fib_MP6_CellCycle":      ("3CA Fib CellCycle (10/10)", (56, 7.35), "left"),
        "Chu2023_CD8_Tstr_HSP":       ("Chu CD8 Tstr (HSP)",        (38, 6.55), "right"),
        "NeuMap_hPreNeu_cycle_top20": ("NeuMap hPreNeu (10/10)",    (56, 5.75), "left"),
        "Monocyte/macrophage S08":    ("EcoTyper Mac S08 (10/10)",  (56, 4.65), "left"),
        "Jiang2018_TIDE_MDSC":        ("Jiang TIDE MDSC",           (67, 3.75), "left"),
        "NeutIFN-15":                 ("NeutIFN-15",                (54, 2.55), "left"),
        "Fibroblast S05":             ("EcoTyper Fib S05 (10/10)",  (54, 1.45), "left"),
        "Fibroblast S03":             ("Fibroblast S03 (0/10)",     (24, 1.35), "left"),
        "Bagaev_T_cells":             ("Lineage-identity anchors",  (18, 0.25), "left"),
    }
    for sig_name, (lbl, (xt, yt), ha) in callouts_d.items():
        row = ne[ne["signature"] == sig_name]
        if len(row) == 0: continue
        x0, y0 = float(row["pct_epi_100"].iloc[0]), float(row["depmap_epi_med_mean_log2"].iloc[0])
        ax_d.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.5,
                      fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle") else "normal",
                      ha=ha, va="center", color=DARK,
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3), zorder=6)
    r_sd, p_sd = spearmanr(ne["pct_epi_100"], ne["depmap_epi_med_mean_log2"])
    r_sg, p_sg = spearmanr(ne["pct_epi_100"], ne["diff_med_pct_pos_minus_neg"])
    r_dg, p_dg = spearmanr(ne["depmap_epi_med_mean_log2"], ne["diff_med_pct_pos_minus_neg"])
    ax_d.set_xlim(-3, 94); ax_d.set_ylim(-0.3, 7.95)
    ax_d.set_xlabel("9-cancer scRNA tumors led by epithelial/malignant cells (%, n = 145)")
    ax_d.set_ylabel(r"DepMap 24Q4 (889 pure epithelial lines): mean $\log_2(1+\mathrm{TPM})$")
    ax_d.set_title(f"e   Three-modality confirmation across {len(ne)} non-epithelial signatures", loc="left", pad=10)
    ax_d.text(0.025, 0.965,
              rf"scRNA vs DepMap: $\rho = {r_sd:+.3f}$ ($P = {fmt_p(p_sd)}$)" + "\n"
              rf"scRNA vs GeoMx:  $\rho = {r_sg:+.3f}$ ($P = {fmt_p(p_sg)}$)" + "\n"
              rf"DepMap vs GeoMx: $\rho = {r_dg:+.3f}$ ($P = {fmt_p(p_dg)}$)" + "\n"
              "Parentheses: CRC GeoMx PanCK+ > PanCK− patients",
              transform=ax_d.transAxes, fontsize=7.4, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    save_both(fig, "Figure_1")


# =====================================================================
# FIGURE 2: 9-Cancer Heatmap + Bidirectional GeoMx Mirror + BRCA24 +
#           Pan-TCGA Dual Non-RNA Validation (DNA Purity & DNAmeth Leuk)
# =====================================================================
def make_figure_2(master, pat, brca):
    tcga = pd.read_csv(PAN / "tcga_141sigs_dual_dna_audit.tsv", sep="\t")
    fig = plt.figure(figsize=(18.6, 14.4))
    gs_l   = gridspec.GridSpec(1, 1, figure=fig, left=0.145, right=0.545, top=0.955, bottom=0.405)
    gs_r   = gridspec.GridSpec(2, 1, figure=fig, hspace=0.38, left=0.635, right=0.975, top=0.955, bottom=0.405)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.23, left=0.068, right=0.975, top=0.295, bottom=0.055)

    # ---- a: 9-cancer + 2-blood Shapley leadership heatmap ----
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
        ("Cabrita2020_TLS_Nature",      "Cabrita TLS-Nature [Comp.]"),
    ]
    COL_SPECS = [
        ("Blood\nCRC\n(11)", "blood", "CRC"), ("Blood\nNSCLC\n(5)", "blood", "NSCLC"),
        ("CRC*\n(11)", "tumor", "CRC"), ("NSCLC*\n(22)", "tumor", "NSCLC"),
        ("PDAC*†\n(16)", "tumor", "PDAC"), ("HNSCC*\n(23)", "tumor", "HNSCC"),
        ("Breast\n(26)", "tumor", "Breast"), ("Melan.‡\n(22)", "tumor", "Melanoma"),
        ("Ovar.‡\n(11)", "tumor", "Ovarian"), ("Blad.†\n(8)", "tumor", "Bladder"),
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
                # Modal NON-PARENT leader among tumors where named parent does not lead
                non_par = g[~g["parent_leads"].astype(bool)]["leading_lineage"]
                if len(non_par) > 0:
                    lead_tag[ri][ci] = TAG_MAP.get(non_par.mode().iloc[0], "")

    im = ax_h.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
    cb = plt.colorbar(im, ax=ax_h, pad=0.02, shrink=0.68)
    cb.set_label("Named parent leads Shapley (%)", fontsize=8.3)
    for ri in range(len(HEAT_SIGS)):
        for ci in range(len(COL_SPECS)):
            v = mat[ri, ci]
            if np.isnan(v): continue
            tc = "white" if v >= 58 else "#1B1B1B"
            tag = lead_tag[ri][ci]
            ax_h.text(ci, ri, f"{v:.0f}" if tag == "" else f"{v:.0f}\n({tag})", ha="center", va="center",
                      fontsize=6.7, color=tc, fontweight="bold" if v >= 70 else "normal", linespacing=0.88)
    ax_h.axvline(1.5, color="#111111", lw=1.7); ax_h.axvline(5.5, color="#555555", ls="--", lw=1.0)
    for y_div in [5.5, 8.5, 15.5, 18.5, 23.5, 24.5]:
        ax_h.axhline(y_div, color="white", lw=1.8)
    ax_h.set_xticks(np.arange(len(COL_SPECS))); ax_h.set_xticklabels([c[0] for c in COL_SPECS], fontsize=7.6)
    ax_h.set_yticks(np.arange(len(HEAT_SIGS))); ax_h.set_yticklabels([x[1] for x in HEAT_SIGS], fontsize=8.0)
    for lbl_obj, (sig_name, _) in zip(ax_h.get_yticklabels(), HEAT_SIGS):
        if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle", "Jiang2018_TIDE_MDSC", "3CA_Cancer_MP12_EMTI"):
            lbl_obj.set_fontweight("bold")
    ax_h.set_title("a   Cross-cancer provenance across 161 specimens (2 blood + 9 cancers)", loc="left", pad=8)
    ax_h.text(0.0, -0.165,
              "*Granulocyte-inclusive scRNA (n = 72, left of dashed). †SingleR Blueprint+HPCA annotated. ‡Metastatic cohorts (n = 33; 112 primary + 33 metastatic = 145).\n"
              "Modal non-parent leader when parent <50%: E = Epithelial/Malignant, M = Myeloid, S = Stroma, T = T/NK, B = B/Plasma, N = Neutrophil, O = Other.",
              transform=ax_h.transAxes, fontsize=7.0, color="#444444")

    # ---- b: Bidirectional intact CRC GeoMx mirror (zero exclamation marks) ----
    ax_g = fig.add_subplot(gs_r[0, 0])
    MIRROR_SIGS = [
        ("3CA_Fib_MP6_CellCycle",      "3CA Fib CellCycle [Stroma]",       RUST),
        ("NeuMap_hPreNeu_cycle_top20", "NeuMap hPreNeu-cycle [Neut]",      RUST),
        ("3CA_CD8_MP2_CellCycle",      "3CA CD8 CellCycle [T/NK]",         RUST),
        ("3CA_Mac_MP3_CellCycle",      "3CA Mac CellCycle [Myel]",         RUST),
        ("3CA_B_MP3_CellCycle",        "3CA B CellCycle [B]",              RUST),
        ("Fibroblast S05",             "EcoTyper Fib S05 [Stroma]",        RUST),
        ("Leader2021_Tcycle",          "Leader Tcycle [T/NK]",             RUST),
        ("Monocyte/macrophage S08",    "EcoTyper Mac S08 [Myel]",          RUST),
        ("Fibroblast S04",             "EcoTyper Fib S04 [Stroma]",        RUST),
        ("Fibroblast S03",             "EcoTyper Fib S03 [Stroma ctrl]",   TEAL),
        ("Bagaev_Macrophages",         "Bagaev Macrophages [Myel ctrl]",   TEAL),
        ("Bagaev_CAF",                 "Bagaev CAF [Stroma ctrl]",         TEAL),
        ("Bagaev_EMT_signature",       "Bagaev EMT [Epi → Stroma]",        PLUM),
        ("Mariathasan2018_EMT2",       "Mariathasan EMT2 [Epi → Stroma]",  PLUM),
        ("3CA_Cancer_MP12_EMTI",       "3CA Cancer EMT-I [Epi → Stroma]",  PLUM),
    ]
    m_map = master.set_index("signature")
    yg = np.arange(len(MIRROR_SIGS))[::-1]
    ax_g.axvline(0, color="#222222", lw=1.0)
    for i, (sk, lbl, col) in enumerate(MIRROR_SIGS):
        val = float(m_map.loc[sk, "diff_med_pct_pos_minus_neg"])
        npos = int(m_map.loc[sk, "n_patients_panck_pos_gt_neg_pct"])
        ax_g.barh(yg[i], val, height=0.70, color=col, alpha=0.88, edgecolor="white", lw=0.4)
        if val >= 0:
            ax_g.text(val + 0.008, yg[i], f"{npos}/10 PanCK+", va="center", ha="left", fontsize=7.2, fontweight="bold", color=col)
        else:
            ax_g.text(val - 0.008, yg[i], f"{10 - npos}/10 PanCK−", va="center", ha="right", fontsize=7.2, fontweight="bold", color=col)
    ax_g.set_yticks(yg); ax_g.set_yticklabels([x[1] for x in MIRROR_SIGS], fontsize=7.5)
    ax_g.set_xlim(-0.46, 0.28)
    ax_g.set_xlabel("Intact CRC GeoMx (n = 10): PanCK+ minus PanCK− midrank percentile")
    ax_g.set_title("b   Bidirectional spatial flipping in intact FFPE tissue (GeoMx WTA)", loc="left", pad=8)
    leg_g = [
        Patch(facecolor=RUST, label="Non-epithelial shifted to PanCK+"),
        Patch(facecolor=TEAL, label="Faithful stroma/myeloid in PanCK−"),
        Patch(facecolor=PLUM, label="Epithelial EMT shifted to PanCK−"),
    ]
    ax_g.legend(handles=leg_g, loc="lower right", fontsize=7.0, frameon=True, framealpha=0.93, edgecolor="#DDDDDD")

    # ---- c: 24 matched bulk-scRNA breast tumors (EXACT X-Y match + HSP inset!) ----
    ax_br = fig.add_subplot(gs_r[1, 0])
    b_ne = brca[(brca["named_parent"] != "epithelial") & (brca["signature"] != "IFN-gamma-6")].copy()
    is_hsp = b_ne["signature"].apply(lambda s: any(k in s for k in ("Tstr", "Stress", "HSP")))
    is_ifn = b_ne["signature"].apply(lambda s: ("IFN" in s or "Tisg" in s) and not any(k in s for k in ("Tstr", "Stress", "HSP")))
    other_m = (~is_hsp) & (~is_ifn)

    x_mol = 100.0 * b_ne["brca_sc_par_mol_share"]
    y_f   = b_ne["rho_bulk_vs_parent_frac"]
    rho_xy, p_xy = spearmanr(x_mol, y_f, nan_policy="omit")

    ax_br.axhline(0, color="#888888", ls=":", lw=0.9)
    ax_br.scatter(x_mol[other_m], y_f[other_m], s=36, color=SBLUE, alpha=0.68, edgecolors="white", lw=0.4, label=f"Other non-epithelial (n={int(other_m.sum())})")
    ax_br.scatter(x_mol[is_ifn],  y_f[is_ifn],  s=44, color=GOLD,  alpha=0.92, edgecolors="#222222", lw=0.5, label="IFN/ISG signatures")
    ax_br.scatter(x_mol[is_hsp],  y_f[is_hsp],  s=56, marker="s", color=RUST, alpha=0.95, edgecolors="#222222", lw=0.6, label="Stress/HSP signatures")

    call_br = {
        "Bagaev_T_cells":       ("Bagaev T cells (sc 96%, f ρ=+0.56)", (66, 0.77), "center"),
        "Bagaev_Macrophages":   ("Bagaev Mac (sc 83%, f ρ=+0.34)",     (48, 0.64), "center"),
        "Fibroblast S05":       ("EcoTyper Fib S05 (f ρ=−0.01)",       (22, -0.04), "left"),
        "Chu2023_CD8_Tstr_HSP": ("Chu CD8 Tstr (f ρ=−0.30)",           (26, -0.34), "left"),
        "NeutIFN-15":           ("NeutIFN-15 (sc 0.3%)",               (18, 0.31), "left"),
    }
    for sk, (lbl, (xt, yt), ha) in call_br.items():
        r = b_ne[b_ne["signature"] == sk]
        if len(r) == 0: continue
        x0, y0 = 100.0 * float(r["brca_sc_par_mol_share"].iloc[0]), float(r["rho_bulk_vs_parent_frac"].iloc[0])
        if not np.isfinite(y0): continue
        ax_br.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.0,
                       fontweight="bold" if sk in ("Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "Bagaev_T_cells") else "normal",
                       ha=ha, va="center", color=DARK,
                       bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.84),
                       arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3))
    ax_br.set_xlim(-4, 104); ax_br.set_ylim(-0.46, 0.90)
    ax_br.set_xlabel("Matched breast scRNA named-parent molecular share (%, n = 24)")
    ax_br.set_ylabel(r"Physical bulk vs scRNA parent fraction $f_c$ ($\rho$)")
    ax_br.set_title("c   24 matched bulk–scRNA breast tumors (GSE176078)", loc="left", pad=8)
    ax_br.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.92, edgecolor="#DDDDDD")
    ax_br.text(0.985, 0.96,
               rf"Spearman $\rho = {rho_xy:+.3f}$" + "\n" + rf"$P = {fmt_p(p_xy)}$ (n = {len(b_ne)})",
               transform=ax_br.transAxes, fontsize=7.3, fontweight="bold", va="top", ha="right",
               bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))

    # Clean inset showing Stress/HSP dissociation decoupling (physical bulk vs scRNA total score rho)
    ax_in = ax_br.inset_axes([0.65, 0.065, 0.33, 0.28])
    in_groups = [
        ("IFN/ISG",    b_ne.loc[is_ifn, "rho_bulk_vs_scAll"].dropna().values, GOLD),
        ("Other",      b_ne.loc[other_m, "rho_bulk_vs_scAll"].dropna().values, SBLUE),
        ("Stress/HSP", b_ne.loc[is_hsp, "rho_bulk_vs_scAll"].dropna().values, RUST),
    ]
    for ii, (glab, gvals, gcol) in enumerate(in_groups):
        bp_i = ax_in.boxplot([gvals], positions=[ii], widths=0.52, patch_artist=True, showfliers=False,
                             medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                             boxprops=dict(facecolor=gcol, alpha=0.55, lw=0.7))
        ax_in.scatter(np.full(len(gvals), ii) + np.linspace(-0.12, 0.12, len(gvals)), gvals,
                      s=10, color=gcol, edgecolors="white", lw=0.3, zorder=4)
    ax_in.axhline(0, color="#666", ls=":", lw=0.8)
    ax_in.set_xticks([0, 1, 2]); ax_in.set_xticklabels(["IFN", "Other", "HSP"], fontsize=6.8)
    ax_in.set_ylim(-0.24, 0.85); ax_in.set_yticks([0, 0.4, 0.8]); ax_in.tick_params(axis="y", labelsize=6.6)
    ax_in.set_ylabel("Bulk–sc total ρ", fontsize=6.7)
    ax_in.set_title("Dissociation decoupling", fontsize=6.9, fontweight="bold", pad=2,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))
    ax_in.set_facecolor("#FAFAFA"); ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False)

    # ---- d: Pan-TCGA DNA ABSOLUTE tumor purity (22 carcinomas, n=7,179; 10 seen / 12 unseen; n=131 sigs) ----
    ax_d = fig.add_subplot(gs_bot[0, 0])
    tcga["sc_epi_100"] = to_pct(tcga["sc_pct_epi_leads"].values)
    t_ne = tcga[tcga["in_fig2d_single_lineage_nonepi"].astype(bool)].copy()
    t_ep = tcga[tcga["named_parent"] == "epithelial"].copy()
    rho_pur, p_pur = spearmanr(t_ne["sc_epi_100"], t_ne["tcga22_rho_pur"])
    rho_pur_u, p_pur_u = spearmanr(t_ne["sc_epi_100"], t_ne["tcga12_unseen_rho_pur"])
    rho_pur_z, p_pur_z = spearmanr(t_ne["sc_epi_100"], t_ne["tcga22_rho_pur_zscore"])
    ax_d.axhline(0, color="#666666", ls="--", lw=1.0)
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = t_ne[t_ne["design_category"] == dt]
        ax_d.scatter(sub["sc_epi_100"], sub["tcga22_rho_pur"], s=36,
                     c=DT_COLORS.get(dt, SBLUE), edgecolors="white", lw=0.45, alpha=0.88,
                     label=DT_LABELS.get(dt, dt), zorder=4)
    # Highlight symmetric epithelial EMT flip
    emt_row = t_ep[t_ep["signature"] == "3CA_Cancer_MP12_EMTI"]
    if len(emt_row):
        ax_d.scatter(emt_row["sc_epi_100"], emt_row["tcga22_rho_pur"], s=68, marker="D",
                     color=PLUM, edgecolors="#222222", lw=0.7, zorder=6, label="Epithelial EMT flip (3CA)")

    calls_d = {
        "Fibroblast S05":        ("EcoTyper Fib S05 (+0.25)",     (66,  0.35), "center"),
        "Fibroblast S06":        ("Fib S06 (+0.22)",              (58,  0.06), "center"),
        "3CA_Fib_MP6_CellCycle": ("3CA Fib CellCycle (+0.19)",    (73,  0.19), "center"),
        "Chu2023_CD8_Tstr_HSP":  ("Chu CD8 Tstr (−0.05)",         (66, -0.06), "left"),
        "Bagaev_T_cells":        ("Bagaev T cells (−0.45)",       (22, -0.53), "left"),
        "Bagaev_CAF":            ("Bagaev CAF (−0.49)",           (26, -0.60), "left"),
        "3CA_Cancer_MP12_EMTI":  ("3CA Cancer EMT-I (−0.51)",     (32, -0.44), "left"),
    }
    t_all_map = tcga.set_index("signature")
    for sk, (lbl, (xt, yt), ha) in calls_d.items():
        if sk not in t_all_map.index: continue
        x0 = float(t_all_map.loc[sk, "sc_epi_100"])
        y0 = float(t_all_map.loc[sk, "tcga22_rho_pur"])
        ax_d.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.1,
                      fontweight="bold" if sk in ("Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Cancer_MP12_EMTI") else "normal",
                      ha=ha, va="center", color=PLUM if sk == "3CA_Cancer_MP12_EMTI" else DARK,
                      bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3), zorder=7)
    ax_d.set_xlim(-4, 96); ax_d.set_ylim(-0.68, 0.44)
    ax_d.set_xlabel("9-cancer scRNA tumors led by epithelial/malignant compartment (%)")
    ax_d.set_ylabel(r"TCGA median $\rho$ vs DNA ABSOLUTE purity")
    ax_d.set_title(f"d   Pan-TCGA whole-exome DNA purity ({len(t_ne)} non-epi sigs, n = 7,179)", loc="left", pad=8)
    ax_d.text(0.02, 0.97,
              rf"22 carcinomas (n = 7,179): $\rho = {rho_pur:+.3f}$ ($P = {fmt_p(p_pur)}$)" + "\n"
              rf"12 UNSEEN carcinomas (n = 3,109): $\rho = {rho_pur_u:+.3f}$ ($P = {fmt_p(p_pur_u)}$)" + "\n"
              rf"Within-cancer z-score: $\rho = {rho_pur_z:+.3f}$ ($P = {fmt_p(p_pur_z)}$)",
              transform=ax_d.transAxes, fontsize=7.2, fontweight="bold", va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CCCCCC", alpha=0.95))
    ax_d.legend(loc="lower right", fontsize=6.5, frameon=True, framealpha=0.92, edgecolor="#DDDDDD", ncol=2)

    # ---- e: Pan-TCGA 450K DNA-methylation Leukocyte Fraction (96 single-lineage immune sigs, n=7,161) ----
    ax_e = fig.add_subplot(gs_bot[0, 1])
    t_imm = tcga[tcga["in_fig2e_single_lineage_immune"].astype(bool)].copy()
    rho_lk, p_lk = spearmanr(t_imm["sc_epi_100"], t_imm["tcga22_rho_meth_leuk"])
    rho_lk_s, p_lk_s = spearmanr(t_imm["sc_epi_100"], t_imm["tcga10_seen_rho_meth_leuk"])
    rho_lk_u, p_lk_u = spearmanr(t_imm["sc_epi_100"], t_imm["tcga12_unseen_rho_meth_leuk"])
    ax_e.axhline(0, color="#666666", ls="--", lw=1.0)
    for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state", "Within_lineage_shared_pathway", "Lineage_identity"]:
        sub = t_imm[t_imm["design_category"] == dt]
        if len(sub) == 0: continue
        ax_e.scatter(sub["sc_epi_100"], sub["tcga22_rho_meth_leuk"], s=38,
                     c=DT_COLORS.get(dt, SBLUE), edgecolors="white", lw=0.45, alpha=0.90, zorder=4)
    calls_e = {
        "Bagaev_T_cells":             ("Bagaev T cells (+0.68)",      (31, 0.76), "left"),
        "Bagaev_Macrophages":         ("Bagaev Mac (+0.64)",          (34, 0.63), "left"),
        "NeutIFN-15":                 ("NeutIFN-15 (+0.39)",          (47, 0.45), "left"),
        "3CA_CD8_MP10_HSP":           ("3CA CD8 HSP (+0.31)",         (48, 0.28), "left"),
        "Chu2023_CD8_Tstr_HSP":       ("Chu CD8 Tstr (+0.08)",        (54, 0.08), "left"),
        "NeuMap_hPreNeu_cycle_top20": ("NeuMap hPreNeu (−0.12)",      (64, -0.18), "center"),
    }
    t_imm_map = t_imm.set_index("signature")
    for sk, (lbl, (xt, yt), ha) in calls_e.items():
        if sk not in t_imm_map.index: continue
        x0 = float(t_imm_map.loc[sk, "sc_epi_100"])
        y0 = float(t_imm_map.loc[sk, "tcga22_rho_meth_leuk"])
        ax_e.annotate(lbl, xy=(x0, y0), xytext=(xt, yt), fontsize=7.1,
                      fontweight="bold" if sk in ("Bagaev_T_cells", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20") else "normal",
                      ha=ha, va="center", color=DARK,
                      bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3), zorder=7)
    ax_e.set_xlim(-4, 92); ax_e.set_ylim(-0.34, 0.82)
    ax_e.set_xlabel("9-cancer scRNA tumors led by epithelial/malignant compartment (%)")
    ax_e.set_ylabel(r"TCGA median $\rho$ vs 450K DNA-meth leukocyte fraction")
    ax_e.set_title(f"e   Pan-TCGA DNA-methylation leukocyte fraction ({len(t_imm)} immune sigs, n = 7,161)", loc="left", pad=8)
    ax_e.text(0.985, 0.97,
              rf"22 carcinomas (n = 7,161): $\rho = {rho_lk:+.3f}$ ($P = {fmt_p(p_lk)}$)" + "\n"
              rf"10 seen (n = 4,052): $\rho = {rho_lk_s:+.3f}$ ($P = {fmt_p(p_lk_s)}$)" + "\n"
              rf"12 UNSEEN (n = 3,109): $\rho = {rho_lk_u:+.3f}$ ($P = {fmt_p(p_lk_u)}$)",
              transform=ax_e.transAxes, fontsize=7.2, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CCCCCC", alpha=0.95))

    # Mini inset: Immune Lineage_identity vs Shared_pathway on 450K DNA-methylation Leukocyte Fraction
    from scipy.stats import mannwhitneyu
    ax_ei = ax_e.inset_axes([0.07, 0.17, 0.28, 0.36])
    v_lin = t_imm.loc[t_imm["design_category"] == "Lineage_identity", "tcga22_rho_meth_leuk"].dropna().values
    v_shr = t_imm.loc[t_imm["design_category"] == "Within_lineage_shared_pathway", "tcga22_rho_meth_leuk"].dropna().values
    p_ei = mannwhitneyu(v_lin, v_shr).pvalue
    for ii, (gv, gc) in enumerate([(v_lin, TEAL), (v_shr, RUST)]):
        ax_ei.boxplot([gv], positions=[ii], widths=0.52, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                      boxprops=dict(facecolor=gc, alpha=0.50, lw=0.7))
        ax_ei.scatter(np.full(len(gv), ii) + np.linspace(-0.13, 0.13, len(gv)), gv, s=8, color=gc, edgecolors="white", lw=0.25, zorder=4)
    ax_ei.set_xticks([0, 1]); ax_ei.set_xticklabels([f"Identity\n(n={len(v_lin)})", f"Shared\n(n={len(v_shr)})"], fontsize=6.4)
    ax_ei.set_ylim(-0.26, 0.85); ax_ei.set_yticks([0.0, 0.4, 0.8]); ax_ei.tick_params(axis="y", labelsize=6.3)
    ax_ei.set_title(rf"MW $P = {fmt_p(p_ei)}$", fontsize=6.8, fontweight="bold", pad=2)
    ax_ei.set_facecolor("#FAFAFA"); ax_ei.spines["top"].set_visible(False); ax_ei.spines["right"].set_visible(False)

    save_both(fig, "Figure_2")


# =====================================================================
# FIGURE 3: Two-Sided Response-Group Simulation Bias (32 Sigs + Mechanism)
# =====================================================================
# =====================================================================
# SUPPLEMENTARY FIGURE 18 (formerly Fig. 3): Full 32-Signature Simulation
#   Collapse & 270-Design Mechanistic Dissection in IMvigor210
# =====================================================================
def make_sfig_18(sim):
    con  = pd.read_csv(_pick_dir(DATA / "open_group_simulation/inputs", DATA / "clinical_and_mechanism_audit/replay_inputs/open_group_simulation/inputs") / "contrasts.tsv", sep="\t")
    runs = pd.read_csv(DATA / "open_group_simulation/open_group_runs.tsv", sep="\t")
    size = pd.read_csv(DATA / "open_group_simulation/open_group_size_summary.tsv", sep="\t")
    dobs = pd.read_csv(DATA / "clinical_and_mechanism_audit/mechanism/dependence_observed.tsv", sep="\t")

    fig = plt.figure(figsize=(18.4, 11.0))
    gs_l = gridspec.GridSpec(1, 1, figure=fig, left=0.140, right=0.510, top=0.935, bottom=0.155)
    gs_r = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.42, left=0.585, right=0.975, top=0.935, bottom=0.105)

    # ---- a: 32 signatures two-sided collapse & recovery ----
    ax_s = fig.add_subplot(gs_l[0, 0])
    sim_s = sim.sort_values("meas_logz_auc", ascending=True).reset_index(drop=True)
    ys = np.arange(len(sim_s))
    ax_s.axvspan(0.0, 0.10, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_s.axvspan(0.90, 1.00, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_s.axvline(0.50, color="#777777", ls="--", lw=1.0, zorder=1)
    for i, r in sim_s.iterrows():
        ax_s.plot([r["meas_logz_auc"], r["lg_est_se_indep"]], [i, i], color=RUST, alpha=0.45, lw=1.3, zorder=2)
    ax_s.scatter(sim_s["nb_est_cv_indep"], ys, s=24, marker="s", color=GOLD, alpha=0.85, edgecolors="#8A5A00", lw=0.4, zorder=3, label="Group-sim (1× NB GSVA, est CV)*")
    ax_s.scatter(sim_s["lg_est_se_indep"], ys, s=36, marker="^", color=RUST, edgecolors="#6A040F", lw=0.5, zorder=4, label="Group-sim (log-Gaussian, est SE)")
    ax_s.scatter(sim_s["lg_pat_cov_dep"],  ys, s=32, marker="D", color=TEAL, edgecolors="white", lw=0.4, zorder=5, label="Restored patient var + cov")
    ax_s.scatter(sim_s["meas_logz_auc"],   ys, s=44, marker="o", facecolors="none", edgecolors="#111111", lw=1.25, zorder=6, label="Measured patient AUC")
    PRETTY_SIM = {
        "Bagaev_Proliferation_rate": "Bagaev Proliferation", "NeuMap_hPreNeu_cycle_top20": "NeuMap hPreNeu-cycle",
        "IFN-gamma-6": "IFN-γ-6 (Ayers)", "IMmotion150 Teff": "IMmotion150 T-eff",
        "Chu2023_CD8_Tstr_HSP": "Chu CD8 Tstr (HSP)", "Rooney2015_CYT": "Rooney CYT",
        "NeutIFN-15": "NeutIFN-15", "Ayers 18-gene GEP": "Ayers 18-gene GEP",
        "NeuMap_hIFN_top20": "NeuMap hIFN", "ISG.RS": "Benci ISG.RS",
        "Chu2023_CD8_Tisg_IFN": "Chu CD8 Tisg (IFN)", "Chu2023_CD8_Tex": "Chu CD8 Tex",
        "Patil2022_Plasma_B": "Patil Plasma B", "Fibroblast S05": "EcoTyper Fib S05",
        "Bagaev_T_cells": "Bagaev T cells*", "TLS / B-cell": "Curated TLS / B-cell*",
        "Bagaev_Macrophages": "Bagaev Macrophages", "Jiang2018_TIDE_MDSC": "Jiang TIDE MDSC",
        "Cabrita2020_TLS_Nature": "Cabrita TLS (Nature)", "3CA_Mac_MP7_StressHSP": "3CA Mac Stress/HSP",
        "Danaher_Neutrophils": "Danaher Neutrophils", "Zhang2022_NETs_lit38": "Zhang NETs-lit38",
        "3CA_Mac_MP6_MAC1": "3CA Mac MAC1", "Zhang2022_NETs_19": "Zhang NETs-19",
        "Neutrophil abundance": "Becht Neutrophil abund.", "Bagaev_Neutrophil_signature": "Bagaev Neutrophil",
        "Chakravarthy2018_CECM_up50": "Chakravarthy C-ECM", "Fibroblast S03": "EcoTyper Fib S03",
        "Bagaev_CAF": "Bagaev CAF", "Kieffer2020_ecm_myCAF": "Kieffer ecm-myCAF",
        "Pan-F-TBRS (CAF)": "Mariathasan Pan-F-TBRS", "Bagaev_EMT_signature": "Bagaev EMT",
    }
    ax_s.set_yticks(ys); ax_s.set_yticklabels([PRETTY_SIM.get(s, s) for s in sim_s["signature"]], fontsize=7.9)
    for lo, sn in zip(ax_s.get_yticklabels(), sim_s["signature"]):
        if sn in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20", "Zhang2022_NETs_lit38"):
            lo.set_fontweight("bold")
    ax_s.set_xlim(-0.04, 1.04)
    ax_s.set_xlabel("ROC AUC in IMvigor210 (n = 298; 32 seeds per signature)")
    ax_s.set_title("a   Response-group simulation collapse and recovery (32 signatures)", loc="left", pad=8)
    ax_s.legend(loc="upper center", bbox_to_anchor=(0.48, -0.095), ncol=2, fontsize=7.4, frameon=True, edgecolor="#DDDDDD")
    ax_s.text(0.0, -0.185,
              "*1× NB-GSVA uses linear-scale TPM group means; extreme nonresponder outliers flip sign on Bagaev T cells and TLS/B-cell (log-Gaussian preserves sign).",
              transform=ax_s.transAxes, fontsize=6.9, color="#444444")
    ax_s.text(0.02, 0.985,
              "27/32 extreme (≥0.90 or ≤0.10)\n"
              r"$\rho(z, \mathrm{sim}) = 0.959$ ($P = 6.6 \times 10^{-18}$)" + "\n"
              "Restored med |err| = 0.0046",
              transform=ax_s.transAxes, fontsize=7.5, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))

    def sel(lev, disp, an):
        return runs[(runs.level == lev) & (runs.dispersion == disp) & (runs.analysis == an)]
    rng = np.random.default_rng(3)

    # ---- b: 199 random label permutations ----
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
        ax_b.text(0.0, y + 0.36, lab, fontsize=7.6, color=c if c != LRUST else "#9E5E4B", va="bottom", fontweight="bold")
    ax_b.axvline(0.5, color="#999", ls=":", lw=0.9)
    ax_b.set(yticks=[], xlim=(-0.02, 1.02), xticks=[0, 0.25, 0.5, 0.75, 1.0], ylim=(-0.5, len(series) - 0.05), xlabel="AUC across 199 random permutations")
    ax_b.spines["left"].set_visible(False)
    ax_b.set_title("b   Null permutations span [0, 1]", loc="left", pad=8)

    # ---- c: Cohort size scaling (1/sqrt(n)) ----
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

    # ---- d: 270 designs Welch z vs Eq. (2) Phi(z) ----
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

    # ---- e: 32-seed patient CV + rank-dependence restoration ----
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
    save_both(fig, "Supplementary_Figure_18")


# =====================================================================
# FIGURE 3 (NEW): Zero-scRNA Cross-Cancer Provenance Gating & Pan-TCGA
#   Scale-Aware Composition Calibration
# =====================================================================
def make_figure_3():
    from scipy.stats import wilcoxon, mannwhitneyu
    loco  = pd.read_csv(PAN / "loco_with_bulk_fhat_and_medratio.tsv", sep="\t")
    sens  = pd.read_csv(PAN / "loco_sensitivity_matrix.tsv", sep="\t").set_index("subset")
    op    = pd.read_csv(PAN / "loco_operating_characteristics.tsv", sep="\t")
    l2_9  = pd.read_csv(PAN / "loco_l2co_pairwise_ranking.tsv", sep="\t")
    l2_7  = pd.read_csv(PAN / "loco_l2co_7c_21pairs.tsv", sep="\t")
    br24  = pd.read_csv(PAN / "brca24_matched24_benchmark.tsv", sep="\t").set_index("method")
    t30   = pd.read_csv(PAN / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t")

    fig = plt.figure(figsize=(18.6, 13.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.39, left=0.068, right=0.970, top=0.945, bottom=0.075)

    # ---- a: Where composition gating beats cancer-agnostic rules across 5 rigorous regimes ----
    ax_a = fig.add_subplot(gs[0, 0])
    regimes = [
        ("All LOCO\n(n=1,260)",
         sens.loc["9c_all_1260", "auc_univ"], sens.loc["9c_all_1260", "auc_nnls"],
         sens.loc["9c_all_1260", "auc_medratio"], sens.loc["9c_all_1260", "auc_exact"]),
        ("Prosp. 8-tr.\nswitch. (656)",
         sens.loc["9c_prospective_train8_switchers", "auc_univ"], sens.loc["9c_prospective_train8_switchers", "auc_nnls"],
         sens.loc["9c_prospective_train8_switchers", "auc_medratio"], sens.loc["9c_prospective_train8_switchers", "auc_exact"]),
        ("L2CO 9c\n36 pairs (77)",
         0.500, float(l2_9["acc_all_nnls"].mean()),
         float(l2_9["acc_all_medratio"].mean()), float(l2_9["acc_all_exact"].mean())),
        ("L2CO 7c*\n21 pairs (73)",
         0.500, float(l2_7["acc_all_nnls"].mean()),
         float(l2_7["acc_all_medratio"].mean()), float(l2_7["acc_all_exact"].mean())),
        ("BRCA24 phys.\nbulk (n=24)",
         float(br24.loc["universal", "auc"]), float(br24.loc["nnls", "auc"]),
         float(br24.loc["medratio", "auc"]), float(br24.loc["exact", "auc"])),
    ]
    xr = np.arange(len(regimes))
    bw = 0.19
    m_meta = [
        ("Universal 8-cancer baseline", GOLD),
        ("Zero-scRNA bulk NNLS",        PLUM),
        ("Zero-scRNA median-ratio",     SBLUE),
        ("Exact target scRNA f_c",      TEAL),
    ]
    ax_a.axhline(0.50, color="#888888", ls=":", lw=1.0)
    for mi, (mlbl, mcol) in enumerate(m_meta):
        vals = [r[mi + 1] for r in regimes]
        offs = (mi - 1.5) * bw
        ax_a.bar(xr + offs, vals, width=bw * 0.90, color=mcol, alpha=0.90, edgecolor="white", lw=0.6, label=mlbl, zorder=3)
        for xi, v in zip(xr + offs, vals):
            ax_a.text(xi, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                      color=DARK if mi == 0 else mcol)
    for idx_k, txt_k in [(2, "MedR Δ +0.385\nExact Δ +0.425"), (3, "MedR Δ +0.412\nExact Δ +0.436")]:
        ax_a.text(idx_k, 0.995, txt_k, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=TEAL, linespacing=1.05)
    ax_a.set_xticks(xr); ax_a.set_xticklabels([r[0] for r in regimes], fontsize=7.6)
    ax_a.set_ylim(0.42, 1.28); ax_a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_a.set_ylabel("Out-of-cancer discrimination (ROC-AUC / L2CO accuracy)")
    ax_a.set_title("a   Composition gating dominates cross-cancer ranking & exact-f screening", loc="left", pad=8)
    ax_a.legend(loc="upper center", ncol=2, fontsize=6.9, frameon=True, framealpha=0.96, edgecolor="#DDDDDD")
    ax_a.text(0.50, -0.175,
              "*7-cancer retrained LOCO/L2CO excludes SingleR PDAC & Bladder. Nested 400× boot ΔAUC (Exact vs Univ): All +0.020 [−0.004, +0.047]; Switchers +0.046 [−0.007, +0.111].",
              transform=ax_a.transAxes, fontsize=6.2, ha="center", va="top", color="#444444")

    # ---- b: Three-tier calibration & honest matched Top-367 overall vs per-cancer quotas ----
    ax_b = fig.add_subplot(gs[0, 1])
    tiers = ["GREEN", "AMBER", "RED"]
    n_tiers = [int((loco["tl_exact"] == t).sum()) for t in tiers]
    tier_lbls = [
        f"GREEN (n = {n_tiers[0]})\n" + r"Share $\geq 50\%$ ($\Omega \geq 1.0$)",
        f"AMBER (n = {n_tiers[1]})\n" + r"Share $20\text{–}50\%$",
        f"RED (n = {n_tiers[2]})\n" + r"Share $< 20\%$",
    ]
    p_faith, p_bord, p_fail, med_leads = [], [], [], []
    for t in tiers:
        g = loco[loco["tl_exact"] == t]
        f_r, s_r = 100.0 * (g["true_pct_leads"] >= 0.50).mean(), 100.0 * (g["true_pct_leads"] < 0.25).mean()
        p_faith.append(f_r); p_bord.append(100.0 - f_r - s_r); p_fail.append(s_r); med_leads.append(100.0 * g["true_pct_leads"].median())
    xb = np.arange(3)
    ax_b.bar(xb, p_faith, width=0.50, color=GREEN, alpha=0.88, edgecolor="white", label="True Faithful (≥50% parent-led)")
    ax_b.bar(xb, p_bord,  width=0.50, bottom=p_faith, color=GOLD, alpha=0.88, edgecolor="white", label="Borderline (25–50%)")
    ax_b.bar(xb, p_fail,  width=0.50, bottom=np.array(p_faith)+np.array(p_bord), color=RUST, alpha=0.88, edgecolor="white", label="Severe Failure (<25%)")
    for i in range(3):
        if p_faith[i] >= 9: ax_b.text(i, p_faith[i]/2, f"{p_faith[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        if p_bord[i] >= 9:  ax_b.text(i, p_faith[i]+p_bord[i]/2, f"{p_bord[i]:.1f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=8.3)
        if p_fail[i] >= 9:  ax_b.text(i, p_faith[i]+p_bord[i]+p_fail[i]/2, f"{p_fail[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        ax_b.text(i, 102.0, f"med leads: {med_leads[i]:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK)

    # Honest Top-367 inset comparing overall AND per-cancer matched quotas!
    ax_bi = ax_b.inset_axes([0.19, 0.72, 0.79, 0.25])
    op_ov = op[op["mode"] == "TopK_match_NNLS_GREEN_overall_K367"].set_index("method")
    op_pc = op[op["mode"] == "TopK_match_NNLS_GREEN_percancer_matched_K367"].set_index("method")
    m_ord = [("Exact_scRNA", "Exact scRNA", TEAL), ("Universal", "Universal", GOLD),
             ("Bulk_NNLS", "Bulk NNLS", PLUM), ("Bulk_MedRatio", "MedRatio", SBLUE)]
    y_fp = np.arange(4)[::-1]
    for idx_f, (mk, ml, mc) in enumerate(m_ord):
        fp_o = int(op_ov.loc[mk, "fp"]); fp_p = int(op_pc.loc[mk, "fp"])
        ppv_o = 100.0 * float(op_ov.loc[mk, "ppv"])
        ax_bi.barh(y_fp[idx_f] + 0.16, fp_o, height=0.30, color=mc, alpha=0.92, edgecolor="white")
        ax_bi.barh(y_fp[idx_f] - 0.16, fp_p, height=0.30, color=mc, alpha=0.42, edgecolor=mc, lw=0.7)
        ax_bi.text(max(fp_o, fp_p) + 0.8, y_fp[idx_f], f"{fp_o} / {fp_p} FP ({ppv_o:.1f}%)",
                   va="center", ha="left", fontsize=6.3, fontweight="bold", color=DARK if mk == "Universal" else mc)
    ax_bi.set_yticks(y_fp); ax_bi.set_yticklabels([x[1] for x in m_ord], fontsize=6.4)
    ax_bi.set_xlim(0, 48); ax_bi.set_xticks([0, 10, 20, 30]); ax_bi.tick_params(axis="x", labelsize=6.2)
    ax_bi.set_title("Matched Top-367 FP (solid: overall | light: per-cancer quota; default FP: 19/72/25/33)", fontsize=6.2, fontweight="bold", pad=2)
    ax_bi.set_facecolor("#F8FAFC"); ax_bi.spines["top"].set_visible(False); ax_bi.spines["right"].set_visible(False)

    ax_b.set_xticks(xb); ax_b.set_xticklabels(tier_lbls, fontsize=7.9)
    ax_b.set_ylim(0, 158); ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Held-out unseen-cancer outcome distribution (%)")
    ax_b.set_title("b   Three-tier Eq. (1) calibration & matched-quota false-GREEN audit (n = 1,260)", loc="left", pad=8)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, -0.22), ncol=3, fontsize=7.3, frameon=False)

    # ---- c: Strict 9-cancer LOCO-CV ROC curves + per-unseen-cancer AUC inset ----
    ax_c = fig.add_subplot(gs[1, 0])
    y_true = loco["true_faithful_ge50"].values
    fpr_ex, tpr_ex, _ = roc_curve(y_true, loco["share_hat_exact"].values)
    auc_ex = roc_auc_score(y_true, loco["share_hat_exact"].values)
    rng = np.random.default_rng(7)
    f_n = np.clip(loco["f_exact"].values * np.exp(rng.normal(0.0, np.log(2.0), len(loco))), 0.0, 0.99)
    om_n = np.where((f_n > 0) & (loco["R_train_sigorigin"].values > 0), (f_n * loco["R_train_sigorigin"].values) / (1.0 - f_n), 0.0)
    fpr_n2, tpr_n2, _ = roc_curve(y_true, om_n / (1.0 + om_n))
    auc_n2 = roc_auc_score(y_true, om_n / (1.0 + om_n))
    fpr_nn, tpr_nn, _ = roc_curve(y_true, loco["share_hat_nnls"].values)
    auc_nn = roc_auc_score(y_true, loco["share_hat_nnls"].values)
    fpr_mr, tpr_mr, _ = roc_curve(y_true, loco["share_hat_medratio"].values)
    auc_mr = roc_auc_score(y_true, loco["share_hat_medratio"].values)
    fpr_un, tpr_un, _ = roc_curve(y_true, loco["tr_bal_leads_univ"].values)
    auc_un = roc_auc_score(y_true, loco["tr_bal_leads_univ"].values)

    ax_c.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1.0)
    ax_c.plot(fpr_ex, tpr_ex, color=TEAL,  lw=2.4, label=rf"Eq. (1) exact target $f_c$: AUC = {auc_ex:.3f}")
    ax_c.plot(fpr_un, tpr_un, color=GOLD,  lw=1.9, ls=":",  label=f"Universal 8-cancer baseline: AUC = {auc_un:.3f}")
    ax_c.plot(fpr_nn, tpr_nn, color=PLUM,  lw=1.9, ls="--", label=rf"Eq. (1) zero-scRNA bulk NNLS $\hat{{f}}_c$: AUC = {auc_nn:.3f}")
    ax_c.plot(fpr_n2, tpr_n2, color=SBLUE, lw=1.6, ls="-.", label=rf"Eq. (1) $\pm 2\times$ noisy $f_c$ / MedR: {auc_n2:.3f} / {auc_mr:.3f}")
    for thr, col, lbl, offset in [(0.50, GREEN, "GREEN (Share ≥ 50%)", (0.07, -0.04)),
                                  (0.20, RUST,  "AMBER/RED (20%)", (0.08, -0.07))]:
        pred = (loco["share_hat_exact"].values >= thr).astype(int)
        tpr_p, fpr_p = pred[y_true == 1].mean(), pred[y_true == 0].mean()
        ax_c.scatter([fpr_p], [tpr_p], s=70, color=col, edgecolors="white", lw=1.2, zorder=6)
        ax_c.annotate(lbl, xy=(fpr_p, tpr_p), xytext=(fpr_p + offset[0], tpr_p + offset[1]),
                      fontsize=7.3, fontweight="bold", color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
    ax_c.set_xlim(-0.02, 1.02); ax_c.set_ylim(-0.02, 1.03)
    ax_c.set_xlabel("False-positive rate (1 − specificity)")
    ax_c.set_ylabel("True-positive rate (sensitivity for ≥50% leads)")
    ax_c.set_title("c   Leave-one-cancer-out ROC curves (1,260/1,260 sigorigin parity)", loc="left", pad=8)
    ax_c.legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.95, edgecolor="#DDDDDD")

    ax_in = ax_c.inset_axes([0.50, 0.34, 0.47, 0.44])
    pc_rows = []
    for c, g in loco.groupby("held_out_cancer"):
        pc_rows.append(dict(cancer=c,
                            auc_ex=roc_auc_score(g["true_faithful_ge50"], g["share_hat_exact"]),
                            auc_nn=roc_auc_score(g["true_faithful_ge50"], g["share_hat_nnls"]),
                            auc_un=roc_auc_score(g["true_faithful_ge50"], g["tr_bal_leads_univ"])))
    perc_s = pd.DataFrame(pc_rows).sort_values("auc_ex", ascending=True)
    yi = np.arange(len(perc_s))
    ax_in.barh(yi - 0.25, perc_s["auc_un"], height=0.24, color=GOLD, alpha=0.88)
    ax_in.barh(yi,        perc_s["auc_nn"], height=0.24, color=PLUM, alpha=0.88)
    ax_in.barh(yi + 0.25, perc_s["auc_ex"], height=0.24, color=TEAL, alpha=0.92)
    ax_in.set_yticks(yi); ax_in.set_yticklabels(perc_s["cancer"], fontsize=6.7)
    ax_in.set_xlim(0.75, 1.02); ax_in.set_xticks([0.8, 0.9, 1.0]); ax_in.tick_params(axis="x", labelsize=6.7)
    n_sw_tl = int(loco.groupby("signature")["tl_exact"].nunique().gt(1).sum())
    ax_in.set_title(f"Per-unseen-cancer AUC ({n_sw_tl}/140 switch tiers)", fontsize=6.9, fontweight="bold", pad=3)
    ax_in.spines["top"].set_visible(False); ax_in.spines["right"].set_visible(False); ax_in.set_facecolor("#FAFAFA")

    # ---- d: Pan-TCGA 8,577-tumor scale-aware calibration (strictly cancer-excluded ref on seen cancers!) ----
    ax_d = fig.add_subplot(gs[1, 1])
    cohorts_d = [
        ("10 seen carcinomas\n(cancer-excl. ref,\nn=4,052)", t30[(t30["group"] == "Epithelial_carcinoma") & (t30["seen_in_9sc"])]),
        ("12 unseen\ncarcinomas\n(n=3,109)",                t30[(t30["group"] == "Epithelial_carcinoma") & (~t30["seen_in_9sc"])]),
        ("7 unseen\nnon-epithelial\n(n=1,313)",             t30[(t30["group"] != "Epithelial_carcinoma") & (~t30["seen_in_9sc"])]),
    ]
    xd = np.arange(3)
    bw_d = 0.145
    bars_d = [
        ("sigorigin MedRatio (RSEM-CPM)", "rsem_medr_excl_lk", TEAL),
        ("sigorigin MedRatio (Len-TPM)",  "tpm_medr_excl_lk",  SBLUE),
        ("quanTIseq 1.22.0 (Len-TPM)",    "tpm_qseq_lk",       GOLD),
        ("quanTIseq 1.22.0 (RSEM-CPM)",   "rsem_qseq_lk",      "#C9B27C"),
        ("EPIC 1.1.7 mRNA (Len-TPM)",     "tpm_epic_mrna_lk",  RUST),
    ]
    for mi, (blbl, bcol, clr) in enumerate(bars_d):
        meds = [sub[bcol].median() for _, sub in cohorts_d]
        q25s = [sub[bcol].quantile(0.25) for _, sub in cohorts_d]
        q75s = [sub[bcol].quantile(0.75) for _, sub in cohorts_d]
        offs = (mi - 2.0) * bw_d
        ax_d.bar(xd + offs, meds, width=bw_d * 0.88, color=clr, alpha=0.90, edgecolor="white", lw=0.5, label=blbl, zorder=3)
        ax_d.errorbar(xd + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", lw=0.85, capsize=2.0, zorder=4)
        for xi, mv, qv in zip(xd + offs, meds, q75s):
            ax_d.text(xi, qv + 0.015, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                      color=DARK if mi in (2, 3) else clr)
    ax_d.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_d.set_xticks(xd); ax_d.set_xticklabels([c[0] for c in cohorts_d], fontsize=7.8)
    ax_d.set_ylim(-0.02, 1.22); ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_d.set_ylabel(r"Within-cancer Spearman $\rho$ vs 450K DNA-meth leukocyte")
    ax_d.set_title("d   Pan-TCGA scale-aware calibration (non-overlapping ref, n = 8,577)", loc="left", pad=8)
    ax_d.legend(loc="upper left", ncol=2, fontsize=6.2, frameon=True, framealpha=0.95, edgecolor="#DDDDDD", columnspacing=0.8)
    e22 = t30[t30["group"] == "Epithelial_carcinoma"]
    ne8 = t30[t30["group"] != "Epithelial_carcinoma"]
    p_tq = wilcoxon(e22["tpm_medr_excl_lk"], e22["tpm_qseq_lk"]).pvalue
    p_te = wilcoxon(e22["tpm_medr_excl_lk"], e22["tpm_epic_mrna_lk"]).pvalue
    p_rq = wilcoxon(e22["rsem_medr_excl_lk"], e22["rsem_qseq_lk"]).pvalue
    p_sp = mannwhitneyu(e22["rsem_medr_excl_med_epi"], ne8["rsem_medr_excl_med_epi"]).pvalue
    ax_d.text(0.99, 0.985,
              f"22 epi Len-TPM: MedR {e22['tpm_medr_excl_lk'].median():+.2f} vs qSeq {e22['tpm_qseq_lk'].median():+.2f} (P={p_tq:.3f})\n"
              f"vs EPIC {e22['tpm_epic_mrna_lk'].median():+.2f} (P={p_te:.1e}); RSEM: {e22['rsem_medr_excl_lk'].median():+.2f} vs {e22['rsem_qseq_lk'].median():+.2f} (P={p_rq:.4f})\n"
              f"Epi mass: 22 epi {100*e22['rsem_medr_excl_med_epi'].median():.1f}% vs 8 non-epi {100*ne8['rsem_medr_excl_med_epi'].median():.1f}% (P={p_sp:.1e})",
              transform=ax_d.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#CCCCCC", alpha=0.96))

    save_both(fig, "Figure_3")


# =====================================================================
# SUPPLEMENTARY FIGURE 19 (Extended panels from former Fig. 4):
#   NeutIFN-15 IMvigor210 ROC, Paired IFN-g-6 Contrast, 16-Patient Map,
#   Blood-Tumor Intrinsic Tracking, HNSCC CITE-seq & CRC GeoMx
# =====================================================================
def make_sfig_19():
    pv   = pd.read_csv(DATA / "clinical_reanalysis/published_vs_measured.tsv", sep="\t")
    ps   = pd.read_csv(DATA / "clinical_reanalysis/patient_scores.tsv", sep="\t")
    pa   = pd.read_csv(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_auc_and_paired_differences.tsv", sep="\t")
    re_  = pd.read_csv(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_random_effects.tsv", sep="\t")
    pool = re_[re_.omitted_study.eq("none")].set_index("measure")
    d1   = pd.read_excel(FS / "Figure_1.xlsx", sheet_name=None)
    d2   = pd.read_excel(FS / "Figure_2.xlsx", sheet_name="d lineage shares")
    gq   = pd.read_csv(NEW_A / "geomx_patient_quantitative.tsv", sep="\t")
    hn   = pd.read_csv(FS / "Figure_3cd_HNSCC_shares.tsv", sep="\t")

    def roc_fn(y, s):
        y = np.asarray(y).astype(int); s = np.asarray(s, float)
        thr = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
        tpr = [(s[y == 1] >= t).mean() for t in thr]; fpr = [(s[y == 0] >= t).mean() for t in thr]
        pos, neg = s[y == 1], s[y == 0]
        auc = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg))
        return np.array(fpr), np.array(tpr), auc

    fig = plt.figure(figsize=(18.4, 11.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, wspace=0.32, hspace=0.38, left=0.060, right=0.975, top=0.945, bottom=0.080)

    # a: IMvigor210 measured ROC
    ax = fig.add_subplot(gs[0, 0])
    m = ps[ps.study.eq("Mariathasan")]
    for col, c, lab, ls in [("Neut_IFN15", TEAL, "NeutIFN-15", "-"), ("IFNg_6", BLUE, "IFN-γ-6", "--")]:
        fpr, tpr, a = roc_fn(m.response_class, m[col])
        ax.plot(fpr, tpr, color=c, lw=1.9, ls=ls, label=f"{lab} (AUC {a:.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="#999", lw=1.0)
    ax.text(0.96, 0.30, "Published simulated\nprofile AUC: 0.968", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.5, color=RUST, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F4", ec=RUST, lw=0.7))
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1],
           xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(loc="lower right", fontsize=7.5, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("a   IMvigor210 measured patient ROC (n = 298)", loc="left", pad=8)

    # b: Paired difference NeutIFN-15 minus IFN-gamma-6 across 9 cohorts
    ax = fig.add_subplot(gs[0, 1])
    pre = pv[pv.timepoint.eq("PRE")].copy()
    pre["label"] = pre.study.replace({"Mariathasan": "IMvigor210"}) + " (" + pre.cancer + ")"
    sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values("measured_Neut_IFN15")
    d_pair = pa[pa.measure.eq("Neut_IFN15_minus_IFNg_6")].set_index("study")
    lab_s = {r.study: r.label.split(" (")[0] for _, r in sc.iterrows()}
    yy = np.arange(len(sc)) + 1.6
    for yv, st in zip(yy, sc.study):
        r = d_pair.loc[st]
        ax.errorbar(r.value, yv, xerr=[[r.value - r.ci_low], [r.ci_high - r.value]],
                    fmt="o", ms=5.0, color="#3F4A4F", mec="white", mew=0.5, elinewidth=1.2, capsize=0)
    p2 = pool.loc["Neut_IFN15_minus_IFNg_6"]
    ax.plot([p2.pi_low, p2.pi_high], [0, 0], color="#3F4A4F", lw=1.2)
    ax.add_patch(Polygon([[p2.ci_low, 0], [p2.pooled, 0.34], [p2.ci_high, 0], [p2.pooled, -0.34]], closed=True, fc="#3F4A4F", ec="none", zorder=3))
    ax.axhline(0.85, color="#B8BFC2", lw=0.8); ax.axvline(0, color="#999", ls=":", lw=0.9)
    ax.set(yticks=[0] + list(yy), yticklabels=["Summary (−0.036)"] + [lab_s[s] for s in sc.study],
           xlim=(-0.42, 0.42), xticks=[-0.4, -0.2, 0, 0.2, 0.4],
           xlabel="AUC difference (NeutIFN-15 − IFN-γ-6)")
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.75, yy[-1] + 0.75)
    ax.text(-0.40, yy[-1] + 0.55, "IFN-γ-6 higher", fontsize=7.2, color="#555", ha="left", va="center")
    ax.text(0.40, yy[-1] + 0.55, "NeutIFN-15 higher", fontsize=7.2, color="#555", ha="right", va="center")
    ax.set_title("b   Paired signature contrast across 9 cohorts (n = 819)", loc="left", pad=8)

    # c: Leading lineage tile map across 16 matched pairs
    ax = fig.add_subplot(gs[0, 2])
    df_top = d2.loc[d2.groupby(["cohort", "patient", "tissue"]).share.idxmax()]
    ax.set(xlim=(0, 18.5), ylim=(0, 4.4)); ax.axis("off")
    ax.set_title("c   Leading lineage across 16 matched blood–tumor pairs", loc="left", pad=8)
    fills = {"Neutrophil": TEAL, "Epithelial": RUST, "Other myeloid": BLUE}
    for cohort, y_base, title in [("CRC", 2.55, "CRC (n = 11)"), ("NSCLC", 0.95, "NSCLC (n = 5)")]:
        g = df_top[df_top.cohort.eq(cohort)].pivot(index="patient", columns="tissue", values="lineage").sort_index()
        ax.text(0.0, y_base + 1.15, title, fontweight="bold", fontsize=8.8, color=DARK)
        for site, dy, slab in [("blood", 0.65, "Blood"), ("tumor", 0.05, "Tumor")]:
            ax.text(0.0, y_base + dy + 0.18, slab, va="center", fontsize=8.2)
            for j, cell in enumerate(g[site]):
                col = fills[{"epithelial": "Epithelial", "myeloid": "Other myeloid"}.get(cell, cell)]
                ax.add_patch(Rectangle((3.2 + j * 1.32, y_base + dy), 1.05, 0.42, facecolor=col, edgecolor="white", lw=0.6))
    for j, (name, c) in enumerate(fills.items()):
        x = [0.2, 6.2, 11.8][j]
        ax.scatter(x + 0.25, 0.28, s=50, marker="s", color=c)
        ax.text(x + 0.85, 0.28, name, va="center", fontsize=8.0)

    # d: Intrinsic neutrophil blood vs tumor correlation
    ax = fig.add_subplot(gs[1, 0])
    pts = d1["e individual and fg"]
    ax.plot([2, 9.5], [2, 9.5], ls=":", color="0.55", lw=1.0)
    for co, col, mk in [("CRC", TEAL, "o"), ("NSCLC", BLUE, "s")]:
        z = pts.query("cohort==@co")
        r_v = spearmanr(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score).statistic
        ax.scatter(z.blood_IFN15_neut_score, z.tumor_IFN15_neut_score, s=42, c=col, marker=mk, edgecolor="black", lw=0.5,
                   label=f"{co} (n={len(z)}, ρ={r_v:.2f})")
    ax.set(xlim=(2, 9.5), ylim=(2, 9.5), xlabel="Blood neutrophil NeutIFN-15", ylabel="Tumor neutrophil NeutIFN-15")
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("d   Intrinsic neutrophil state covaries across sites", loc="left", pad=8)

    # e: HNSCC CITE-seq CD66b-high share (n=10)
    ax = fig.add_subplot(gs[1, 1])
    m_hn = hn.set_index("sample")[["cell_share", "RNA_share", "target_share"]] * 100
    for off, (_, row) in zip(np.linspace(-0.08, 0.08, len(m_hn)), m_hn.iterrows()):
        xs = np.array([0, 1, 2]) + off
        ax.plot(xs, row.to_numpy(float), color="#B7C0C6", lw=0.85, zorder=1)
        ax.scatter(xs, row.to_numpy(float), color=TEAL, edgecolors="white", lw=0.4, s=28, zorder=2)
    for x, yv in zip([0, 1, 2], m_hn.median().to_numpy(float)):
        ax.plot([x - 0.16, x + 0.16], [yv, yv], lw=2.2, color="#121517", zorder=6)
        y_off = 3.0 if x == 1 else 1.5
        ax.text(x, yv + y_off, f"{yv:.2f}%" if x == 2 else f"{yv:.1f}%", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", zorder=8,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86))
    ax.set(xlim=(-0.38, 2.38), ylim=(-1, 33), yticks=[0, 10, 20, 30], xticks=[0, 1, 2],
           xticklabels=["Barcodes", "All RNA", "NeutIFN-15\nRNA"], ylabel="CD66b-high share (%)")
    ax.set_title("e   HNSCC CITE-seq CD66b+ protein-gated share (n = 10)", loc="left", pad=8)

    # f: CRC GeoMx PanCK+ vs PanCK- (n=10)
    ax = fig.add_subplot(gs[1, 2])
    piv = gq.pivot(index="patient", columns="mask", values="median_mean_log2_q3")
    rho_g = spearmanr(piv["PanCK+"], piv["PanCK-"]).statistic
    ax.plot([3.6, 6.8], [3.6, 6.8], ls=":", color="#999", lw=1.0)
    det = gq[gq["mask"].eq("PanCK+")].set_index("patient")["genes_detected_in_at_least_one_region"]
    for p_id in piv.index:
        full15 = int(det.loc[p_id]) == 15
        ax.scatter(piv.loc[p_id, "PanCK-"], piv.loc[p_id, "PanCK+"], s=48, marker="o" if full15 else "^",
                   facecolor=RUST if full15 else GOLD, edgecolor="black", lw=0.6, zorder=3)
    ax.scatter([], [], s=38, marker="o", facecolor=RUST, edgecolor="black", lw=0.6, label="15/15 > LOQ (9/10)")
    ax.scatter([], [], s=38, marker="^", facecolor=GOLD, edgecolor="black", lw=0.6, label="14/15 > LOQ (1/10)")
    ax.text(0.04, 0.95, f"Spearman ρ = {rho_g:.2f}\nPanCK+ 4.81 vs PanCK− 5.14", transform=ax.transAxes, va="top", fontsize=7.8, fontweight="bold")
    ax.set(xlim=(3.7, 6.7), ylim=(3.6, 6.7), xticks=[4, 5, 6], yticks=[4, 5, 6],
           xlabel=r"Stromal (PanCK−) mean $\log_2(1+\mathrm{Q3})$", ylabel=r"Epithelial (PanCK+) mean $\log_2(1+\mathrm{Q3})$")
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("f   CRC GeoMx PanCK+/PanCK− full 15 genes (n = 10)", loc="left", pad=8)

    save_both(fig, "Supplementary_Figure_19")


# =====================================================================
# FIGURE 6 (NEW): End-to-End Case Study — NeutIFN-15 Provenance,
#   Clinical Benchmark (n = 819) & Companion Evaluation-Unit Gate
# =====================================================================
def make_figure_6(sim):
    pv   = pd.read_csv(DATA / "clinical_reanalysis/published_vs_measured.tsv", sep="\t")
    re_  = pd.read_csv(DATA / "clinical_and_mechanism_audit/clinical/pretreatment_random_effects.tsv", sep="\t")
    pool = re_[re_.omitted_study.eq("none")].set_index("measure")
    pcor = pd.read_csv(NEW_A / "pancohort_correlations.tsv", sep="\t")
    d1   = pd.read_excel(FS / "Figure_1.xlsx", sheet_name=None)
    paired = pd.read_csv(FS / "Figure_3b_CRC_lineage_shares.tsv", sep="\t")
    nuc    = pd.read_csv(FS / "Figure_3b_nuclear.tsv", sep="\t")
    vis    = pd.read_csv(_pick_dir(DATA / "spatial_validation/results", DATA / "spatial_validation") / "visium_section_summary.tsv", sep="\t").query('category == "epithelial singlet"').set_index("patient")
    runs = pd.read_csv(DATA / "open_group_simulation/open_group_runs.tsv", sep="\t")
    dobs = pd.read_csv(DATA / "clinical_and_mechanism_audit/mechanism/dependence_observed.tsv", sep="\t")

    fig = plt.figure(figsize=(18.6, 15.8))
    gs = gridspec.GridSpec(3, 2, figure=fig, wspace=0.28, hspace=0.38,
                           height_ratios=[0.95, 1.00, 1.25], left=0.068, right=0.972, top=0.960, bottom=0.062)

    # ---- a: Blood-to-tissue neutrophil share drop (31/31 pairs) + Equal-RNA counterfactual side-by-side ----
    ax_a_wrap = fig.add_subplot(gs[0, 0]); ax_a_wrap.axis("off")
    ax_a_wrap.set_title("a   NeutIFN-15 blood-to-tissue drop (31/31 pairs) & equal-RNA counterfactual", loc="left", pad=16)
    sgs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 0], wspace=0.34, width_ratios=[1.35, 0.78])
    ax_a = fig.add_subplot(sgs_a[0, 0])
    groups_b = [
        ("CRC\n(n=11)",            d1["b CRC source"].iloc[:, 1:3].to_numpy() * 100),
        ("NSCLC\n(n=5)",           d1["c NSCLC source"].iloc[:, 1:3].to_numpy() * 100),
        ("Bladder\n(CD45+, n=15)", d1["d bladder source"].iloc[:, 1:3].to_numpy() * 100),
    ]
    for i, (lbl, arr) in enumerate(groups_b):
        x0, x1 = i - 0.16, i + 0.16
        for r in arr:
            ax_a.plot([x0, x1], [r[0], r[1]], color="#A7B4B8", lw=0.85, zorder=1)
        ax_a.scatter(np.full(len(arr), x0), arr[:, 0], s=24, color=TEAL, edgecolor="white", lw=0.4, zorder=3, label="Blood" if i == 0 else None)
        ax_a.scatter(np.full(len(arr), x1), arr[:, 1], s=24, color=RUST, edgecolor="white", lw=0.4, zorder=3, label="Tumor / tissue" if i == 0 else None)
        ax_a.plot([x0 - 0.08, x0 + 0.08], [np.median(arr[:, 0])] * 2, color="black", lw=2.0, zorder=4)
        ax_a.plot([x1 - 0.08, x1 + 0.08], [np.median(arr[:, 1])] * 2, color="black", lw=2.0, zorder=4)
        ax_a.text(x0 - 0.09, np.median(arr[:, 0]), f"{np.median(arr[:,0]):.0f}%", ha="right", va="center", fontsize=6.7, fontweight="bold", color=TEAL,
                  bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86), zorder=6)
        ax_a.text(x1 + 0.09, np.median(arr[:, 1]), f"{np.median(arr[:,1]):.1f}%", ha="left", va="center", fontsize=6.7, fontweight="bold", color=RUST,
                  bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86), zorder=6)
    ax_a.set(xticks=[0, 1, 2], xticklabels=[g[0] for g in groups_b], xlim=(-0.58, 2.68), ylim=(-3, 108),
             yticks=[0, 25, 50, 75, 100], ylabel="Neutrophil share of NeutIFN-15 UMIs (%)")
    ax_a.legend(loc="upper left", fontsize=6.9, frameon=True, edgecolor="#DDDDDD")
    ax_a.set_title("Paired blood vs tissue (31/31)", fontsize=8.3, fontweight="bold", pad=4)

    ax_ai = fig.add_subplot(sgs_a[0, 1])
    for j, (group, shape, color) in enumerate([("Observed", "o", TEAL), ("RNA matched", "s", "#E1BF92")]):
        z = d1["e median and intervals"].query("quantity==@group").set_index("cohort").loc[["CRC", "NSCLC"]]
        med = z.median_difference_pp
        ax_ai.errorbar(np.arange(2) + [-0.14, 0.14][j], med, yerr=[med - z.lower_95_percentile_pp, z.upper_95_percentile_pp - med],
                       fmt=shape, color="black", mfc=color, ms=5.8, lw=1.35, capsize=2.8, label=group)
    ax_ai.axhline(0, color="0.55", ls=":", lw=0.9)
    ax_ai.set(xlim=(-0.45, 1.45), ylim=(-34, 92), xticks=[0, 1], xticklabels=["CRC", "NSCLC"], ylabel="Blood − tumor share (pp)")
    ax_ai.legend(loc="upper right", fontsize=6.8, frameon=True, edgecolor="#DDDDDD")
    ax_ai.set_title("Equal-RNA counterfactual", fontsize=8.3, fontweight="bold", pad=4)

    # ---- b: Intact solid-tissue spatial dominance (CRC Xenium vs digest + Visium HD full 15 genes) ----
    ax_b_wrap = fig.add_subplot(gs[0, 1]); ax_b_wrap.axis("off")
    ax_b_wrap.set_title("b   Intact solid-tissue spatial dominance rules out dissociation (Xenium + Visium HD)", loc="left", pad=16)
    sgs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.30, width_ratios=[1.12, 0.92])
    ax_b1 = fig.add_subplot(sgs_b[0, 0])
    authored = paired[paired.label_rule == "author"]
    for lineage, color, offset, lab in [("epithelium", RUST, -0.08, "Epithelial"), ("neutrophil", TEAL, 0.08, "Neutrophil")]:
        vals = authored.pivot(index="patient", columns="assay", values="fraction_from_" + lineage)[["Xenium", "BD_Rhapsody"]] * 100
        selected = nuc[(nuc.compartment == "nuclear") & (nuc.probe == "four_probes") &
                       (nuc.assignment == ("author_epithelium" if lineage == "epithelium" else "author_neutrophil"))].set_index("patient")
        vals.insert(0, "Nuclear", 100 * selected.share)
        for jit, (_, row) in zip(np.linspace(-0.04, 0.04, len(vals)), vals.iterrows()):
            xs = np.array([0, 1, 2]) + offset + jit
            ax_b1.plot(xs, row, color=color, lw=0.8, alpha=0.45)
            ax_b1.scatter(xs, row, color=color, s=18, edgecolor="white", lw=0.35, zorder=3)
        ax_b1.plot(np.array([0, 1, 2]) + offset, vals.median(), color=color, lw=2.3, marker="s", ms=5.2, mec="black", mew=0.6, zorder=5, label=lab)
    ax_b1.set(xlim=(-0.3, 2.3), ylim=(-3, 104), yticks=[0, 25, 50, 75, 100], xticks=[0, 1, 2],
              xticklabels=["Xenium\nnuclear", "Xenium\nall", "BD\nRhapsody"], ylabel="Share of 4-probe signal (%)")
    ax_b1.legend(loc="center left", bbox_to_anchor=(0.03, 0.30), fontsize=7.0, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")
    ax_b1.set_title("CRC Xenium vs digest (n = 10)", fontsize=8.3, fontweight="bold", pad=4)

    ax_b2 = fig.add_subplot(sgs_b[0, 1])
    for j, patient in enumerate(vis.index):
        v = 100 * vis.loc[patient, ["share_xenium4", "share_other11", "share_panel15"]].astype(float)
        ax_b2.plot(np.arange(3), v, marker=["s", "o", "^"][j], ms=5.8, lw=1.7, color=[BLUE, TEAL, RUST][j], label=patient.replace("CRC", ""))
    ax_b2.set(xticks=[0, 1, 2], xticklabels=["Xenium 4", "Other 11", "All 15"], xlim=(-0.3, 2.3), ylim=(0, 76),
              ylabel="Epithelial singlet counts (%)")
    ax_b2.legend(ncol=3, loc="lower center", frameon=True, fontsize=7.0, edgecolor="#DDDDDD")
    ax_b2.text(0.50, 0.96, "GeoMx: 9/10 all 15 > LOQ (ρ=0.90)\nHNSCC CITE-seq: 3.75% CD66b+",
               transform=ax_b2.transAxes, ha="center", va="top", fontsize=6.4, fontweight="bold", color=DARK,
               bbox=dict(boxstyle="round,pad=0.20", fc="#F8FAFC", ec="#DDDDDD", alpha=0.94))
    ax_b2.set_title("CRC Visium HD full 15 genes (n = 3)", fontsize=8.3, fontweight="bold", pad=4)

    # ---- c: Nine pretreatment cohorts forest plot (n=819) ----
    ax_c = fig.add_subplot(gs[1, 0])
    pre = pv[pv.timepoint.eq("PRE")].copy()
    pre["label"] = pre.study.replace({"Mariathasan": "IMvigor210"}) + " (" + pre.cancer + ")"
    sc = pre[np.isfinite(pre.measured_Neut_IFN15)].sort_values("measured_Neut_IFN15")
    ys = np.arange(len(sc)) + 1.6
    for yv, (_, r) in zip(ys, sc.iterrows()):
        ax_c.plot([r.measured_Neut_IFN15, r.published_Neut_IFN15], [yv, yv], color="#D5DADC", lw=1.5, zorder=1)
        ax_c.errorbar(r.measured_Neut_IFN15, yv,
                      xerr=[[r.measured_Neut_IFN15 - r.ci_low_Neut_IFN15], [r.ci_high_Neut_IFN15 - r.measured_Neut_IFN15]],
                      fmt="o", ms=5.2, color=TEAL, mec="white", mew=0.5, elinewidth=1.2, capsize=0, zorder=3)
        ax_c.scatter(r.published_Neut_IFN15, yv, marker="D", s=28, facecolor="white", edgecolor="#111111", lw=1.1, zorder=4)
        ax_c.text(1.135, yv, f"{int(r.n_patients)}", va="center", ha="right", fontsize=7.5, color="#444")
    p = pool.loc["Neut_IFN15"]
    ax_c.plot([p.pi_low, p.pi_high], [0, 0], color=TEAL, lw=1.3, zorder=2)
    ax_c.add_patch(Polygon([[p.ci_low, 0], [p.pooled, 0.34], [p.ci_high, 0], [p.pooled, -0.34]], closed=True, fc=TEAL, ec="none", zorder=3))
    ax_c.axhline(0.85, color="#B8BFC2", lw=0.8)
    ax_c.text(1.135, 0, "819", va="center", ha="right", fontsize=7.6, fontweight="bold", color=DARK)
    ax_c.axvline(0.5, color="#999", ls=":", lw=0.9)
    ax_c.set(yticks=[0] + list(ys), yticklabels=["Summary (0.594)"] + list(sc.label),
             xlim=(0.20, 1.15), xticks=[0.2, 0.4, 0.6, 0.8, 1.0],
             xlabel="NeutIFN-15 AUC (responders vs nonresponders)")
    ax_c.set_ylim(-0.75, ys[-1] + 0.75)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    ax_c.text(1.135, ys[-1] + 0.60, "n", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color="#444")
    ax_c.scatter([], [], marker="D", s=24, facecolor="white", edgecolor="black", lw=1.0, label="Published simulated (med gap 0.405)")
    ax_c.errorbar([], [], xerr=[], fmt="o", ms=5, color=TEAL, label="Measured patients (95% CI)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=6.9, frameon=True, edgecolor="#DDDDDD")
    ax_c.text(0.02, 0.96, "Paired vs IFN-γ-6: −0.036\n(95% CI −0.102 to +0.030; SFig. 19)",
              transform=ax_c.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color=DARK,
              bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CCCCCC", alpha=0.94))
    ax_c.set_title("c   Nine pretreatment immunotherapy cohorts (n = 819): measured vs published simulated AUC", loc="left", pad=8)

    # ---- d: Nine-cohort bulk correlates (n=819) ----
    ax_d = fig.add_subplot(gs[1, 1])
    rows_c = [
        ("ISG_RS", "ISG.RS (38 genes)"),
        ("ISG_RS_disjoint", "ISG.RS (disjoint)"),
        ("IFNG_GS_disjoint", "IFNG.GS (disjoint)"),
        ("IFNg_6", "IFN-γ-6"),
        ("NeuAbundance", "Neutrophil abundance"),
    ]
    rng = np.random.default_rng(7)
    ax_d.axvline(0, color="#999", ls=":", lw=0.9)
    for i, (k, l) in enumerate(rows_c[::-1]):
        sub = pcor[pcor.comparator.eq(k)]
        imv = sub[sub.study.eq("Mariathasan")].rho.iloc[0]
        oth = sub[sub.study.ne("Mariathasan")].rho.values
        ax_d.scatter(oth, i + rng.uniform(-0.14, 0.14, len(oth)), s=28, facecolor=BLUE, edgecolor="white", lw=0.4, alpha=0.88, zorder=3)
        ax_d.scatter(imv, i, s=44, marker="D", facecolor=TEAL, edgecolor="white", lw=0.5, zorder=4)
        med = float(sub.rho.median())
        ax_d.plot([med, med], [i - 0.26, i + 0.26], color="black", lw=1.9, zorder=5)
        ax_d.text(1.03, i, f"{med:.2f}", va="center", ha="left", fontsize=8.0, color=DARK, fontweight="bold")
    ax_d.scatter([], [], s=28, facecolor=BLUE, edgecolor="white", label="8 other clinical cohorts")
    ax_d.scatter([], [], s=38, marker="D", facecolor=TEAL, edgecolor="white", label="IMvigor210 (n = 298)")
    ax_d.set(yticks=range(len(rows_c)), yticklabels=[l for _, l in rows_c[::-1]],
             xlim=(-0.30, 1.18), xticks=[-0.25, 0, 0.5, 1.0],
             xlabel="Within-cohort Spearman ρ with bulk NeutIFN-15")
    ax_d.set_xticklabels(["−0.25", "0", "0.5", "1.0"])
    ax_d.set_ylim(-0.6, len(rows_c) - 0.3)
    ax_d.legend(loc="upper left", fontsize=7.4, frameon=True, edgecolor="#DDDDDD")
    ax_d.text(1.03, len(rows_c) - 0.42, "Med.", ha="left", va="bottom", fontsize=7.5, color="#555", fontweight="bold")
    ax_d.set_title("d   Bulk NeutIFN-15 tracks resistance-associated ISG.RS rather than neutrophil abundance", loc="left", pad=8)

    # ---- e: Companion evaluation-unit gate — 18 representative flagship signatures across all 6 domains ----
    ax_e = fig.add_subplot(gs[2, 0])
    KEEP18 = [
        "Bagaev_Proliferation_rate", "NeuMap_hPreNeu_cycle_top20", "IFN-gamma-6",
        "Chu2023_CD8_Tstr_HSP", "NeutIFN-15", "ISG.RS", "Fibroblast S05",
        "Bagaev_T_cells", "TLS / B-cell", "Bagaev_Macrophages", "Jiang2018_TIDE_MDSC",
        "3CA_Mac_MP7_StressHSP", "Danaher_Neutrophils", "Zhang2022_NETs_19",
        "Bagaev_Neutrophil_signature", "Fibroblast S03", "Bagaev_CAF", "Bagaev_EMT_signature",
    ]
    PRETTY18 = {
        "Bagaev_Proliferation_rate": "Bagaev Proliferation", "NeuMap_hPreNeu_cycle_top20": "NeuMap hPreNeu-cycle",
        "IFN-gamma-6": "IFN-γ-6 (Ayers)", "Chu2023_CD8_Tstr_HSP": "Chu CD8 Tstr (HSP)",
        "NeutIFN-15": "NeutIFN-15", "ISG.RS": "Benci ISG.RS", "Fibroblast S05": "EcoTyper Fib S05",
        "Bagaev_T_cells": "Bagaev T cells*", "TLS / B-cell": "Curated TLS / B-cell*",
        "Bagaev_Macrophages": "Bagaev Macrophages", "Jiang2018_TIDE_MDSC": "Jiang TIDE MDSC",
        "3CA_Mac_MP7_StressHSP": "3CA Mac Stress/HSP", "Danaher_Neutrophils": "Danaher Neutrophils",
        "Zhang2022_NETs_19": "Zhang NETs-19", "Bagaev_Neutrophil_signature": "Bagaev Neutrophil",
        "Fibroblast S03": "EcoTyper Fib S03", "Bagaev_CAF": "Bagaev CAF", "Bagaev_EMT_signature": "Bagaev EMT",
    }
    sim18 = sim[sim["signature"].isin(KEEP18)].sort_values("meas_logz_auc", ascending=True).reset_index(drop=True)
    y18 = np.arange(len(sim18))
    ax_e.axvspan(0.0, 0.10, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_e.axvspan(0.90, 1.00, color="#FDE2E4", alpha=0.55, zorder=0)
    ax_e.axvline(0.50, color="#777777", ls="--", lw=1.0, zorder=1)
    for i, r in sim18.iterrows():
        ax_e.plot([r["meas_logz_auc"], r["lg_est_se_indep"]], [i, i], color=RUST, alpha=0.45, lw=1.4, zorder=2)
    ax_e.scatter(sim18["nb_est_cv_indep"], y18, s=26, marker="s", color=GOLD, alpha=0.88, edgecolors="#8A5A00", lw=0.4, zorder=3, label="Group-sim (1× NB GSVA)*")
    ax_e.scatter(sim18["lg_est_se_indep"], y18, s=38, marker="^", color=RUST, edgecolors="#6A040F", lw=0.5, zorder=4, label="Group-sim (log-Gauss, est SE)")
    ax_e.scatter(sim18["lg_pat_cov_dep"],  y18, s=34, marker="D", color=TEAL, edgecolors="white", lw=0.4, zorder=5, label="Restored patient var + cov")
    ax_e.scatter(sim18["meas_logz_auc"],   y18, s=46, marker="o", facecolors="none", edgecolors="#111111", lw=1.25, zorder=6, label="Measured patient AUC")
    ax_e.set_yticks(y18); ax_e.set_yticklabels([PRETTY18[s] for s in sim18["signature"]], fontsize=7.6)
    for lo, sn in zip(ax_e.get_yticklabels(), sim18["signature"]):
        if sn in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20"):
            lo.set_fontweight("bold")
    ax_e.set_xlim(-0.04, 1.04)
    ax_e.set_xlabel("ROC AUC in IMvigor210 (n = 298; 32 seeds; full 32 signatures in SFig. 18)")
    ax_e.set_title("e   Companion evaluation-unit gate: two-sided response-group simulation collapse", loc="left", pad=8)
    ax_e.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.95, edgecolor="#DDDDDD")
    ax_e.text(0.02, 0.98,
              "Full 32-sig benchmark (SFig. 18):\n"
              "Log-Gauss: 27/32 ≤0.10 or ≥0.90\n"
              "NB-GSVA: 15/32 (21/32 at 0.15/0.85)\n"
              "Restored med |err| = 0.0046",
              transform=ax_e.transAxes, fontsize=6.6, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.94))

    # ---- f: Eq. (2) Phi(z) across 270 label designs + 32-seed covariance-restoration inset ----
    ax_f = fig.add_subplot(gs[2, 1])
    q = runs[(runs.level == "bulk") & (runs.dispersion == "estimate")]
    cols = {"permutation": "#B9C1C4", "size_scan": BLUE, "assigned_bulk_AUC": GOLD, "observed": "#D62728"}
    labs = {"permutation": "Permutation (199)", "size_scan": "Subsample", "assigned_bulk_AUC": "Known AUC", "observed": "Observed"}
    mks  = {"permutation": "o", "size_scan": "^", "assigned_bulk_AUC": "s", "observed": "D"}
    zz = np.linspace(-4, 9, 400); ax_f.plot(zz, norm.cdf(zz), color="black", lw=1.4, zorder=1, label=r"Eq. (2) $\Phi(z)$")
    for an in ["permutation", "size_scan", "assigned_bulk_AUC", "observed"]:
        w = q[q.analysis == an]
        ax_f.scatter(w.z_fixed, w.auc_NeutIFN15, s=18 if an != "observed" else 48, color=cols[an], marker=mks[an], lw=0, label=labs[an], zorder=4 if an == "observed" else 2)
    ax_f.axhline(0.5, color="#999", ls=":", lw=0.8); ax_f.axvline(0, color="#999", ls=":", lw=0.8)
    rho_z = spearmanr(q.z_fixed, q.auc_NeutIFN15, nan_policy="omit")[0]
    ax_f.text(0.03, 0.96, rf"270 IMvigor210 designs: Spearman $\rho = {rho_z:.2f}$" + "\n199 null permutations span [0.001, 1.000]",
              transform=ax_f.transAxes, va="top", ha="left", fontsize=7.2, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.94))
    ax_f.set(xlim=(-4, 9), ylim=(-0.03, 1.05), yticks=[0, 0.25, 0.5, 0.75, 1], xticks=[-4, 0, 4, 8],
             xlabel="Welch z of measured group means", ylabel="Simulated AUC (estimate CV)")
    ax_f.legend(loc="center left", bbox_to_anchor=(0.01, 0.66), fontsize=6.6, frameon=True, edgecolor="#DDDDDD")
    ax_f.set_title("f   Group-mean precision scaling (Eq. 2) & covariance-restored recovery", loc="left", pad=8)

    # Inset: 32-seed observed-label covariance restoration
    ax_fi = ax_f.inset_axes([0.50, 0.09, 0.48, 0.44])
    rng3 = np.random.default_rng(3)
    pos, ticks = 0, []
    for disp, c in [("patient", LRUST), ("estimate", RUST)]:
        for arm, fc in [("independent", c), ("all_gene_rank", "white")]:
            v = dobs[(dobs.dispersion == disp) & (dobs.arm == arm)].auc.values
            ax_fi.scatter(np.full(len(v), pos) + rng3.uniform(-0.14, 0.14, len(v)), v, s=11, facecolor=fc, edgecolor=c, lw=0.7, zorder=3)
            ax_fi.plot([pos - 0.25, pos + 0.25], [np.median(v)] * 2, color="black", lw=1.4, zorder=4)
            ax_fi.text(pos, np.median(v) + 0.035, f"{np.median(v):.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
            ticks.append((pos, "Ind." if arm == "independent" else "Cov.")); pos += 1
        pos += 0.45
    ax_fi.axhline(0.577, color=TEAL, lw=1.1, ls="--")
    ax_fi.text(3.8, 0.545, "Measured 0.577", color=TEAL, fontsize=6.0, fontweight="bold", ha="right", va="top")
    ax_fi.set(xticks=[t for t, _ in ticks], ylim=(0.47, 1.07), yticks=[0.5, 0.75, 1.0], xlim=(-0.5, 3.9))
    ax_fi.set_xticklabels([l for _, l in ticks], fontsize=6.2); ax_fi.tick_params(axis="y", labelsize=6.2)
    ax_fi.set_title("Restoring dispersion & covariance (Pat. | Est. CV)", fontsize=6.4, fontweight="bold", pad=2)
    ax_fi.set_facecolor("#FAFAFA"); ax_fi.spines["top"].set_visible(False); ax_fi.spines["right"].set_visible(False)

    save_both(fig, "Figure_6")


# =====================================================================
# FIGURE 4 (NEW — promoted & expanded from former Fig. 6c-f):
#   Limits of Remediation: Strict Fold-Specific Pruning & BayesPrism 2.2.3
# =====================================================================
def make_figure_4():
    from scipy.stats import wilcoxon, mannwhitneyu
    pr_sum = pd.read_csv(PAN / "pruning_strict_summary.tsv", sep="\t")
    pr_val = pd.read_csv(PAN / "loco_pruning_multimodal_validation.tsv", sep="\t")
    pr_gmx = pd.read_csv(PAN / "loco_geomx_pruning_validation.tsv", sep="\t")
    dec_g  = pd.read_csv(PAN / "granulocyte_tumors_deconv_bayesprism.tsv", sep="\t")
    dec_b  = pd.read_csv(PAN / "brca24_physical_bulk_deconv_bayesprism.tsv", sep="\t")

    fig = plt.figure(figsize=(18.6, 13.4))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25, width_ratios=[1.10, 1.00],
                               left=0.205, right=0.968, top=0.945, bottom=0.525)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.24, left=0.068, right=0.968, top=0.415, bottom=0.070)

    # ---- a: Strict zero-leakage fold-specific pruning & within-parent correlation screen (n = 65) ----
    ax_c = fig.add_subplot(gs_top[0, 0])
    pr_map = pr_sum.set_index("signature")
    HERO_PRUNE = [
        ("Monocyte/macrophage S05",    "EcoTyper Mono/Mac S05",           "state"),
        ("3CA_B_MP5_Bcells1",          "3CA B-cells1",                    "state"),
        ("3CA_CD8_MP10_HSP",           "3CA CD8 HSP",                     "state"),
        ("3CA_Mac_MP4_IFN",            "3CA Mac IFN",                     "state"),
        ("3CA_Mac_MP7_StressHSP",      "3CA Mac Stress/HSP",              "state"),
        ("3CA_Fib_MP8_Myofib",         "3CA Fib Myofib",                  "state"),
        ("3CA_Fib_MP20_MHCII",         "3CA Fib MHCII (7/7 HLA†)",        "state_warn"),
        ("Zhang2022_NETs_19",          "Zhang NETs-19*",                  "state"),
        ("Senbabaoglu_NK_cells",       "Senbabaoglu NK (4/4 SKCM ↑)",     "collapse"),
        ("Jiang2018_TIDE_Tex",         "Jiang TIDE Tex",                  "collapse"),
        ("Fibroblast S01",             "EcoTyper Fib S01",                "collapse"),
        ("Bagaev_Granulocyte_traffic", "Bagaev Gran. traffic*",           "collapse"),
        ("NeuMap_hIFN_top20",          "NeuMap hIFN* (still RED)",        "red"),
        ("NeutIFN-15",                 "NeutIFN-15* (<5g core)",          "none"),
        ("Fibroblast S05",             "EcoTyper Fib S05 (no core)",      "none"),
        ("Chu2023_CD8_Tstr_HSP",       "Chu CD8 Tstr-HSP (no core)",      "none"),
        ("3CA_Fib_MP6_CellCycle",      "3CA Fib CellCycle (no core)",     "none"),
    ]
    y_p = np.arange(len(HERO_PRUNE))[::-1]
    ax_c.axvline(50, color=GREEN, ls="--", lw=1.1, alpha=0.75)
    for yd in [8.5, 4.5, 3.5]:
        ax_c.axhline(yd, color="#CCCCCC", ls=":", lw=1.0)
    CAT_COL = {"state": TEAL, "state_warn": SBLUE, "collapse": AMBER, "red": RUST, "none": "#9B2226"}
    yt_labels = []
    for idx_row, (sig_k, base_lbl, cat) in enumerate(HERO_PRUNE):
        yy = y_p[idx_row]; row = pr_map.loc[sig_k]
        no_g = int(row["n_orig"])
        nk_g = float(row["med_fold_kept"])
        nk_s = f"{nk_g:.0f}" if abs(nk_g - round(nk_g)) < 0.05 else f"{nk_g:.1f}"
        yt_labels.append(f"{base_lbl} ({no_g}→{nk_s}g)")
        o_v = 100.0 * float(row["orig_pct_leads_paired"])
        p_v = 100.0 * float(row["pruned_pct_leads_paired"]) if pd.notna(row["pruned_pct_leads_paired"]) else np.nan
        ax_c.scatter([o_v], [yy], s=44, facecolors="white", edgecolors="#555555", lw=1.3, zorder=5)
        col_arr = CAT_COL[cat]
        if cat != "none" and np.isfinite(p_v):
            ax_c.annotate("", xy=(p_v, yy), xytext=(o_v, yy),
                          arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.35", color=col_arr, lw=1.8), zorder=4)
            ax_c.scatter([p_v], [yy], s=48, color=col_arr, edgecolors="white", lw=0.6, zorder=6)
            if cat == "state":
                r_dr = float(row["strict_rho_drop"])
                tag_txt = f"+{p_v - o_v:.0f} pp (ρ={r_dr:.2f})"
            elif cat == "state_warn":
                tag_txt = f"+{p_v - o_v:.0f} pp (HLA†)"
            elif cat == "collapse":
                r_dr = float(row["strict_rho_drop"])
                r_pt = float(row["strict_rho_part_050"])
                tag_txt = f"+{p_v - o_v:.0f} pp ({r_dr:+.2f}/{r_pt:.2f})"
            else:
                tag_txt = f"+{p_v - o_v:.0f} pp"
            ax_c.text(max(o_v, p_v) + 1.8, yy, tag_txt, va="center", ha="left", fontsize=6.6, fontweight="bold", color=col_arr,
                      bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=7)
        else:
            ax_c.scatter([o_v], [yy], s=50, marker="x", color=col_arr, lw=1.6, zorder=6)
            ax_c.text(o_v + 2.5, yy, "No core (<5 genes ≥3×)", va="center", ha="left", fontsize=6.8, color=col_arr, style="italic")

    ax_c.set_yticks(y_p); ax_c.set_yticklabels(yt_labels, fontsize=7.4)
    for lo, (sk, _, cat) in zip(ax_c.get_yticklabels(), HERO_PRUNE):
        if sk in ("3CA_CD8_MP10_HSP", "3CA_Fib_MP20_MHCII", "Senbabaoglu_NK_cells", "NeutIFN-15", "Fibroblast S05"):
            lo.set_fontweight("bold")
    ax_c.set_xlim(-3, 124)
    ax_c.set_xlabel("Out-of-cancer tumors where named parent leads Shapley (%)")
    n_pass = int((pr_sum["strict_class"] == "Pass_within_parent_corr_screen").sum())
    n_pass50 = int(((pr_sum["strict_class"] == "Pass_within_parent_corr_screen") & (pr_sum["pruned_pct_leads_paired"] >= 0.5)).sum())
    n_fail = int((pr_sum["strict_class"] == "Fail_within_parent_corr_screen").sum())
    n_red  = int((pr_sum["strict_class"] == "Still_RED_rare_lineage").sum())
    n_none = int((pr_sum["strict_class"] == "Unrescuable_no_core").sum())
    n_pure = int((pr_sum["strict_class"] == "Already_pure_rare_anchor").sum())
    ax_c.set_title(f"a   Strict fold-specific LOCO pruning & correlation screen (n = {len(pr_sum)})", loc="left", pad=8)
    leg_p = [
        Line2D([0], [0], color=TEAL,  lw=2.2, label=f"Pass corr. screen ({n_pass}/{len(pr_sum)}; {n_pass50} ≥50% leads; †check canonical)"),
        Line2D([0], [0], color=AMBER, lw=2.2, label=f"Fail corr. screen ({n_fail}/{len(pr_sum)}; ρ_drop<0.30 or ρ_part<0.50)"),
        Line2D([0], [0], color=RUST,  lw=2.2, label=f"Still-RED rare-lineage ({n_red}/{len(pr_sum)})"),
        Line2D([0], [0], marker="x", color="#9B2226", ls="none", ms=6, label=f"No core <5g ≥3× ({n_none}/{len(pr_sum)}) [+{n_pure} pure rare anchors]"),
    ]
    ax_c.legend(handles=leg_p, loc="lower right", fontsize=6.2, frameon=True, framealpha=0.95, edgecolor="#CCCCCC")

    # ---- b: Independent 4-modality purification of pruned cores (n=22, 100% CLI parity) ----
    ax_d = fig.add_subplot(gs_top[0, 1]); ax_d.axis("off")
    ax_d.set_title(f"b   Independent multi-modal purification of out-of-cancer pruned cores (n = {len(pr_val)})", loc="left", pad=20)
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_top[0, 1], hspace=0.52, wspace=0.36)

    def paired_panel(sub_ax, orig_v, prun_v, title, ylabel, good_dir="up", ylim=None):
        mask = np.isfinite(orig_v) & np.isfinite(prun_v)
        ov, pv = orig_v[mask], prun_v[mask]
        p_w = wilcoxon(ov, pv).pvalue
        for a, b in zip(ov, pv):
            col = TEAL if ((b > a and good_dir == "up") or (b < a and good_dir == "down")) else RUST
            sub_ax.plot([0, 1], [a, b], color=col, alpha=0.42, lw=1.05, zorder=2)
        sub_ax.scatter(np.zeros(len(ov)), ov, s=22, color="#666666", alpha=0.8, zorder=3)
        sub_ax.scatter(np.ones(len(pv)),  pv, s=24, color=TEAL, alpha=0.88, zorder=4)
        m0, m1 = np.median(ov), np.median(pv)
        sub_ax.plot([0, 1], [m0, m1], color="#111111", lw=2.4, marker="D", markersize=5.5, zorder=6)
        sub_ax.text(-0.07, m0, f"{m0:.2f}", ha="right", va="center", fontsize=7.5, fontweight="bold", color="#222222")
        sub_ax.text(1.07,  m1, f"{m1:.2f}", ha="left",  va="center", fontsize=7.5, fontweight="bold", color="#005F73")
        sub_ax.set_xticks([0, 1]); sub_ax.set_xticklabels(["Unpruned", "LOCO-pruned"], fontsize=7.9)
        sub_ax.set_xlim(-0.42, 1.44)
        if ylim: sub_ax.set_ylim(*ylim)
        sub_ax.set_ylabel(ylabel, fontsize=7.7); sub_ax.set_title(title, fontsize=8.4, fontweight="bold", pad=4)
        sub_ax.text(0.5, 0.96, rf"$P = {fmt_p(p_w)}$", transform=sub_ax.transAxes, ha="center", va="top", fontsize=7.4, fontweight="bold", color=GREEN,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.9))
        sub_ax.spines["top"].set_visible(False); sub_ax.spines["right"].set_visible(False)

    ne_v = pr_val[pr_val["named_parent"] != "epithelial"]
    paired_panel(fig.add_subplot(sub_gs[0, 0]), ne_v["depmap_orig_log2"].values, ne_v["depmap_pruned_log2"].values,
                 f"DepMap 889 epi lines (n = {len(ne_v)})", r"Mean $\log_2(1+\mathrm{TPM})$ (↓ better)", "down", (-0.3, 6.8))
    ne_g = pr_gmx[pr_gmx["named_parent"] != "epithelial"]
    paired_panel(fig.add_subplot(sub_gs[0, 1]), ne_g["orig_panck_diff_pct"].values, ne_g["pruned_panck_diff_pct"].values,
                 f"CRC GeoMx no-CRC (n = {len(ne_g)})", "PanCK+ − PanCK− pct (↓ better)", "down", (-0.33, 0.08))
    paired_panel(fig.add_subplot(sub_gs[1, 0]), pr_val["imv_anchor_orig_rho"].values, pr_val["imv_anchor_pruned_rho"].values,
                 f"IMvigor210 no-Bladder (n = {pr_val['imv_anchor_pruned_rho'].notna().sum()})", r"Anchor tracking $\rho$ (↑ better)", "up", (0.15, 1.05))
    n_br_v = int((pr_val["brca24_bulk_orig_rho"].notna() & pr_val["brca24_bulk_pruned_rho"].notna()).sum())
    paired_panel(fig.add_subplot(sub_gs[1, 1]), pr_val["brca24_bulk_orig_rho"].values, pr_val["brca24_bulk_pruned_rho"].values,
                 f"BRCA24 bulk no-Breast (n = {n_br_v})", r"Physical bulk vs sc $f_c$ $\rho$ (↑ better)", "up", (-0.45, 0.78))

    # ---- c: UNIFIED BayesPrism 2.2.3 & reference deconvolution recovery (n = 264 LOCO) ----
    ax_e = fig.add_subplot(gs_bot[0, 0])
    tier_ord = ["GREEN", "AMBER", "RED"]
    methods_e = [
        ("par_epi_direct",   "Direct bulk (unified mask)",     "#7F8C8D"),
        ("par_epi_bp_upd",   "BayesPrism 2.2.3 (Gibbs+upd ψ)", TEAL),
        ("par_epi_refpost",  "RefPost (fixed ref)",            SBLUE),
        ("par_epi_subhires", "SubHiRes (zero-scRNA f)",        PLUM),
    ]
    xe = np.arange(len(tier_ord)); bw = 0.19
    for mi, (col, lbl, clr) in enumerate(methods_e):
        meds, q25s, q75s = [], [], []
        for t in tier_ord:
            vals = dec_g.loc[dec_g["tl"] == t, col].dropna().values
            meds.append(np.median(vals)); q25s.append(np.quantile(vals, 0.25)); q75s.append(np.quantile(vals, 0.75))
        offs = (mi - 1.5) * bw
        ax_e.bar(xe + offs, meds, width=bw * 0.90, color=clr, alpha=0.88, edgecolor="white", lw=0.6, label=lbl, zorder=3)
        ax_e.errorbar(xe + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", elinewidth=0.9, capsize=2.2, zorder=4)
        for xi, mv, qv in zip(xe + offs, meds, q75s):
            ax_e.text(xi, qv + 0.022, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=clr if mi > 0 else "#444444")
    ax_e.axhline(0, color="#666666", ls=":", lw=0.9)
    gg, gr = dec_g[dec_g["tl"] == "GREEN"], dec_g[dec_g["tl"] == "RED"]
    p_bp_gr   = mannwhitneyu(gg["par_epi_bp_upd"], gr["par_epi_bp_upd"]).pvalue
    p_gain_gr = mannwhitneyu(gg["gain_bp_upd_vs_direct"], gr["gain_bp_upd_vs_direct"]).pvalue
    p_abs_gr  = mannwhitneyu(gg["abs_bleed_bp_upd"], gr["abs_bleed_bp_upd"]).pvalue
    r_eq_bp, p_eq_bp = spearmanr(dec_g["med_mol_share"], dec_g["par_epi_bp_upd"])
    ax_e.plot([0 - 0.5*bw, 0 - 0.5*bw, 2 - 0.5*bw, 2 - 0.5*bw], [1.03, 1.07, 1.07, 1.03], color=TEAL, lw=1.2)
    ax_e.text(1 - 0.5*bw, 1.085, rf"$P = {fmt_p(p_bp_gr)}$", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)
    n_t = [int((dec_g["tl"] == t).sum()) for t in tier_ord]
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([f"{t} (n={n})\n|bleed|: {dec_g.loc[dec_g['tl']==t,'abs_bleed_bp_upd'].median():.2f} (signed {dec_g.loc[dec_g['tl']==t,'bleed_epi_bp_upd'].median():+.2f})"
                          for t, n in zip(tier_ord, n_t)], fontsize=7.4)
    ax_e.set_ylim(-0.04, 1.48); ax_e.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_e.set_ylabel(r"Partial $\rho$ (parent intrinsic state | epi state)")
    ax_e.set_title("c   Unified BayesPrism 2.2.3 & reference deconvolution recovery (n = 264 LOCO)", loc="left", pad=8)
    ax_e.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), fontsize=6.4, frameon=True, framealpha=0.95, edgecolor="#DDDDDD", ncol=2, columnspacing=0.8, handletextpad=0.45)
    ax_e.text(0.99, 0.985,
              rf"Eq. (1) vs BayesPrism 2.2.3: $\rho = {r_eq_bp:+.3f}$ ($P = {fmt_p(p_eq_bp)}$)" + "\n"
              rf"Unified paired gain: G ${gg['gain_bp_upd_vs_direct'].median():+.2f}$ vs R ${gr['gain_bp_upd_vs_direct'].median():+.2f}$ ($P = {fmt_p(p_gain_gr)}$)" + "\n"
              rf"Abs. bleed $|\rho(X,E|P)|$: G {gg['abs_bleed_bp_upd'].median():.2f} vs R {gr['abs_bleed_bp_upd'].median():.2f} ($P = {fmt_p(p_abs_gr)}$)",
              transform=ax_e.transAxes, fontsize=6.2, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#DDDDDD", alpha=0.95))

    # ---- d: Neutrophil BayesPrism 2.2.3 recovery (18 sigs, per-cohort honest bleed) + BRCA24 |bleed| inset ----
    ax_f = fig.add_subplot(gs_bot[0, 1])
    neut_d = dec_g[dec_g["named_parent"] == "Neutrophil"].groupby("signature")[
        ["med_mol_share", "par_epi_direct", "par_epi_bp_upd", "abs_bleed_direct", "abs_bleed_bp_upd"]
    ].median().reset_index()
    ax_f.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_f.axvline(20, color=RUST, ls="--", lw=1.0, alpha=0.7)
    ax_f.axvline(50, color=GREEN, ls="--", lw=1.0, alpha=0.7)
    for _, r in neut_d.iterrows():
        xm = 100.0 * r["med_mol_share"]
        y0, y1 = r["par_epi_direct"], r["par_epi_bp_upd"]
        clr = GREEN if xm >= 50 else (GOLD if xm >= 20 else RUST)
        ax_f.plot([xm, xm], [y0, y1], color=clr, lw=1.5, alpha=0.75, zorder=3)
        ax_f.scatter([xm], [y0], s=28, facecolors="white", edgecolors="#555555", lw=1.1, zorder=4)
        ax_f.scatter([xm], [y1], s=46, color=clr, edgecolors="white", lw=0.6, zorder=5)
    calls_f = {
        "Bagaev_Neutrophil_signature": ("Bagaev Neutrophil (+0.30→+0.77)\nCRC +0.34, NSCLC −0.35 (|ρ| 0.34)", (62, 0.85), "center"),
        "Danaher_Neutrophils":         ("Danaher (+0.09→+0.49)\nCRC −0.12, NSCLC +0.37",                     (64, 0.61), "center"),
        "NeutIFN-15":                  ("NeutIFN-15 (6.2%)\nbleed +0.68→+0.65 (no relief)",                  (20, 0.72), "left"),
        "NeuMap_hPreNeu_cycle_top20":  ("NeuMap hPreNeu (0.1%)\n+0.03; bleed +0.77→+0.71",                   (18, -0.25), "left"),
    }
    nm_map = neut_d.set_index("signature")
    for sk, (lbl, (xt, yt), ha) in calls_f.items():
        if sk not in nm_map.index: continue
        x0 = 100.0 * float(nm_map.loc[sk, "med_mol_share"])
        y1 = float(nm_map.loc[sk, "par_epi_bp_upd"])
        ax_f.annotate(lbl, xy=(x0, y1), xytext=(xt, yt), fontsize=6.6,
                      fontweight="bold" if sk in ("Bagaev_Neutrophil_signature", "NeutIFN-15", "NeuMap_hPreNeu_cycle_top20") else "normal",
                      ha=ha, va="center", color=DARK,
                      bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#DDDDDD", alpha=0.92),
                      arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3), zorder=7)
    ax_f.set_xlim(-4, 98); ax_f.set_ylim(-0.54, 0.98)
    ax_f.set_xlabel("Granulocyte-inclusive tumor Eq. (1) molecular share (%)")
    ax_f.set_ylabel(r"Neutrophil intrinsic recovery: Direct (○) → BayesPrism (●)")
    ax_f.set_title("d   Neutrophil BayesPrism 2.2.3 recovery (18 sigs) & BRCA24 |bleed| reduction", loc="left", pad=8)

    ax_fi = ax_f.inset_axes([0.62, 0.10, 0.36, 0.28])
    bg, br_ = dec_b[dec_b["tl_brca"] == "GREEN"], dec_b[dec_b["tl_brca"] == "RED"]
    g_d = bg["abs_bleed_direct"].dropna().values
    g_b = bg["abs_bleed_bp_upd"].dropna().values
    r_d = br_["abs_bleed_direct"].dropna().values
    r_b = br_["abs_bleed_bp_upd"].dropna().values
    p_dab = mannwhitneyu(bg["delta_abs_bleed_bp_upd"].dropna(), br_["delta_abs_bleed_bp_upd"].dropna()).pvalue
    xi_i = np.array([0.0, 0.36, 1.0, 1.36])
    med_i = [np.median(g_d), np.median(g_b), np.median(r_d), np.median(r_b)]
    col_i = ["#95A5A6", GREEN, "#95A5A6", RUST]
    ax_fi.bar(xi_i, med_i, width=0.30, color=col_i, alpha=0.88, edgecolor="white")
    for xp, mv in zip(xi_i, med_i):
        ax_fi.text(xp, mv + 0.025, f"{mv:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax_fi.set_xticks([0.18, 1.18]); ax_fi.set_xticklabels([f"GREEN (n={len(bg)})", f"RED (n={len(br_)})"], fontsize=6.1)
    ax_fi.tick_params(axis="x", pad=2)
    ax_fi.set_ylim(0, 0.65); ax_fi.set_yticks([0.0, 0.25, 0.50]); ax_fi.tick_params(axis="y", labelsize=6.1, pad=2)
    ax_fi.set_ylabel(r"$|\rho(X,E|P)|$", fontsize=6.2, labelpad=1.5)
    ax_fi.set_title(f"BRCA24 |bleed| (Direct→BP)\nΔ|bleed| G {bg['delta_abs_bleed_bp_upd'].median():+.2f} vs R {br_['delta_abs_bleed_bp_upd'].median():+.2f} (P={p_dab:.4f})",
                    fontsize=5.8, fontweight="bold", pad=2,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.94))
    ax_fi.set_facecolor("#FAFAFA"); ax_fi.spines["top"].set_visible(False); ax_fi.spines["right"].set_visible(False)

    save_both(fig, "Figure_4")


# =====================================================================
# FIGURE 5: Unified Wide-Screen Non-IFN Multi-Paradigm (EcoTyper Fib S05)
#           Separates Epithelial Carcinomas vs Non-Epithelial Tumors!
# =====================================================================
def make_figure_5():
    dm        = pd.read_table(P2 / "module1_depmap_per_model.tsv")
    pdx       = pd.read_table(P2 / "module1_pdx_per_model.tsv")
    geomx_pat = pd.read_table(P2 / "module2_geomx_patient_summary.tsv")
    vis       = pd.read_table(P2 / "module2_visium_hd_summary.tsv")
    m3_main   = pd.read_table(P2 / "module3_clinical_bulk_fibro.tsv")
    m3_pheno  = pd.read_table(P2 / "module3_imvigor210_phenotype.tsv")

    fig = plt.figure(figsize=(18.2, 10.6))
    gt = gridspec.GridSpec(1, 3, figure=fig, left=0.055, right=0.975, top=0.935, bottom=0.545, wspace=0.28)
    gb = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], left=0.115, right=0.975, top=0.435, bottom=0.095, wspace=0.26)

    # ---- a: Pure cancer cells and PDXs ----
    ax = fig.add_subplot(gt[0, 0])
    mes_neural = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other"}
    mel_germ = {"Skin", "Eye", "Testis"}
    dm_epi = dm[~dm["OncotreeLineage"].isin(mes_neural | mel_germ)]
    dm_mes = dm[dm["OncotreeLineage"].isin(mes_neural)]
    groups_a = [
        (f"Epithelial-organ\n(n = {len(dm_epi)})", dm_epi["Fibroblast S05__mean_log2p1"], dm_epi["Fibroblast S03__mean_log2p1"]),
        (f"Breast PDX\n(human, n = {len(pdx)})",   pdx["Fibroblast S05__mean_log2p1"],    pdx["Fibroblast S03__mean_log2p1"]),
        (f"Sarcoma/CNS\n(n = {len(dm_mes)})",      dm_mes["Fibroblast S05__mean_log2p1"], dm_mes["Fibroblast S03__mean_log2p1"]),
    ]
    w = 0.30
    for i, (_, s05_v, s03_v) in enumerate(groups_a):
        ax.boxplot([s05_v], positions=[i - w / 2], widths=0.25, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                   boxprops=dict(facecolor=RUST, alpha=0.80, lw=0.8))
        ax.boxplot([s03_v], positions=[i + w / 2], widths=0.25, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                   boxprops=dict(facecolor=TEAL, alpha=0.75, lw=0.8))
        pct_gt = (s05_v.values > s03_v.values).mean() * 100
        ax.text(i, 4.95, f"S05 > S03\n{pct_gt:.1f}%", ha="center", va="top", fontsize=8.0,
                color=RUST if pct_gt > 50 else TEAL, fontweight="bold")
    handles_a = [
        Patch(facecolor=RUST, edgecolor="black", lw=0.6, alpha=0.80, label="Fibroblast S05 (unweighted list)"),
        Patch(facecolor=TEAL, edgecolor="black", lw=0.6, alpha=0.75, label="Fibroblast S03 (stromal ctrl)"),
    ]
    ax.set(xticks=[0, 1, 2], xticklabels=[g[0] for g in groups_a], ylim=(0.0, 5.85), yticks=[0, 1, 2, 3, 4, 5],
           ylabel=r"Mean $\log_2$(1 + TPM or human CPM)")
    ax.legend(handles=handles_a, loc="upper center", ncol=2, fontsize=7.3, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("a   Pure cancer cell lines and PDXs (zero fibroblasts)", loc="left", pad=8)

    # ---- b: GeoMx WTA 10 CRC patients (PanCK+ minus PanCK-) ----
    ax = fig.add_subplot(gt[0, 1])
    gp = geomx_pat[geomx_pat.mapping_mode == "strict_frozen"]
    sigs_b = ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)"]
    cols_b = [RUST, TEAL, BLUE]
    short_b = ["Fibroblast\nS05", "Fibroblast\nS03", "Pan-F-\nTBRS"]
    for i, (s, col) in enumerate(zip(sigs_b, cols_b)):
        p_pct = gp[gp.signature == s].pivot(index="patient", columns="mask", values="median_midrank_pct")
        p_loq = gp[gp.signature == s].pivot(index="patient", columns="mask", values="median_frac_loq")
        dp = (p_pct["PanCK+"] - p_pct["PanCK-"]).to_numpy()
        dl = (p_loq["PanCK+"] - p_loq["PanCK-"]).to_numpy()
        ax.boxplot([dp], positions=[i - 0.16], widths=0.24, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                   boxprops=dict(facecolor=col, alpha=0.80, lw=0.8))
        ax.boxplot([dl], positions=[i + 0.16], widths=0.24, patch_artist=True, showfliers=False,
                   medianprops=dict(color="black", lw=1.6), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                   boxprops=dict(facecolor=col, alpha=0.28, hatch="///", edgecolor=col, lw=0.8))
        ax.scatter(np.full(len(dp), i - 0.16) + np.linspace(-0.04, 0.04, len(dp)), dp, color=col, edgecolor="white", lw=0.4, s=24, zorder=4)
        ax.scatter(np.full(len(dl), i + 0.16) + np.linspace(-0.04, 0.04, len(dl)), dl, color="white", edgecolor=col, lw=0.9, s=24, zorder=4)
        n_pos = int((dp > 0).sum())
        yt = 0.295 if i == 0 else -0.375
        p_txt = "P = 0.002 / 0.008" if i == 2 else "P = 0.002"
        ax.text(i, yt, f"{n_pos}/10 > 0\n{p_txt}", ha="center", va="center", fontsize=7.6, color=col, fontweight="bold")
    handles_b = [
        Patch(facecolor=GREY, edgecolor="black", lw=0.6, alpha=0.80, label="Δ Midrank percentile"),
        Patch(facecolor=GREY, edgecolor="black", lw=0.6, alpha=0.28, hatch="///", label="Δ LOQ detection frac."),
    ]
    ax.axhline(0, color="#555", ls="--", lw=1.0)
    ax.set(xticks=[0, 1, 2], xticklabels=short_b, ylim=(-0.45, 0.39), yticks=[-0.4, -0.2, 0, 0.2],
           ylabel="PanCK+ minus PanCK− (paired Δ)")
    ax.legend(handles=handles_b, loc="upper right", fontsize=7.3, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("b   Intact CRC GeoMx WTA (n = 10; 88 paired ROIs)", loc="left", pad=8)

    # ---- c: Visium HD 8 um mirrored butterfly chart ----
    ax = fig.add_subplot(gt[0, 2])
    pats = ["P1CRC", "P2CRC", "P5CRC"]
    x_c = np.arange(3)
    bw = 0.25
    for si, (sig, col, lbl) in enumerate(zip(sigs_b, cols_b, ["Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS"])):
        piv = vis[vis.signature == sig].pivot(index="patient", columns="category", values="mol_share").loc[pats] * 100
        epi = piv["epithelial_singlet"].to_numpy()
        fib = piv["fibroblast_singlet"].to_numpy()
        xp = x_c + (si - 1) * bw
        ax.bar(xp, epi, width=bw * 0.86, color=col, alpha=0.88, label=lbl)
        ax.bar(xp, -fib, width=bw * 0.86, color=col, alpha=0.28, hatch="///", edgecolor=col, lw=0.7)
        for k in range(3):
            if si == 0:
                ax.text(xp[k], epi[k] + 2.0, f"{epi[k]:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
                ax.text(xp[k], -fib[k] - 2.5, f"{fib[k]:.1f}", ha="center", va="top", fontsize=7.0, color=col)
            elif si == 1:
                ax.text(xp[k], -fib[k] - 2.5, f"{fib[k]:.0f}", ha="center", va="top", fontsize=7.5, fontweight="bold", color=col)
    ax.axhline(0, color="black", lw=1.0)
    ax.set(xticks=x_c, xticklabels=["P1", "P2", "P5"], ylim=(-62, 102), yticks=[-50, -25, 0, 25, 50, 75],
           yticklabels=["50", "25", "0", "25", "50", "75"],
           xlabel="CRC Visium HD section (8 µm)", ylabel="UMI share (%)  [↓ Fibroblast | ↑ Epithelial]")
    ax.legend(loc="upper right", fontsize=7.3, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("c   CRC Visium HD singlets (all bins in denominator)", loc="left", pad=8)

    # ---- d: 9 clinical bulk cohorts (CARCINOMAS vs NON-EPITHELIAL cleanly separated!) ----
    ax = fig.add_subplot(gb[0, 0])
    carcinomas = ["Mariathasan", "Kim", "Braun"]
    non_epi    = ["Zhao", "Gide", "Liu", "Hugo", "Van Allen", "Riaz"]
    studies    = carcinomas + non_epi
    sub_pct = m3_main[m3_main.scoring == "pct"].set_index("study").loc[studies]
    # Add clear vertical gap between carcinomas (0,1,2) and non-epithelial (4.2..9.2)
    y_d = np.array([0.0, 1.0, 2.0, 4.2, 5.2, 6.2, 7.2, 8.2, 9.2])
    bh = 0.25
    ax.barh(y_d - bh, sub_pct["rho_S03_vs_PanFTBRS"], height=bh, color=TEAL, alpha=0.86, label="ρ(S03, Pan-F-TBRS) [stromal control]")
    ax.barh(y_d,      sub_pct["rho_S05_vs_S03"],      height=bh, color=PLUM, alpha=0.90, label="ρ(S05, S03) [decoupled / inverted]")
    # Plot EPCAM/KRT8/18/19 ONLY for the 3 epithelial carcinomas!
    ax.barh(y_d[:3] + bh, sub_pct.iloc[:3]["rho_S05_vs_Epi4"], height=bh, color=RUST, alpha=0.88,
            label="ρ(S05, EPCAM/KRT8/18/19) [epithelial carcinomas only]")
    ax.axhline(3.05, color="#888888", ls="--", lw=0.9)
    ax.axvline(0, color="black", lw=0.9)
    ax.text(0.98, 2.86, "Epithelial carcinomas (n = 3)", ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=RUST)
    ax.text(0.98, 3.24, "Non-epithelial tumors (GBM / SKCM, n = 6)", ha="right", va="top", fontsize=7.5, fontweight="bold", color="#555555")
    short_ct = {
        "Mariathasan": "IMvigor210 (BLCA)", "Kim": "Kim (STAD)", "Braun": "Braun (RCC)",
        "Zhao": "Zhao (GBM)", "Gide": "Gide (SKCM)", "Liu": "Liu (SKCM)",
        "Hugo": "Hugo (SKCM)", "Van Allen": "Van Allen (SKCM)", "Riaz": "Riaz (SKCM)",
    }
    ax.set(yticks=y_d, yticklabels=[short_ct[s] for s in studies], xlim=(-0.72, 1.04), ylim=(10.9, -0.7),
           xticks=[-0.6, -0.3, 0, 0.3, 0.6, 0.9], xlabel="Within-cohort Spearman ρ (percentile score)")
    ax.legend(loc="lower right", ncol=1, fontsize=7.1, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("d   Clinical bulk decoupling across 9 cohorts (n = 819)", loc="left", pad=8)

    # ---- e: IMvigor210 histological immune-phenotype mirror reversal ----
    ax = fig.add_subplot(gb[0, 1])
    ph = m3_pheno[m3_pheno.scoring == "gsva"]
    phens = ["desert", "excluded", "inflamed"]
    x_e = np.arange(3)
    for sig, col, mk, lbl in [
        ("Fibroblast_S05", RUST, "o", r"Fibroblast S05 ($P = 1.1 \times 10^{-4}$)"),
        ("Fibroblast_S03", TEAL, "s", r"Fibroblast S03 ($P = 0.013$)"),
        ("PanF_TBRS",      BLUE, "^", r"Pan-F-TBRS ($P = 0.051$)"),
    ]:
        s = ph[ph.signature == sig].set_index("phenotype").loc[phens]
        meds, q25, q75 = s["median"].to_numpy(), s["q25"].to_numpy(), s["q75"].to_numpy()
        ax.errorbar(x_e, meds, yerr=[meds - q25, q75 - meds], fmt=f"-{mk}", color=col, lw=1.9, ms=6.2, capsize=3.5, label=lbl, zorder=3)
    ax.axhline(0, color="#888", ls=":", lw=0.9)
    ax.set(xticks=x_e, xticklabels=["Desert\n(n = 69)", "Excluded\n(n = 113)", "Inflamed\n(n = 62)"],
           xlim=(-0.35, 2.35), ylim=(-0.78, 0.72), yticks=[-0.6, -0.3, 0, 0.3, 0.6],
           xlabel="IMvigor210 histological immune phenotype", ylabel="GSVA score (median and IQR)")
    ax.text(0.97, 0.05, "IMvigor210 response AUC:\nFibroblast S03 = 0.426 · Pan-F-TBRS = 0.420\nFibroblast S05 = 0.508",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6, color=DARK,
            bbox=dict(boxstyle="round,pad=0.35", fc="#F5F7F8", ec="#C8D1D5", lw=0.8))
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, edgecolor="#DDDDDD")
    ax.set_title("e   IMvigor210 immune-phenotype reversal", loc="left", pad=8)

    save_both(fig, "Figure_5")


def main():
    master = pd.read_csv(PAN / "master_141sigs_multimodal_audit.tsv", sep="\t")
    pat    = pd.read_csv(PAN / "pan_literature_9cancers_patients.tsv.gz", sep="\t")
    brca   = pd.read_csv(PAN / "brca24_matched_bulk_vs_sc.tsv", sep="\t")
    sim    = pd.read_csv(PAN / "expanded_multisig_group_sim_32seeds.tsv", sep="\t")
    bridge = pd.read_csv(PAN / "extended_crosspatient_gsva_bridge.tsv", sep="\t")
    tum    = pat[pat["tissue"] == "tumor"].copy()

    make_figure_1(master, tum, bridge)
    make_figure_2(master, pat, brca)
    make_figure_3()
    make_figure_4()
    make_figure_5()
    make_figure_6(sim)
    make_sfig_18(sim)
    make_sfig_19()

    # Remove obsolete Figure_7.{png,svg} (now unified 6 main figures!)
    for ext in (".png", ".svg"):
        old7 = OUT / f"Figure_7{ext}"
        if old7.exists():
            old7.unlink()
            print(f"[CLEAN] Removed obsolete {old7.name}")

    print("ALL 6 RESTRUCTURED MAIN FIGURES + SFIGS 18-19 READY!", flush=True)


if __name__ == "__main__":
    main()
