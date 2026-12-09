"""
Generate Upgrade 2 publication-grade preview figures inside data/pan_literature_20261209/figures/.
  - Upgrade2_FigA_PanLiterature_Law_and_Multimodal.png (4-panel)
  - Upgrade2_FigB_32Sig_GroupSim_and_9Cancer_Heatmap.png (2-panel)
Polished layout: zero clipped margins, zero overlapping labels, proper math superscripts.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = r"e:\public_oncology_ideas_20261121"
BASE = os.path.join(ROOT, "data", "pan_literature_20261209")
RES  = os.path.join(BASE, "results")
FIGS = os.path.join(BASE, "figures")
os.makedirs(FIGS, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

master = pd.read_csv(os.path.join(RES, "master_141sigs_multimodal_audit.tsv"), sep="\t")
pat    = pd.read_csv(os.path.join(RES, "pan_literature_9cancers_patients.tsv.gz"), sep="\t")
sim    = pd.read_csv(os.path.join(RES, "expanded_multisig_group_sim_32seeds.tsv"), sep="\t")

tum = pat[pat["tissue"] == "tumor"].copy()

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

# =====================================================================
# FIGURE A: 4-panel Pan-Literature Law, Neutrophil Field & Multi-Modal
# =====================================================================
fig = plt.figure(figsize=(18.0, 14.0))
gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25,
                           left=0.07, right=0.97, top=0.92, bottom=0.55)
gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.28, width_ratios=[1.05, 1.05],
                           left=0.175, right=0.955, top=0.45, bottom=0.085)

fig.suptitle(
    "Upgrade 2 Pan-Literature Audit: 141 OA Signatures Across 145 Primary Tumors (9 Cancers), DepMap 24Q4 & Intact GeoMx",
    fontsize=12.8, fontweight="bold", y=0.97
)

# --- Panel a: Exact Eq. (2) Phase Diagram ---
ax_a = fig.add_subplot(gs_top[0, 0])
valid = tum[(tum["signature"] != "IFN-gamma-6") & (tum["parent_rna_fraction"] > 0) &
            np.isfinite(tum["parent_rel_density"]) & (tum["parent_rel_density"] > 0)].copy()

gt50_bg = valid[valid["parent_mol_share"] > 0.5]
le50_bg = valid[valid["parent_mol_share"] <= 0.5]
ax_a.scatter(le50_bg["parent_rna_fraction"], le50_bg["parent_rel_density"],
             s=3, color="#E8B4BC", alpha=0.14, rasterized=True, zorder=1)
ax_a.scatter(gt50_bg["parent_rna_fraction"], gt50_bg["parent_rel_density"],
             s=3, color="#A8DADC", alpha=0.18, rasterized=True, zorder=1)

f_grid = np.logspace(-4.1, -0.04, 400)
r_grid = (1.0 - f_grid) / f_grid
ax_a.plot(f_grid, r_grid, "k--", lw=1.6, zorder=4)

s140 = master[master["signature"] != "IFN-gamma-6"].copy()
for dt in ["Within_lineage_state_other", "Composite_clinical", "EcoTyper_state",
           "Within_lineage_shared_pathway", "Lineage_identity"]:
    sub = s140[(s140["design_type"] == dt) & (s140["med_f"] > 0) & (s140["med_R"] > 0)]
    ax_a.scatter(sub["med_f"], sub["med_R"], s=44, c=DT_COLORS[dt],
                 edgecolors="white", linewidths=0.6, alpha=0.92, zorder=5)

callouts_a = {
    "Bagaev_Neutrophil_signature": ("Bagaev Neutrophil",   (0.45, 2.3),  "right"),
    "Patil2022_Plasma_B":          ("Patil Plasma B",      (0.32, 0.72), "right"),
    "Bagaev_CAF":                  ("Bagaev CAF",          (0.35, 2.8),  "right"),
    "Bagaev_T_cells":              ("Bagaev T cells",      (1.55, 0.42), "left"),
    "NeutIFN-15":                  ("NeutIFN-15",          (0.42, 3.2),  "right"),
    "NeuMap_hPreNeu_cycle_top20":  ("NeuMap hPreNeu",      (0.45, 4.8),  "right"),
    "Fibroblast S05":              ("EcoTyper Fib S05",    (0.30, 0.34), "right"),
    "Chu2023_CD8_Tstr_HSP":        ("Chu CD8 Tstr (HSP)",  (1.75, 2.1),  "left"),
    "Chu2023_CD8_Tisg_IFN":        ("Chu CD8 Tisg (IFN)",  (1.85, 0.48), "left"),
    "Jiang2018_TIDE_MDSC":         ("Jiang TIDE MDSC",     (0.42, 0.65), "right"),
    "3CA_Cancer_MP12_EMTI":        ("3CA Cancer EMT-I",    (1.30, 0.25), "left"),
}
for sig_name, (lbl, (fx, ry), ha) in callouts_a.items():
    row = s140[s140["signature"] == sig_name]
    if len(row) == 0:
        continue
    x0, y0 = float(row["med_f"].iloc[0]), float(row["med_R"].iloc[0])
    xt, yt = x0 * fx, y0 * ry
    ax_a.annotate(
        lbl, xy=(x0, y0), xytext=(xt, yt),
        fontsize=7.6, fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP") else "normal",
        ha=ha, va="center", color="#1A1A1A",
        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.65, shrinkA=1, shrinkB=3),
        zorder=7
    )

ax_a.set_xscale("log")
ax_a.set_yscale("log")
ax_a.set_xlim(1.2e-4, 1.35)
ax_a.set_ylim(0.025, 950)
ax_a.set_xlabel(r"Named-parent RNA fraction in tumor ($f_c$, log scale)")
ax_a.set_ylabel(r"Relative expression density ($R_c$, log scale)")
ax_a.set_title("a   Pan-literature Eq. (2) phase diagram (140 signatures × 145 tumors)", loc="left", pad=8)

ax_a.text(
    0.025, 0.035,
    "19,022 defined pairs (9 cancers)\n"
    r"Spearman $\rho$(mol, Shapley) = 0.908" + "\n"
    "Above 50% curve: parent leads 5,802/5,955 (97.4%)",
    transform=ax_a.transAxes, fontsize=7.6, va="bottom", ha="left",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.93)
)
leg_a = [Line2D([0], [0], color="k", ls="--", lw=1.4, label=r"$R_{50}=(1-f_c)/f_c$ (50% share)")] + [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=DT_COLORS[k], markersize=6.5, label=DT_LABELS[k])
    for k in ["Lineage_identity", "Within_lineage_shared_pathway", "EcoTyper_state", "Within_lineage_state_other", "Composite_clinical"]
]
ax_a.legend(handles=leg_a, loc="upper right", fontsize=7.2, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

# --- Panel b: Universal Within-Lineage-to-Bulk Law + Same-Paper Contrasts ---
ax_b = fig.add_subplot(gs_top[0, 1])
order_dt = [
    "Lineage_identity",
    "Within_lineage_shared_pathway",
    "EcoTyper_state",
    "Within_lineage_state_other",
]
short_dt = [
    "Lineage\nidentity\n(n=60)",
    "Within-lineage\nshared pathway\n(n=43)",
    "EcoTyper\nstate lists\n(n=17)",
    "Within-lineage\nstate (other)\n(n=15)",
]

rng = np.random.default_rng(42)
positions = np.arange(len(order_dt))
box_data = [100.0 * s140.loc[s140["design_type"] == dt, "pct_parent_leads"].values for dt in order_dt]
bp = ax_b.boxplot(
    box_data, positions=positions, widths=0.44, patch_artist=True, showfliers=False,
    medianprops=dict(color="#111111", lw=2.0),
    whiskerprops=dict(color="#555555", lw=1.0),
    capprops=dict(color="#555555", lw=1.0),
    boxprops=dict(linewidth=1.0, edgecolor="#333333"),
)
for patch, dt in zip(bp["boxes"], order_dt):
    patch.set_facecolor(DT_COLORS[dt])
    patch.set_alpha(0.32)

for idx, dt in enumerate(order_dt):
    vals = 100.0 * s140.loc[s140["design_type"] == dt, "pct_parent_leads"].values
    xj = idx + rng.uniform(-0.15, 0.15, size=len(vals))
    ax_b.scatter(xj, vals, s=22, color=DT_COLORS[dt], edgecolors="white", lw=0.4, alpha=0.88, zorder=4)
    med_v = np.median(vals)
    med_r = s140.loc[s140["design_type"] == dt, "med_R"].median()
    ax_b.text(idx, 102, f"med {med_v:.1f}%\nR={med_r:.1f}×", ha="center", va="bottom",
              fontsize=7.6, fontweight="bold", color=DT_COLORS[dt])

ax_b.axhline(50, color="#666666", ls=":", lw=1.0, zorder=1)
ax_b.axhline(25, color="#D1495B", ls=":", lw=0.9, alpha=0.7, zorder=1)

# Clean Mann-Whitney bracket on left, Same-paper table cleanly in upper-right ABOVE y=116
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
ax_b.text(
    0.99, 0.985, pair_txt, transform=ax_b.transAxes,
    fontsize=7.2, va="top", ha="right",
    bbox=dict(boxstyle="round,pad=0.38", facecolor="#FBFBFB", edgecolor="#CCCCCC", alpha=0.96)
)

ax_b.set_xticks(positions)
ax_b.set_xticklabels(short_dt)
ax_b.set_ylim(-4, 158)
ax_b.set_yticks([0, 25, 50, 75, 100])
ax_b.set_ylabel("Primary tumors where named parent leads Shapley (%)")
ax_b.set_title("b   Universal Within-Lineage-to-Bulk Law (140 named-parent signatures)", loc="left", pad=8)

# --- Panel c: Complete Neutrophil & NETs Field Audit ---
ax_c = fig.add_subplot(gs_bot[0, 0])
GRAN_COHORTS = {"CRC", "NSCLC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill"}
tum_gran = tum[tum["cohort"].isin(GRAN_COHORTS)].copy()

neut_sigs = master[master["domain_group"] == "Neutrophil_and_NETs"]["signature"].tolist()
gran_neut = tum_gran[tum_gran["signature"].isin(neut_sigs)].copy()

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
    ax_c.barh(y_pos, vals, left=left_acc, height=0.72, color=LIN_COLORS[lin],
              edgecolor="white", linewidth=0.35, label=lin)
    left_acc += vals

for i, sig_name in enumerate(order_n):
    pl = 100.0 * neut_leads.loc[sig_name]
    rv = neut_R.loc[sig_name]
    ax_c.text(101.5, i, f"{pl:4.1f}%  ({rv:4.1f}×)" if rv < 99 else f"{pl:4.1f}%  ({rv:3.0f}×)",
              va="center", ha="left", fontsize=7.4,
              fontweight="bold" if sig_name in ("NeutIFN-15", "Bagaev_Neutrophil_signature", "NeuMap_hPreNeu_cycle_top20") else "normal",
              color="#005F73" if pl >= 40 else ("#9B2226" if pl < 10 else "#333333"))

ax_c.set_yticks(y_pos)
ax_c.set_yticklabels([PRETTY_NEUT.get(s, s) for s in order_n], fontsize=8.0)
for lbl_obj, sig_name in zip(ax_c.get_yticklabels(), order_n):
    if sig_name == "NeutIFN-15":
        lbl_obj.set_fontweight("bold")
        lbl_obj.set_color("#B5172E")
ax_c.set_xlim(0, 130)
ax_c.set_xticks([0, 25, 50, 75, 100])
ax_c.set_xlabel("Mean 7-lineage Shapley score share across 72 granulocyte-inclusive tumors (%)")
ax_c.text(101.5, len(order_n) - 0.15, "Neut leads (R)", fontsize=7.5, fontweight="bold", color="#333333")
ax_c.set_title("c   Complete Neutrophil & NETs field audit (18 OA signatures, 9 papers, n=72)", loc="left", pad=10)
leg_c = [Patch(facecolor=LIN_COLORS[l], label=l.replace("T_NK", "T/NK").replace("myeloid", "Myeloid").replace("epithelial", "Epithelial").replace("stroma", "Stroma").replace("other", "Other")) for l in lin_order]
ax_c.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.45, -0.21), ncol=7, fontsize=7.5, frameon=False)

# --- Panel d: Cross-Modality Confirmation (scRNA vs DepMap vs GeoMx) ---
ax_d = fig.add_subplot(gs_bot[0, 1])
ne = master[master["named_parent"] != "epithelial"].copy()
norm_gmx = TwoSlopeNorm(vmin=-0.35, vcenter=0.0, vmax=0.18)
sc_d = ax_d.scatter(
    100.0 * ne["pct_epi_leads"],
    ne["depmap_epi_med_mean_log2"],
    c=ne["diff_med_pct_pos_minus_neg"],
    cmap="RdBu_r", norm=norm_gmx,
    s=48, edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=4
)
cbar = plt.colorbar(sc_d, ax=ax_d, pad=0.025, shrink=0.84)
cbar.set_label("Intact CRC GeoMx: PanCK+ minus PanCK− (midrank pct)", fontsize=8.0)

# Carefully positioned callouts — all strictly inside xlim(-3, 84) with zero spine or dot overlap!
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
    "Chu2023_CD8_Tisg_IFN":       ("Chu CD8 Tisg",                (17, 3.95), "right"),
    "Fibroblast S03":             ("Fibroblast S03 (0/10)",       (22, 1.05), "left"),
    "Bagaev_T_cells":             ("Bagaev/Danaher/Rooney\nidentity anchors", (15, 0.28), "left"),
}
for sig_name, (lbl, (xt, yt), ha) in callouts_d.items():
    row = ne[ne["signature"] == sig_name]
    if len(row) == 0:
        continue
    x0 = 100.0 * float(row["pct_epi_leads"].iloc[0])
    y0 = float(row["depmap_epi_med_mean_log2"].iloc[0])
    ax_d.annotate(
        lbl, xy=(x0, y0), xytext=(xt, yt),
        fontsize=7.3, fontweight="bold" if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle") else "normal",
        ha=ha, va="center", color="#1A1A1A",
        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3),
        zorder=6
    )

ax_d.set_xlim(-3, 84)
ax_d.set_ylim(-0.3, 7.9)
ax_d.set_xlabel("9-cancer scRNA tumors led by epithelial cells (%, n=145)")
ax_d.set_ylabel(r"DepMap 24Q4 (889 pure epithelial lines): mean $\log_2(1+\mathrm{TPM})$")
ax_d.set_title("d   Three-modality confirmation across 132 non-epithelial OA signatures", loc="left", pad=10)
ax_d.text(
    0.025, 0.965,
    r"scRNA vs DepMap: $\rho = +0.795$ ($P = 5.7 \times 10^{-30}$)" + "\n"
    r"scRNA vs GeoMx:  $\rho = +0.689$ ($P = 7.2 \times 10^{-20}$)" + "\n"
    r"DepMap vs GeoMx: $\rho = +0.426$ ($P = 3.5 \times 10^{-7}$)" + "\n"
    "Parentheses: CRC GeoMx PanCK+ > PanCK− patients",
    transform=ax_d.transAxes, fontsize=7.3, va="top", ha="left",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CCCCCC", alpha=0.94)
)

out_a = os.path.join(FIGS, "Upgrade2_FigA_PanLiterature_Law_and_Multimodal.png")
fig.savefig(out_a, dpi=300)
plt.close(fig)
print("Saved:", out_a)


# =====================================================================
# FIGURE B: 32-Sig IMvigor210 Group Simulation + 9-Cancer Heatmap
# =====================================================================
fig2 = plt.figure(figsize=(18.0, 10.8))
gs2 = gridspec.GridSpec(1, 2, figure=fig2, width_ratios=[1.02, 1.18], wspace=0.33,
                        left=0.14, right=0.965, top=0.90, bottom=0.145)
fig2.suptitle(
    "Upgrade 2 Generalization: Two-Sided Eq. (1) Simulation Collapse (32 OA Signatures) & 9-Cancer Cross-Tumor Provenance",
    fontsize=12.8, fontweight="bold", y=0.962
)

# --- Panel a: 32-signature group simulation in IMvigor210 ---
ax_s = fig2.add_subplot(gs2[0, 0])
sim_s = sim.sort_values("meas_logz_auc", ascending=True).reset_index(drop=True)
ys = np.arange(len(sim_s))

ax_s.axvspan(0.0, 0.10, color="#FDE2E4", alpha=0.55, zorder=0)
ax_s.axvspan(0.90, 1.00, color="#FDE2E4", alpha=0.55, zorder=0)
ax_s.axvline(0.50, color="#777777", ls="--", lw=1.0, zorder=1)

for i, r in sim_s.iterrows():
    ax_s.plot([r["meas_logz_auc"], r["lg_est_se_indep"]], [i, i],
              color="#D1495B", alpha=0.45, lw=1.3, zorder=2)

ax_s.scatter(sim_s["nb_est_cv_indep"], ys, s=26, marker="s", color="#EDAE49",
             alpha=0.85, edgecolors="#8A5A00", lw=0.4, zorder=3, label="Group-sim (1× NB GSVA, est CV)")
ax_s.scatter(sim_s["lg_est_se_indep"], ys, s=38, marker="^", color="#D1495B",
             edgecolors="#6A040F", lw=0.5, zorder=4, label="Group-sim (log-Gaussian, est SE)")
ax_s.scatter(sim_s["lg_pat_cov_dep"], ys, s=34, marker="D", color="#00798C",
             edgecolors="white", lw=0.4, zorder=5, label="Restored patient var + cov (log-Gauss)")
ax_s.scatter(sim_s["meas_logz_auc"], ys, s=46, marker="o", facecolors="none",
             edgecolors="#111111", lw=1.25, zorder=6, label="Measured patient AUC (IMvigor210)")

PRETTY_SIM = {
    "Bagaev_Proliferation_rate":   "Bagaev Proliferation",
    "NeuMap_hPreNeu_cycle_top20":  "NeuMap hPreNeu-cycle",
    "IFN-gamma-6":                 "IFN-γ-6 (Ayers)",
    "IMmotion150 Teff":            "IMmotion150 T-eff",
    "Chu2023_CD8_Tstr_HSP":        "Chu CD8 Tstr (HSP)",
    "Rooney2015_CYT":              "Rooney CYT",
    "NeutIFN-15":                  "NeutIFN-15",
    "Ayers 18-gene GEP":           "Ayers 18-gene GEP",
    "NeuMap_hIFN_top20":           "NeuMap hIFN",
    "ISG.RS":                      "Benci ISG.RS",
    "Chu2023_CD8_Tisg_IFN":        "Chu CD8 Tisg (IFN)",
    "Chu2023_CD8_Tex":             "Chu CD8 Tex",
    "Patil2022_Plasma_B":          "Patil Plasma B",
    "Fibroblast S05":              "EcoTyper Fib S05",
    "Bagaev_T_cells":              "Bagaev T cells",
    "TLS / B-cell":                "Curated TLS / B-cell",
    "Bagaev_Macrophages":          "Bagaev Macrophages",
    "Jiang2018_TIDE_MDSC":         "Jiang TIDE MDSC",
    "Cabrita2020_TLS_Nature":      "Cabrita TLS (Nature)",
    "3CA_Mac_MP7_StressHSP":       "3CA Mac Stress/HSP",
    "Danaher_Neutrophils":         "Danaher Neutrophils",
    "Zhang2022_NETs_lit38":        "Zhang NETs-lit38",
    "3CA_Mac_MP6_MAC1":            "3CA Mac MAC1",
    "Zhang2022_NETs_19":           "Zhang NETs-19",
    "Neutrophil abundance":        "Becht Neutrophil abund.",
    "Bagaev_Neutrophil_signature": "Bagaev Neutrophil",
    "Chakravarthy2018_CECM_up50":  "Chakravarthy C-ECM",
    "Fibroblast S03":              "EcoTyper Fib S03",
    "Bagaev_CAF":                  "Bagaev CAF",
    "Kieffer2020_ecm_myCAF":       "Kieffer ecm-myCAF",
    "Pan-F-TBRS (CAF)":            "Mariathasan Pan-F-TBRS",
    "Bagaev_EMT_signature":        "Bagaev EMT",
}
ax_s.set_yticks(ys)
ax_s.set_yticklabels([PRETTY_SIM.get(s, s) for s in sim_s["signature"]], fontsize=8.0)
for lbl_obj, sig_name in zip(ax_s.get_yticklabels(), sim_s["signature"]):
    if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "NeuMap_hPreNeu_cycle_top20", "Zhang2022_NETs_lit38"):
        lbl_obj.set_fontweight("bold")
ax_s.set_xlim(-0.04, 1.04)
ax_s.set_xlabel("ROC AUC in IMvigor210 (n = 298; 32 simulation seeds per signature)")
ax_s.set_title("a   Two-sided Eq. (1) simulation collapse & recovery (32 OA signatures)", loc="left", pad=8)
ax_s.legend(loc="upper center", bbox_to_anchor=(0.48, -0.095), ncol=2, fontsize=7.6, frameon=True, edgecolor="#DDDDDD")
ax_s.text(
    0.02, 0.985,
    "27/32 extreme (≥0.90 or ≤0.10)\n"
    r"$\rho(z, \mathrm{sim}) = 0.959$ ($P = 6.6 \times 10^{-18}$)" + "\n"
    "Restored med |err| = 0.0046",
    transform=ax_s.transAxes, fontsize=7.6, va="top", ha="left",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CCCCCC", alpha=0.94)
)

# --- Panel b: 9-Cancer Cross-Tumor Provenance Heatmap ---
ax_h = fig2.add_subplot(gs2[0, 1])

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
    ("Blood\nCRC\n(11)",    "blood", "CRC"),
    ("Blood\nNSCLC\n(5)",   "blood", "NSCLC"),
    ("CRC*\n(11)",          "tumor", "CRC"),
    ("NSCLC*\n(22)",        "tumor", "NSCLC"),
    ("PDAC*\n(16)",         "tumor", "PDAC"),
    ("HNSCC*\n(23)",        "tumor", "HNSCC"),
    ("Breast\n(26)",        "tumor", "Breast"),
    ("Melan.\n(22)",        "tumor", "Melanoma"),
    ("Ovar.\n(11)",         "tumor", "Ovarian"),
    ("Blad.\n(8)",          "tumor", "Bladder"),
    ("ccRCC\n(6)",          "tumor", "ccRCC"),
]

mat = np.full((len(HEAT_SIGS), len(COL_SPECS)), np.nan)
lead_tag = [["" for _ in COL_SPECS] for _ in HEAT_SIGS]
TAG_MAP = {"epithelial": "E", "myeloid": "M", "stroma": "S", "T_NK": "T", "B": "B", "Neutrophil": "N", "other": "O"}

for ri, (sig_name, _) in enumerate(HEAT_SIGS):
    sub_s = pat[pat["signature"] == sig_name]
    for ci, (_, tis, canc) in enumerate(COL_SPECS):
        g = sub_s[(sub_s["tissue"] == tis) & (sub_s["cancer"] == canc)]
        if len(g) == 0:
            continue
        pct_lead = 100.0 * g["parent_leads"].mean()
        mat[ri, ci] = pct_lead
        top_lin = g["leading_lineage"].mode().iloc[0]
        if pct_lead < 50:
            lead_tag[ri][ci] = TAG_MAP.get(top_lin, "")

im = ax_h.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
cbar2 = plt.colorbar(im, ax=ax_h, pad=0.02, shrink=0.72)
cbar2.set_label("Specimens where named parent leads Shapley (%)", fontsize=8.3)

for ri in range(len(HEAT_SIGS)):
    for ci in range(len(COL_SPECS)):
        v = mat[ri, ci]
        if np.isnan(v):
            continue
        txt_col = "white" if v >= 58 else "#1B1B1B"
        tag = lead_tag[ri][ci]
        lbl = f"{v:.0f}" if tag == "" else f"{v:.0f}\n({tag})"
        ax_h.text(ci, ri, lbl, ha="center", va="center", fontsize=6.5, color=txt_col,
                  fontweight="bold" if v >= 70 else "normal", linespacing=0.88)

ax_h.axvline(1.5, color="#111111", lw=1.8)
ax_h.axvline(5.5, color="#555555", ls="--", lw=1.0)
for y_div in [5.5, 9.5, 16.5, 19.5, 24.5]:
    ax_h.axhline(y_div, color="white", lw=1.8)

ax_h.set_xticks(np.arange(len(COL_SPECS)))
ax_h.set_xticklabels([c[0] for c in COL_SPECS], fontsize=7.6)
ax_h.set_yticks(np.arange(len(HEAT_SIGS)))
ax_h.set_yticklabels([x[1] for x in HEAT_SIGS], fontsize=7.9)
for lbl_obj, (sig_name, _) in zip(ax_h.get_yticklabels(), HEAT_SIGS):
    if sig_name in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "3CA_Fib_MP6_CellCycle", "Jiang2018_TIDE_MDSC", "3CA_Cancer_MP12_EMTI"):
        lbl_obj.set_fontweight("bold")
ax_h.set_title("b   Cross-cancer Shapley leadership (% parent leads; hijacker tag when <50%)", loc="left", pad=8)
ax_h.text(
    0.0, -0.145,
    "*Granulocyte-inclusive scRNA cohorts (n = 72 tumors across 4 cancers; left of dashed line).\n"
    "Hijacker tag when <50%: E = Epithelial, M = Myeloid, S = Stroma, T = T/NK, B = B/Plasma, N = Neutrophil, O = Other.",
    transform=ax_h.transAxes, fontsize=7.4, color="#444444"
)

out_b = os.path.join(FIGS, "Upgrade2_FigB_32Sig_GroupSim_and_9Cancer_Heatmap.png")
fig2.savefig(out_b, dpi=300)
plt.close(fig2)
print("Saved:", out_b)
