"""
Generate Upgrade 3 publication-grade 4-panel preview figure (`Upgrade3_FigC_TrafficLight_LOCO_and_Pruning.png`):
  a) Strict 9-Cancer LOCO-CV ROC curves & per-cancer AUC bars: Eq. (2) Plug-In (AUC 0.938) vs
     Universal 8-cancer baseline (0.881) vs Noisy +/-2x f_c robustness (0.903) & Tier 1 DepMap-only (0.877)
  b) Parameter-Free Eq. (2) Traffic-Light Calibration across 1,260 out-of-cancer evaluations:
     GREEN (95.6% faithful, 1.3% fail) vs AMBER (65.6% faithful) vs RED (10.5% faithful, 70.3% severe fail)
     + Context-switching showcase (TLS/B-cell, Bagaev Neutrophil, Pan-F-TBRS across cancers!)
  c) Strict LOCO Fidelity-Guided Signature Pruning across 68 non-faithful OA signatures:
     3-class honest partition (24 Rescued [29.7% -> 63.9%], 12 Still-RED rare-lineage ceiling, 32 No-Core
     Unrescuable) + hero dumbbell trajectories (Monocyte S05, 3CA Bcells1, TIDE Tex, 3CA Mac/CD8 HSP,
     Bagaev Granulocyte traffic, etc. vs NeutIFN-15 Still-RED!)
  d) 4-Modality Independent Zero-Leakage Validation of LOCO-Pruned Signatures:
     DepMap 889 pure epithelial lines (P=1.25e-5), Intact CRC GeoMx PanCK+/PanCK- (P=2.41e-6),
     IMvigor210 clinical anchor rho (P=4.15e-4), BRCA24 physical bulk rho (P=4.83e-4).

Strictly sandboxed inside data/pan_literature_20261209/figures/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, roc_auc_score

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
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

loco   = pd.read_csv(os.path.join(RES, "upgrade3_loco_traffic_light_9cancers.tsv"), sep="\t")
perc   = pd.read_csv(os.path.join(RES, "upgrade3_loco_per_cancer_auc.tsv"), sep="\t")
pr_sum = pd.read_csv(os.path.join(RES, "upgrade3_loco_pruning_summary.tsv"), sep="\t")
pr_val = pd.read_csv(os.path.join(RES, "upgrade3_pruning_multimodal_validation.tsv"), sep="\t")
pr_gmx = pd.read_csv(os.path.join(RES, "upgrade3_geomx_pruning_validation.tsv"), sep="\t")

fig = plt.figure(figsize=(18.5, 14.2))
gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25,
                           left=0.065, right=0.965, top=0.915, bottom=0.555)
gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.26, width_ratios=[1.05, 1.05],
                           left=0.175, right=0.965, top=0.435, bottom=0.070)
fig.suptitle(
    "Upgrade 3 Constructive Pre-Deployment Standard: 9-Cancer LOCO Traffic-Light Validation & Fidelity-Guided Signature Pruning",
    fontsize=12.6, fontweight="bold", y=0.968
)

# ------------------------------------------------------------------
# Panel a: Strict 9-Cancer LOCO-CV ROC Curves + Per-Cancer AUC inset
# ------------------------------------------------------------------
ax_a = fig.add_subplot(gs_top[0, 0])
y_true = loco["true_faithful_ge50"].values
fpr_eq2, tpr_eq2, _ = roc_curve(y_true, loco["share_hat_eq2"].values)
auc_eq2 = roc_auc_score(y_true, loco["share_hat_eq2"].values)

fpr_unv, tpr_unv, _ = roc_curve(y_true, loco["tr_bal_leads"].values)
auc_unv = roc_auc_score(y_true, loco["tr_bal_leads"].values)

# One representative +/-2x noisy f_c curve (matching 50-rep mean 0.903)
rng = np.random.default_rng(7)
f_n = np.clip(loco["f_target_cancer"].values * np.exp(rng.normal(0.0, np.log(2.0), len(loco))), 0.0, 0.99)
om_n = np.where((f_n > 0) & (loco["R_train_8cancers"].values > 0), (f_n * loco["R_train_8cancers"].values) / (1.0 - f_n), 0.0)
sh_n = om_n / (1.0 + om_n)
fpr_n2, tpr_n2, _ = roc_curve(y_true, sh_n)
auc_n2 = roc_auc_score(y_true, sh_n)

ax_a.plot([0, 1], [0, 1], color="#BBBBBB", ls="--", lw=1.0)
ax_a.plot(fpr_eq2, tpr_eq2, color="#00798C", lw=2.4, label=f"Eq. (2) Plug-In (exact target $f_c$): AUC = {auc_eq2:.3f}")
ax_a.plot(fpr_n2,  tpr_n2,  color="#457B9D", lw=1.8, ls="-.", label=f"Eq. (2) Plug-In (±2× noisy $f_c$): AUC = 0.903")
ax_a.plot(fpr_unv, tpr_unv, color="#EDAE49", lw=1.9, ls=":", label=f"Universal 8-cancer rule (no target $f_c$): AUC = {auc_unv:.3f}")

# Mark exact operating points of GREEN (Share>=50%) and AMBER+GREEN (Share>=20%) on Eq. (2) curve!
for thr, col, lbl, offset in [
    (0.50, "#0A6C49", "GREEN cutoff\n(Share ≥ 50%)", (0.09, -0.06)),
    (0.20, "#D1495B", "AMBER/RED cutoff\n(Share = 20%)", (0.10, -0.08)),
]:
    pred = (loco["share_hat_eq2"].values >= thr).astype(int)
    tpr_p = pred[y_true == 1].mean()
    fpr_p = pred[y_true == 0].mean()
    ax_a.scatter([fpr_p], [tpr_p], s=75, color=col, edgecolors="white", lw=1.2, zorder=6)
    ax_a.annotate(lbl, xy=(fpr_p, tpr_p), xytext=(fpr_p + offset[0], tpr_p + offset[1]),
                  fontsize=7.6, fontweight="bold", color=col,
                  arrowprops=dict(arrowstyle="->", color=col, lw=0.9))

ax_a.set_xlim(-0.02, 1.02)
ax_a.set_ylim(-0.02, 1.03)
ax_a.set_xlabel("False positive rate (1 − specificity)")
ax_a.set_ylabel("True positive rate (sensitivity for faithful ≥50% leads)")
ax_a.set_title("a   Strict 9-cancer LOCO-CV accuracy (140 sigs × 9 unseen cancers = 1,260)", loc="left", pad=8)
ax_a.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

# Inset: per-held-out-cancer ROC-AUC bar chart (lower right above legend)
ax_in = ax_a.inset_axes([0.45, 0.25, 0.52, 0.42])
perc_s = perc.sort_values("auc_eq2", ascending=True)
yi = np.arange(len(perc_s))
ax_in.barh(yi - 0.18, perc_s["auc_univ"], height=0.34, color="#EDAE49", alpha=0.85, label="Univ.")
ax_in.barh(yi + 0.18, perc_s["auc_eq2"],  height=0.34, color="#00798C", alpha=0.92, label="Eq. (2)")
ax_in.set_yticks(yi)
ax_in.set_yticklabels(perc_s["held_out_cancer"], fontsize=6.8)
ax_in.set_xlim(0.75, 1.02)
ax_in.set_xticks([0.8, 0.9, 1.0])
ax_in.tick_params(axis="x", labelsize=6.8)
ax_in.set_title("Per-unseen-cancer AUC", fontsize=7.6, fontweight="bold", pad=3)
ax_in.spines["top"].set_visible(False)
ax_in.spines["right"].set_visible(False)
ax_in.set_facecolor("#FAFAFA")

# ------------------------------------------------------------------
# Panel b: Parameter-Free Eq. (2) Traffic-Light Calibration (1,260 LOCO)
# ------------------------------------------------------------------
ax_b = fig.add_subplot(gs_top[0, 1])
tiers = ["GREEN", "AMBER", "RED"]
tier_lbls = [
    "GREEN (n=319)\n" + r"Share $\geq 50\%$ ($\Omega \geq 1.0$)",
    "AMBER (n=294)\n" + r"Share $20\text{–}50\%$ ($0.25 \leq \Omega < 1$)",
    "RED (n=647)\n" + r"Share $< 20\%$ ($\Omega < 0.25$)",
]
# Stacked outcome composition inside each traffic-light tier:
#   Faithful (>=50% leads), Borderline (25-50% leads), Severe Failure (<25% leads)
p_faith, p_bord, p_fail, med_leads = [], [], [], []
for t in tiers:
    g = loco[loco["tl_eq2"] == t]
    f_r = 100.0 * (g["true_pct_leads"] >= 0.50).mean()
    s_r = 100.0 * (g["true_pct_leads"] < 0.25).mean()
    b_r = 100.0 - f_r - s_r
    p_faith.append(f_r); p_bord.append(b_r); p_fail.append(s_r)
    med_leads.append(100.0 * g["true_pct_leads"].median())

xb = np.arange(3)
w = 0.54
ax_b.bar(xb, p_faith, width=w, color="#0A6C49", alpha=0.88, edgecolor="white", label="True Faithful (≥50% tumors parent-led)")
ax_b.bar(xb, p_bord,  width=w, bottom=p_faith, color="#EDAE49", alpha=0.88, edgecolor="white", label="True Borderline (25–50% parent-led)")
ax_b.bar(xb, p_fail,  width=w, bottom=np.array(p_faith)+np.array(p_bord), color="#D1495B", alpha=0.88, edgecolor="white", label="True Severe Failure (<25% parent-led)")

for i in range(3):
    if p_faith[i] >= 9:
        ax_b.text(i, p_faith[i]/2, f"{p_faith[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    if p_bord[i] >= 9:
        ax_b.text(i, p_faith[i] + p_bord[i]/2, f"{p_bord[i]:.1f}%", ha="center", va="center", color="#222222", fontweight="bold", fontsize=8.4)
    if p_fail[i] >= 9:
        ax_b.text(i, p_faith[i] + p_bord[i] + p_fail[i]/2, f"{p_fail[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2)
    ax_b.text(i, 102.5, f"med true leads:\n{med_leads[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#222222")

# Add clean context-switching callout box at bottom/top
ctx_txt = (
    "111/140 signatures switch tier by cancer type:\n"
    "• TLS/B-cell: GREEN in 5 cancers (96%) → RED in Bladder (38%)\n"
    "• Bagaev Neut: GREEN in CRC/NSCLC/PDAC (77%) → RED in 5 others (0%)\n"
    "• Pan-F-TBRS: GREEN in Ovar./ccRCC (78%) → RED in Blad./CRC (26%)"
)
ax_b.text(
    0.50, 1.00, ctx_txt, transform=ax_b.transAxes, fontsize=7.3,
    va="top", ha="center",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CCCCCC", alpha=0.96)
)

ax_b.set_xticks(xb)
ax_b.set_xticklabels(tier_lbls, fontsize=8.0)
ax_b.set_ylim(0, 142)
ax_b.set_yticks([0, 25, 50, 75, 100])
ax_b.set_ylabel("Held-out unseen-cancer outcome distribution (%)")
ax_b.set_title("b   Parameter-free Eq. (2) traffic-light calibration (1,260 LOCO pairs)", loc="left", pad=8)
ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, -0.20), ncol=3, fontsize=7.3, frameon=False)

# ------------------------------------------------------------------
# Panel c: Strict LOCO Fidelity-Guided Signature Pruning (Rescued vs Still-RED)
# ------------------------------------------------------------------
ax_c = fig.add_subplot(gs_bot[0, 0])

HERO_PRUNE = [
    ("Monocyte/macrophage S05",    "EcoTyper Mono/Mac S05 (69→14g)"),
    ("3CA_B_MP5_Bcells1",          "3CA B-cells1 (50→8g)"),
    ("Senbabaoglu_NK_cells",       "Senbabaoglu NK cells (35→5g)"),
    ("Fibroblast S07",             "EcoTyper Fib S07 (73→6g)"),
    ("Jiang2018_TIDE_Tex",         "Jiang TIDE Tex (50→10g)"),
    ("3CA_Mac_MP7_StressHSP",      "3CA Mac Stress/HSP (50→6g)"),
    ("3CA_CD8_MP10_HSP",           "3CA CD8 HSP (50→6g)"),
    ("Leader2021_LCAM_hi",         "Leader LCAM-hi (22→9g)"),
    ("Bagaev_Granulocyte_traffic", "Bagaev Gran. traffic* (9→5g)"),
    ("Senbabaoglu_CD8_T_cells",    "Senbabaoglu CD8 T (37→11g)"),
    ("Leader2021_MoMac",           "Leader MoMac (40→13g)"),
    ("3CA_Fib_MP8_Myofib",         "3CA Fib Myofib (50→21g)"),
    ("3CA_B_MP1_Plasma",           "3CA B Plasma (50→21g)"),
    ("Fibroblast S01",             "EcoTyper Fib S01 (73→19g)"),
    ("Zhang2022_NETs_19",          "Zhang NETs-19* (20→13g)"),
    # Honest Still-RED / Unrescuable controls at bottom!
    ("NeuMap_hIFN_top20",          "NeuMap hIFN* (20→7g, STILL RED)"),
    ("NeutIFN-15",                 "NeutIFN-15* (15→7g, STILL RED)"),
    ("Fibroblast S05",             "EcoTyper Fib S05 (47→1g, UNRESC)"),
    ("Chu2023_CD8_Tstr_HSP",       "Chu CD8 Tstr-HSP (25→1g, UNRESC)"),
    ("3CA_Fib_MP6_CellCycle",      "3CA Fib CellCycle (50→0g, UNRESC)"),
]

pr_map = pr_sum.set_index("signature")
y_p = np.arange(len(HERO_PRUNE))[::-1]

ax_c.axvline(50, color="#0A6C49", ls="--", lw=1.1, alpha=0.75, zorder=1)
ax_c.axhline(4.5, color="#999999", ls=":", lw=1.1, zorder=1)

for idx_row, (sig_k, lbl) in enumerate(HERO_PRUNE):
    yy = y_p[idx_row]
    row = pr_map.loc[sig_k]
    o_v = 100.0 * float(row["orig_pct_leads"])
    p_v = 100.0 * float(row["pruned_pct_leads"]) if pd.notna(row["pruned_pct_leads"]) else np.nan
    is_still_red = idx_row >= 15

    ax_c.scatter([o_v], [yy], s=44, facecolors="white", edgecolors="#555555", lw=1.3, zorder=5)
    if np.isfinite(p_v):
        col_arr = "#D1495B" if is_still_red else "#00798C"
        ax_c.annotate("", xy=(p_v, yy), xytext=(o_v, yy),
                      arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.35", color=col_arr, lw=1.7), zorder=4)
        ax_c.scatter([p_v], [yy], s=48, color=col_arr, edgecolors="white", lw=0.6, zorder=6)
        ax_c.text(max(o_v, p_v) + 2.0, yy, f"+{p_v - o_v:.0f} pp", va="center", ha="left",
                  fontsize=7.1, fontweight="bold", color=col_arr)
    else:
        ax_c.scatter([o_v], [yy], s=50, marker="x", color="#A61C31", lw=1.5, zorder=6)
        ax_c.text(o_v + 2.5, yy, "No core (<5 genes ≥3×)", va="center", ha="left", fontsize=7.0, color="#A61C31", style="italic")

ax_c.set_yticks(y_p)
ax_c.set_yticklabels([x[1] for x in HERO_PRUNE], fontsize=7.5)
for lbl_obj, (sig_k, _) in zip(ax_c.get_yticklabels(), HERO_PRUNE):
    if sig_k in ("NeutIFN-15", "Fibroblast S05", "Chu2023_CD8_Tstr_HSP", "Bagaev_Granulocyte_traffic"):
        lbl_obj.set_fontweight("bold")
ax_c.set_xlim(-3, 102)
ax_c.set_xlabel("Strictly out-of-cancer tumors where named parent leads Shapley (%)")
ax_c.set_title("c   LOCO fidelity-guided pruning: Rescued cores vs unrescuable ceiling", loc="left", pad=8)
ax_c.text(
    0.985, 0.03,
    "Across 68 non-faithful OA sigs:\n"
    "• 24 Rescued (mol≥20%): 29.7% → 63.9%\n"
    "  (16/24 cross ≥50% out-of-cancer)\n"
    "• 12 Still-RED (rare neut./stress)\n"
    "• 32 No core (<5 genes ≥3×)\n"
    r"All 36 pruned: Wilcoxon $P = 8.0 \times 10^{-7}$",
    transform=ax_c.transAxes, fontsize=7.1, va="bottom", ha="right",
    bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CCCCCC", alpha=0.95)
)

# ------------------------------------------------------------------
# Panel d: 4-Modality Independent Out-of-Sample Validation of Pruning
# ------------------------------------------------------------------
ax_d = fig.add_subplot(gs_bot[0, 1])
ax_d.axis("off")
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
    sub_ax.set_xticks([0, 1])
    sub_ax.set_xticklabels(["Unpruned", "LOCO-pruned"], fontsize=7.8)
    sub_ax.set_xlim(-0.42, 1.44)
    if ylim:
        sub_ax.set_ylim(*ylim)
    sub_ax.set_ylabel(ylabel, fontsize=7.6)
    sub_ax.set_title(title, fontsize=8.3, fontweight="bold", pad=4)
    sub_ax.text(0.5, 0.96, p_str, transform=sub_ax.transAxes, ha="center", va="top",
                fontsize=7.3, fontweight="bold", color="#0A6C49",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.9))
    sub_ax.spines["top"].set_visible(False)
    sub_ax.spines["right"].set_visible(False)

# d1: DepMap 889 pure epithelial lines (lower = less epithelial leakage!)
ne_v = pr_val[pr_val["named_parent"] != "epithelial"]
paired_panel(
    fig.add_subplot(sub_gs[0, 0]),
    ne_v["depmap_orig_log2"].values, ne_v["depmap_pruned_log2"].values,
    "DepMap 889 epi lines (n=36)", r"Mean $\log_2(1+\mathrm{TPM})$ (↓ better)",
    r"$P = 1.3 \times 10^{-5}$", good_dir="down", ylim=(-0.3, 6.8)
)

# d2: Intact CRC GeoMx (10 patients, strictly CRC-held-out pruning; lower = more PanCK- stromal/immune!)
ne_g = pr_gmx[pr_gmx["named_parent"] != "epithelial"]
paired_panel(
    fig.add_subplot(sub_gs[0, 1]),
    ne_g["orig_panck_diff_pct"].values, ne_g["pruned_panck_diff_pct"].values,
    "CRC GeoMx no-CRC (n=36)", "PanCK+ − PanCK− pct (↓ better)",
    r"$P = 2.4 \times 10^{-6}$", good_dir="down", ylim=(-0.33, 0.08)
)

# d3: IMvigor210 clinical cohort (strictly Bladder-held-out pruning; higher = cleaner lineage anchor!)
paired_panel(
    fig.add_subplot(sub_gs[1, 0]),
    pr_val["imv_anchor_orig_rho"].values, pr_val["imv_anchor_pruned_rho"].values,
    "IMvigor210 no-Bladder (n=36)", r"Anchor tracking $\rho$ (↑ better)",
    r"$P = 4.2 \times 10^{-4}$", good_dir="up", ylim=(0.15, 1.05)
)

# d4: BRCA24 matched physical bulk (strictly Breast-held-out pruning; higher = tracks true parent fraction!)
paired_panel(
    fig.add_subplot(sub_gs[1, 1]),
    pr_val["brca24_bulk_orig_rho"].values, pr_val["brca24_bulk_pruned_rho"].values,
    "BRCA24 bulk no-Breast (n=20)", r"Physical bulk vs sc $f_c$ $\rho$ (↑ better)",
    r"$P = 4.8 \times 10^{-4}$", good_dir="up", ylim=(-0.45, 0.78)
)

out_c = os.path.join(FIGS, "Upgrade3_FigC_TrafficLight_LOCO_and_Pruning.png")
fig.savefig(out_c, dpi=300)
plt.close(fig)
print("Saved:", out_c)
