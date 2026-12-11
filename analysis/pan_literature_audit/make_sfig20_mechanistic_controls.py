"""Generate Supplementary Figure 20 (Revision 2 mechanistic & statistical controls):
  - Panel a (R1-M2): Controlled paired signature derivation (20 matched pairs, k=20, 8 held-out cancers)
    separating biological content from derivation protocol and quantifying the shared-pathway fidelity wall.
  - Panel b (R3-M5): Controlled semi-synthetic orthogonal epithelial-perturbation control (n=132 NSCLC sigs,
    true rho(P,E)=-0.037) confirming deconvolution bleed-through scaling even under oracle cell fractions.
  - Panel c (R3-M4): Same-cancer matched pruning decoupling in Melanoma (scRNA fold rho_drop vs 4 melanoma ICB cohorts).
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, wilcoxon

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
def _pick_dir(*cands):
    for c in cands:
        if c.exists():
            return c
    return cands[0]
PAN  = _pick_dir(
    DATA / "pan_literature_audit" / "results",
    DATA / "pan_literature_audit",
    Path(__file__).resolve().parent / "reference_tables",
)
OUT  = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

fam = "Arial" if any("Arial" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [fam, "DejaVu Sans", "Arial"],
    "font.size": 8.6,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

TEAL  = "#00798C"
GREEN = "#0A6C49"
RUST  = "#D1495B"
BLUE  = "#30638E"
SBLUE = "#457B9D"
GOLD  = "#EDAE49"
PLUM  = "#7B5EA7"
DARK  = "#1E252B"


def make_sfig_20():
    r1m2 = pd.read_csv(PAN / "r1m2_controlled_derivation_heldout.tsv", sep="\t")
    ss   = pd.read_csv(PAN / "semisynthetic_orthogonal_bleed.tsv", sep="\t")
    r3m4 = pd.read_csv(PAN / "r3m4_same_cancer_pruning_clinical.tsv", sep="\t")

    fig = plt.figure(figsize=(18.6, 12.2))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25, left=0.060, right=0.975, top=0.945, bottom=0.535)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.27, width_ratios=[1.05, 1.05],
                               left=0.060, right=0.975, top=0.430, bottom=0.075)

    # ---- a: Controlled paired derivation — Held-out parent leads (%) ----
    ax_a = fig.add_subplot(gs_top[0, 0])
    ld = r1m2[r1m2["state_class"] == "Lineage_distinct_subtype"].copy()
    sh = r1m2[r1m2["state_class"] == "Shared_pathway_state"].copy()
    rng = np.random.default_rng(11)

    for grp_i, (df_g, x_base, clr, glbl) in enumerate([
        (ld, 0.0, TEAL, "Lineage-distinct\nsubtypes (n = 8)"),
        (sh, 1.5, RUST, "Shared-pathway\nstates (n = 12)"),
    ]):
        w_v = df_g["held_leads_within"].values
        c_v = df_g["held_leads_cross"].values
        x0, x1 = x_base - 0.25, x_base + 0.25
        for a, b in zip(w_v, c_v):
            ax_a.plot([x0, x1], [a, b], color=clr, alpha=0.45, lw=1.2, zorder=2)
        ax_a.scatter(np.full(len(w_v), x0), w_v, s=36, facecolors="white", edgecolors=clr, lw=1.3, zorder=4)
        ax_a.scatter(np.full(len(c_v), x1), c_v, s=40, color=clr, edgecolors="white", lw=0.5, zorder=5)
        m0, m1 = np.median(w_v), np.median(c_v)
        ax_a.plot([x0, x1], [m0, m1], color=DARK, lw=2.5, marker="D", ms=5.5, zorder=6)
        ax_a.text(x0 - 0.06, m0, f"{m0:.1f}%", ha="right", va="center", fontsize=7.8, fontweight="bold", color=DARK)
        ax_a.text(x1 + 0.06, m1, f"{m1:.1f}%", ha="left",  va="center", fontsize=7.8, fontweight="bold", color=clr)
        # Label NSCLC Neutrophil IFN extreme floor
        if grp_i == 1:
            nf = df_g[(df_g["parent_lineage"] == "Neutrophil") & (df_g["state_name"] == "IFN")]
            if len(nf):
                yw, yc = float(nf["held_leads_within"].iloc[0]), float(nf["held_leads_cross"].iloc[0])
                ax_a.annotate("NSCLC Neutrophil IFN\n(2.0% → 14.0%)", xy=(x1, yc), xytext=(x1 + 0.16, 10.0),
                              fontsize=7.2, fontweight="bold", color=RUST, ha="left", va="center",
                              arrowprops=dict(arrowstyle="-", color=RUST, lw=0.8))

    # Bracket for identical within-only biological content gap
    ax_a.plot([-0.25, -0.25, 1.25, 1.25], [96, 100, 100, 96], color=DARK, lw=1.1)
    p_bio = mannwhitneyu(ld["held_leads_within"], sh["held_leads_within"]).pvalue
    ax_a.text(0.50, 101.5, f"Identical Within-only DE (biological content)\n75.2% vs 15.1%, MW P = {p_bio:.2e}",
              ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=DARK)

    ax_a.axhline(50, color="#666666", ls=":", lw=1.0)
    ax_a.set_xticks([-0.25, 0.25, 1.25, 1.75])
    ax_a.set_xticklabels(["Within\nonly", "Cross\nR≥3×", "Within\nonly", "Cross\nR≥3×"], fontsize=7.8)
    ax_a.text(0.0, -14.5, "Lineage-distinct subtypes (n = 8)\nΔ = +9.2 pp (P = 0.031)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=TEAL)
    ax_a.text(1.5, -14.5, "Shared-pathway states (n = 12)\n" + r"$\Delta = +41.2$ pp ($P = 5.0 \times 10^{-4}$)", ha="center", va="top", fontsize=7.8, fontweight="bold", color=RUST)
    ax_a.set_xlim(-0.72, 2.55); ax_a.set_ylim(-4, 118); ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("8 held-out cancers: named-parent leads Shapley (%)")
    ax_a.set_title("a   Controlled paired derivation (20 pairs, k = 20): content vs protocol", loc="left", pad=8)
    ax_a.text(0.985, 0.96, "All 20 pairs: med " + r"$\Delta = +25.6$ pp" + "\n" + r"Wilcoxon $P = 1.96 \times 10^{-4}$",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=7.3, fontweight="bold", color=DARK,
              bbox=dict(boxstyle="round,pad=0.28", fc="#F8FAFC", ec="#CCCCCC", alpha=0.95))

    # ---- b: Controlled paired derivation — State-fidelity penalty (disjoint reference genes) ----
    ax_b = fig.add_subplot(gs_top[0, 1])
    for grp_i, (df_g, clr, lbl) in enumerate([
        (ld, TEAL, "Lineage-distinct subtypes (n = 8)"),
        (sh, RUST, "Shared-pathway states (n = 12)"),
    ]):
        dv = df_g["delta_state_prho"].values
        ax_b.boxplot([dv], positions=[grp_i], widths=0.42, patch_artist=True, showfliers=False,
                     medianprops=dict(color=DARK, lw=2.0), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                     boxprops=dict(facecolor=clr, alpha=0.35, lw=1.0, edgecolor=clr))
        xs = grp_i + rng.uniform(-0.12, 0.12, len(dv))
        ax_b.scatter(xs, dv, s=42, color=clr, edgecolors="white", lw=0.5, alpha=0.92, zorder=4)
        y_med = np.median(dv)
        ax_b.text(grp_i + 0.27, y_med - (0.025 if grp_i == 0 else 0.0), f"med {y_med:+.3f}", ha="left", va="center",
                  fontsize=7.8, fontweight="bold", color=clr)

    # Annotate the steepest shared-pathway fidelity penalties (staggered cleanly!)
    top3 = sh.nsmallest(3, "delta_state_prho").reset_index(drop=True)
    y_targets = [-0.44, -0.365, -0.305]
    for k_i, (_, row) in enumerate(top3.iterrows()):
        nm = f"{row['discovery_cancer']} {row['state_name'].replace('_', ' ')}"
        yv = float(row["delta_state_prho"])
        ax_b.annotate(f"{nm} ({yv:+.2f})", xy=(1.0, yv), xytext=(0.48, y_targets[k_i]),
                      fontsize=7.1, fontweight="bold", color=RUST, ha="right", va="center",
                      arrowprops=dict(arrowstyle="-", color=RUST, lw=0.65))

    ax_b.axhline(0, color="#444444", ls="--", lw=1.0)
    p_pen = mannwhitneyu(ld["delta_state_prho"], sh["delta_state_prho"]).pvalue
    p_ld_w = wilcoxon(ld["held_state_prho_within"], ld["held_state_prho_cross"]).pvalue
    p_sh_w = wilcoxon(sh["held_state_prho_within"], sh["held_state_prho_cross"]).pvalue
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([f"Lineage-distinct (n = 8)\nWithin +0.868 → Cross +0.862\n(Wilcoxon P = {p_ld_w:.2f}, NS)",
                          f"Shared-pathway (n = 12)\nWithin +0.806 → Cross +0.722\n(Wilcoxon P = {p_sh_w:.3f})"], fontsize=7.9)
    ax_b.set_xlim(-0.55, 1.62); ax_b.set_ylim(-0.52, 0.22)
    ax_b.set_ylabel(r"$\Delta$ Within-parent state partial $\rho$ (Cross − Within; disjoint ref)")
    ax_b.set_title("b   Shared-pathway cross-lineage filtering incurs a state-fidelity wall", loc="left", pad=8)
    ax_b.text(0.02, 0.04,
              f"Between-class fidelity penalty:\nMann–Whitney P = {p_pen:.3f}\n"
              "Evaluated on strictly disjoint\n40-gene reference state modules",
              transform=ax_b.transAxes, ha="left", va="bottom", fontsize=7.4, fontweight="bold", color=DARK,
              bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CCCCCC", alpha=0.95))

    # ---- c: Semi-synthetic orthogonal epithelial-perturbation control (R3-M5) ----
    ax_c = fig.add_subplot(gs_bot[0, 0])
    tiers = ["GREEN", "AMBER", "RED"]
    t_cols = {"GREEN": GREEN, "AMBER": GOLD, "RED": RUST}
    xc = np.arange(3); bw = 0.24
    series_c = [
        ("abs_bleed_direct",           "Direct bulk |ρ(X,E|P)|",            "#8D99AE"),
        ("abs_bleed_refpost_oracle_f", "RefPost (ORACLE exact f) |ρ(X,E|P)|", TEAL),
        ("abs_bleed_refpost_nnls_f",   "RefPost (NNLS bulk f) |ρ(X,E|P)|",    PLUM),
    ]
    for mi, (col, lbl, clr) in enumerate(series_c):
        meds = [ss.loc[ss["tl"] == t, col].median() for t in tiers]
        q25s = [ss.loc[ss["tl"] == t, col].quantile(0.25) for t in tiers]
        q75s = [ss.loc[ss["tl"] == t, col].quantile(0.75) for t in tiers]
        offs = (mi - 1.0) * bw
        ax_c.bar(xc + offs, meds, width=bw * 0.88, color=clr, alpha=0.88, edgecolor="white", lw=0.6, label=lbl, zorder=3)
        ax_c.errorbar(xc + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", lw=0.9, capsize=2.2, zorder=4)
        for xi, mv, qv in zip(xc + offs, meds, q75s):
            ax_c.text(xi, qv + 0.02, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                      color=clr if mi > 0 else "#444444")

    n_ss = [int((ss["tl"] == t).sum()) for t in tiers]
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"{t}\n(n = {n})" for t, n in zip(tiers, n_ss)], fontsize=8.2)
    ax_c.set_ylim(0, 1.08); ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_c.set_ylabel(r"Absolute epithelial bleed-through $|\rho(X, E \mid P)|$")
    ax_c.set_title("c   Semi-synthetic orthogonal perturbation control (n = 132 NSCLC sigs)", loc="left", pad=8)
    ax_c.legend(loc="upper left", fontsize=7.1, frameon=True, edgecolor="#DDDDDD")
    sg, sr = ss[ss["tl"] == "GREEN"], ss[ss["tl"] == "RED"]
    p_orc = mannwhitneyu(sg["abs_bleed_refpost_oracle_f"], sr["abs_bleed_refpost_oracle_f"]).pvalue
    p_nnl = mannwhitneyu(sg["abs_bleed_refpost_nnls_f"],   sr["abs_bleed_refpost_nnls_f"]).pvalue
    p_rec = mannwhitneyu(sg["par_rec_refpost_oracle_f"],   sr["par_rec_refpost_oracle_f"]).pvalue
    ax_c.text(0.985, 0.97,
              "By construction: true ρ(P, E) = −0.037\n"
              f"Oracle-f |bleed| G vs R: P = {p_orc:.2e}\n"
              f"NNLS-f |bleed| G vs R: P = {p_nnl:.2e}\n"
              f"Oracle parent recovery: G +0.92 vs R +0.62\n(MW P = {p_rec:.2e})",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=6.9, fontweight="bold", color=DARK,
              bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#CCCCCC", alpha=0.95))

    # ---- d: Same-cancer matched pruning decoupling in Melanoma (R3-M4) ----
    ax_d = fig.add_subplot(gs_bot[0, 1])
    mel = r3m4[r3m4["cancer"] == "Melanoma"].copy()
    show_rows = [
        ("Senbabaoglu_NK_cells", "Gide (SKCM)", "Senbabaoglu NK · Gide (n=73)",  RUST),
        ("Senbabaoglu_NK_cells", "Hugo (SKCM)", "Senbabaoglu NK · Hugo (n=27)",  RUST),
        ("Senbabaoglu_NK_cells", "Riaz (SKCM)", "Senbabaoglu NK · Riaz (n=49)",  RUST),
        ("Senbabaoglu_NK_cells", "Liu (SKCM)",  "Senbabaoglu NK · Liu (n=153)",  RUST),
        ("Jiang2018_TIDE_Tex",   "Riaz (SKCM)", "Jiang TIDE Tex · Riaz (n=49)",  GOLD),
        ("Jiang2018_TIDE_Tex",   "Gide (SKCM)", "Jiang TIDE Tex · Gide (n=73)",  GOLD),
        ("Jiang2018_TIDE_Tex",   "Hugo (SKCM)", "Jiang TIDE Tex · Hugo (n=27)",  GOLD),
        ("Jiang2018_TIDE_Tex",   "Liu (SKCM)",  "Jiang TIDE Tex · Liu (n=153)",  GOLD),
        ("Fibroblast S01",       "Gide (SKCM)", "Fibroblast S01 · Gide (n=73)",  SBLUE),
        ("Fibroblast S01",       "Hugo (SKCM)", "Fibroblast S01 · Hugo (n=27)",  SBLUE),
        ("Fibroblast S01",       "Liu (SKCM)",  "Fibroblast S01 · Liu (n=153)",  SBLUE),
        ("Fibroblast S01",       "Riaz (SKCM)", "Fibroblast S01 · Riaz (n=49)",  SBLUE),
    ]
    yd = np.arange(len(show_rows))[::-1]
    ax_d.axvline(0.50, color="#666666", ls=":", lw=1.0)
    for yd_sep in [7.5, 3.5]:
        ax_d.axhline(yd_sep, color="#CCCCCC", ls="--", lw=0.9)
    for i, (sk, coh, lbl, clr) in enumerate(show_rows):
        rr = mel[(mel["signature"] == sk) & (mel["cohort"] == coh)].iloc[0]
        a0, a1, da = float(rr["auc_orig"]), float(rr["auc_pruned"]), float(rr["delta_auc"])
        yy = yd[i]
        ax_d.annotate("", xy=(a1, yy), xytext=(a0, yy),
                      arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.35", color=clr, lw=1.9), zorder=4)
        ax_d.scatter([a0], [yy], s=34, facecolors="white", edgecolors="#444444", lw=1.2, zorder=5)
        ax_d.scatter([a1], [yy], s=42, color=clr, edgecolors="white", lw=0.5, zorder=6)
        tx = max(a0, a1) + 0.012 if da >= 0 else min(a0, a1) - 0.012
        ha = "left" if da >= 0 else "right"
        ax_d.text(tx, yy, f"{da:+.3f}", va="center", ha=ha, fontsize=7.0, fontweight="bold", color=clr)

    ax_d.set_yticks(yd); ax_d.set_yticklabels([x[2] for x in show_rows], fontsize=7.6)
    ax_d.set_xlim(0.28, 0.92)
    ax_d.set_xlabel("Melanoma ICB response ROC-AUC (○ unpruned → ● Melanoma-held-out pruned core)")
    ax_d.set_title("d   Same-cancer matched pruning decoupling in melanoma (4 ICB cohorts)", loc="left", pad=8)
    ax_d.text(0.985, 0.04,
              "Melanoma scRNA fold (n = 22):\n"
              "• Senbabaoglu NK: fold ρ_drop = −0.203 → AUC ↑ 4/4 cohorts\n"
              "• Jiang TIDE Tex: fold ρ_drop = +0.040 → AUC ↑ 3/4 cohorts\n"
              "• Fibroblast S01: fold ρ_drop = −0.051 → AUC ↓ 4/4 cohorts\n"
              "(Bladder single-fold n = 8: NK fold ρ_drop = +0.429)",
              transform=ax_d.transAxes, ha="right", va="bottom", fontsize=6.6, fontweight="bold", color=DARK,
              bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#CCCCCC", alpha=0.95))

    for ext in ("png", "svg"):
        fig.savefig(OUT / f"Supplementary_Figure_20.{ext}", dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("[FIG] Saved Supplementary_Figure_20.png and .svg", flush=True)


if __name__ == "__main__":
    make_sfig_20()
