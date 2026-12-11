"""Generate Supplementary Figures 16 and 17 matching the exact unified NC visual grammar.
  - Supplementary_Figure_16: Pan-TCGA 30-cancer zero-scRNA composition calibration (n=8,620, Median-Ratio vs NNLS,
    12 unseen carcinomas, 8 non-epithelial negative controls) + real-world TCGA physical-bulk pruning audit (n=7,179).
  - Supplementary_Figure_17: Outcome-blind bulk deconvolution rescue ceiling across granulocyte-inclusive tumors
    (n=264 LOCO pairs) and real physical bulk BRCA24 (n=24 paired scRNA-bulk).
"""
import os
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

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
def _pick_dir(*cands):
    for c in cands:
        if c.exists():
            return c
    return cands[0]
PAN = _pick_dir(
    DATA / "pan_literature_audit" / "results",
    DATA / "pan_literature_audit",
    Path(__file__).resolve().parent / "reference_tables",
)
OUT = Path(os.environ.get("NEUTIFN_FIG_OUT", ROOT / "manuscript" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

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


def fmt_p(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0 ** exp)
        return rf"{mant:.1f} \times 10^{{{exp}}}"
    return f"{p:.3f}"


def save_both(fig, stem):
    for ext in ("png", "svg"):
        p = OUT / f"{stem}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {stem}.png + .svg", flush=True)


def make_sfig_16():
    cal = pd.read_csv(PAN / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t")
    pr  = pd.read_csv(PAN / "tcga_pruning_nonoverlapping.tsv", sep="\t")

    fig = plt.figure(figsize=(18.4, 13.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.36, left=0.065, right=0.975, top=0.945, bottom=0.070)

    # ---- a: All 30 TCGA cancers: Length-normalized TPM comparison (cancer-excluded MedR vs quanTIseq vs EPIC) + RSEM NNLS ----
    ax_a = fig.add_subplot(gs[0, 0])
    cal_s = cal.sort_values("tpm_medr_excl_lk", ascending=True).reset_index(drop=True)
    ya = np.arange(len(cal_s))
    ax_a.axvline(0, color="#555555", ls=":", lw=0.9)
    for i, r in cal_s.iterrows():
        v_nn = r["rsem_nnls_excl_lk"]
        v_mr = r["tpm_medr_excl_lk"]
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
    lbls_a = [f"{r['cancer']} (n={int(r['n_tumors'])})" + ("*" if (r['group']=='Epithelial_carcinoma' and not r['seen_in_9sc']) else ("†" if r['group']!='Epithelial_carcinoma' else "")) for _, r in cal_s.iterrows()]
    ax_a.set_yticks(ya); ax_a.set_yticklabels(lbls_a, fontsize=6.9)
    ax_a.set_xlim(-0.34, 0.90)
    ax_a.set_xlabel(r"Within-cancer Spearman $\rho$ (immune $\hat{f}$ vs 450K DNA-meth leukocyte; Len-TPM)")
    ax_a.set_title("a   TCGA 30-cancer calibration on Len-TPM (non-overlapping ref, n = 8,577)", loc="left", pad=8)
    s_epi = cal[(cal["group"] == "Epithelial_carcinoma") & cal["seen_in_9sc"]]
    u_epi = cal[(cal["group"] == "Epithelial_carcinoma") & (~cal["seen_in_9sc"])]
    e22   = cal[cal["group"] == "Epithelial_carcinoma"]
    ne8   = cal[cal["group"] != "Epithelial_carcinoma"]
    p_tq  = wilcoxon(e22["tpm_medr_excl_lk"], e22["tpm_qseq_lk"]).pvalue
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=6.2, label=f"sigorigin MedR (excl ref): 10 seen epi ({s_epi['tpm_medr_excl_lk'].median():+.3f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SBLUE, markersize=6.2, label=f"sigorigin MedR: 12 unseen* epi ({u_epi['tpm_medr_excl_lk'].median():+.3f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PLUM, markersize=6.2, label=f"sigorigin MedR: 8 non-epi† ({ne8['tpm_medr_excl_lk'].median():+.3f})"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=GOLD, markeredgecolor="#444444", markersize=5.2, label=f"quanTIseq 1.22.0 Len-TPM (22 epi {e22['tpm_qseq_lk'].median():+.3f}; P={p_tq:.3f})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#666666", markersize=5.2, label=f"sigorigin NNLS RSEM (22 epi {e22['rsem_nnls_excl_lk'].median():+.3f})"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=RUST, markersize=5.5, label=f"EPIC 1.1.7 Len-TPM mRNA (22 epi {e22['tpm_epic_mrna_lk'].median():+.3f})"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", fontsize=5.8, frameon=True, framealpha=0.95, edgecolor="#DDDDDD")

    # ---- b: Biological negative control: Epithelial mRNA-mass fraction across 22 carcinomas vs 8 non-epithelial cancers ----
    ax_b = fig.add_subplot(gs[0, 1])
    cal_b = cal.sort_values("rsem_medr_excl_med_epi", ascending=True).reset_index(drop=True)
    yb = np.arange(len(cal_b))
    cols_b = [PLUM if r["group"] != "Epithelial_carcinoma" else (TEAL if r["seen_in_9sc"] else SBLUE) for _, r in cal_b.iterrows()]
    ax_b.barh(yb, 100.0 * cal_b["rsem_medr_excl_med_epi"], height=0.72, color=cols_b, alpha=0.88, edgecolor="white", lw=0.4)
    for i, r in cal_b.iterrows():
        v = 100.0 * r["rsem_medr_excl_med_epi"]
        if r["group"] != "Epithelial_carcinoma" or r["cancer"] in ("ACC", "LIHC"):
            ax_b.text(v + 1.2, i, f"{v:.1f}%", va="center", ha="left", fontsize=6.7, fontweight="bold",
                      color=PLUM if r["group"] != "Epithelial_carcinoma" else "#444444")
    ax_b.set_yticks(yb); ax_b.set_yticklabels(cal_b["cancer"].tolist(), fontsize=6.9)
    ax_b.set_xlim(0, 102)
    ax_b.set_xlabel("Median-Ratio estimated epithelial mRNA-mass fraction (%, cancer-excluded ref)")
    ax_b.set_title("b   Biological specificity: 22 carcinomas vs 8 non-epithelial solid cancers", loc="left", pad=8)
    epi_m = 100.0 * e22["rsem_medr_excl_med_epi"].median()
    ne_m  = 100.0 * ne8["rsem_medr_excl_med_epi"].median()
    p_neg = mannwhitneyu(e22["rsem_medr_excl_med_epi"], ne8["rsem_medr_excl_med_epi"]).pvalue
    ax_b.text(0.98, 0.05,
              f"22 epithelial carcinomas: med {epi_m:.1f}%\n"
              f"8 non-epithelial solid cancers: med {ne_m:.1f}%\n"
              "SARC 0.2% · GBM 0.7% · PCPG 0.7% · LGG 1.3%\n"
              rf"Mann–Whitney $P = {fmt_p(p_neg)}$",
              transform=ax_b.transAxes, fontsize=7.3, fontweight="bold", va="bottom", ha="right",
              bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#CCCCCC", alpha=0.95))

    # ---- c: TCGA physical-bulk pruning payoff (n=22 non-overlapping pruned non-epi cores, 7,179 tumors) ----
    ax_c = fig.add_subplot(gs[1, 0]); ax_c.axis("off")
    ax_c.set_title(f"c   TCGA non-overlapping physical-bulk pruning audit (n = {len(pr)} cores, 7,179 tumors)", loc="left", pad=18)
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
        sax.text(0.5, 0.96, pstr, transform=sax.transAxes, ha="center", va="top", fontsize=7.2, fontweight="bold", color=GREEN,
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#DDDDDD", alpha=0.92))
        sax.spines["top"].set_visible(False); sax.spines["right"].set_visible(False)

    ec = pr[pr["sc_epi_leads_pct"] >= 15.0]
    p_ea_all = wilcoxon(pr["o_epiA"], pr["p_epiA"]).pvalue
    p_ea_ec  = wilcoxon(ec["o_epiA"], ec["p_epiA"]).pvalue
    p_pa_all = wilcoxon(pr["o_parA"], pr["p_parA"]).pvalue
    p_pa_ec  = wilcoxon(ec["o_parA"], ec["p_parA"]).pvalue
    pair_sub(fig.add_subplot(sgs[0, 0]), pr["o_epiA"].values, pr["p_epiA"].values,
             f"Canonical epithelial anchor (n = {len(pr)})", r"TCGA median $\rho$ (↓ better)",
             f"All: P = {p_ea_all:.4f}\nEpi-contam (n={len(ec)}): P = {p_ea_ec:.4f}", "down", (-0.30, 0.30))
    pair_sub(fig.add_subplot(sgs[0, 1]), pr["o_parA"].values, pr["p_parA"].values,
             f"Target parent-lineage anchor (n = {len(pr)})", r"TCGA median $\rho$ (↑ better)",
             rf"All: $P = {fmt_p(p_pa_all)}$" + "\n" + rf"Epi-contam (n={len(ec)}): $P = {fmt_p(p_pa_ec)}$", "up", (0.05, 1.05))

    # ---- d: DNA-methylation Leukocyte Fraction shift on non-overlapping pruned immune & stromal cores ----
    ax_d = fig.add_subplot(gs[1, 1])
    SHOW_D = [
        ("3CA_CD8_MP10_HSP",           "3CA CD8 HSP [T/NK]",          TEAL),
        ("3CA_Mac_MP7_StressHSP",      "3CA Mac Stress/HSP [Myel]",   TEAL),
        ("Senbabaoglu_NK_cells",       "Senbabaoglu NK [T/NK, fail]", GOLD),
        ("3CA_B_MP1_Plasma",           "3CA Plasma B [B]",            TEAL),
        ("Monocyte/macrophage S05",    "EcoTyper Mono/Mac S05 [Myel]",TEAL),
        ("Jiang2018_TIDE_Tex",         "Jiang TIDE Tex [T/NK, fail]", GOLD),
        ("3CA_CD8_MP4_IFN",            "3CA CD8 IFN [T/NK]",          TEAL),
        ("3CA_CD4_MP6_IFN",            "3CA CD4 IFN [T/NK]",          TEAL),
        ("3CA_B_MP4_Stress",           "3CA B Stress [B]",            TEAL),
        ("3CA_Mac_MP4_IFN",            "3CA Mac IFN [Myel]",          TEAL),
        ("Fibroblast S01",             "EcoTyper Fib S01 [Stroma]",   PLUM),
        ("3CA_Fib_MP20_MHCII",         "3CA Fib MHCII [Stroma]†",     PLUM),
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
    ax_d.set_xlim(-0.08, 0.88)
    ax_d.set_xlabel(r"TCGA 22-carcinoma z-score $\rho$ vs 450K DNA-meth leukocyte fraction (○ unpruned → ● pruned)")
    ax_d.set_title("d   DNA-methylation leukocyte shift on non-overlapping pruned cores", loc="left", pad=8)
    imm_pr = pr[pr["named_parent"].isin(["T_NK", "B", "myeloid", "Neutrophil"])]
    p_ilk = wilcoxon(imm_pr["o_lk_z"], imm_pr["p_lk_z"]).pvalue
    ax_d.text(0.02, 0.42,
              f"16 non-overlapping immune cores:\n"
              f"DNA-meth leuk z-score {imm_pr['o_lk_z'].median():+.3f} → {imm_pr['p_lk_z'].median():+.3f}\n"
              f"(Wilcoxon P = {p_ilk:.3f})\n"
              "†Fib MHCII: 7/7 HLA/CD74 dropped\n(leuk +0.59 → +0.33)",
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
        ax_a.scatter(100.0 * s["med_mol_share"], s["par_epi_bp_upd"], s=26, color=tier_col[t],
                     alpha=0.72, edgecolors="white", lw=0.35, label=f"{t} (n={len(s)})", zorder=4)
    ax_a.axhline(0, color="#666666", ls=":", lw=0.9)
    ax_a.axvline(20, color=RUST, ls="--", lw=1.0, alpha=0.7); ax_a.axvline(50, color=GREEN, ls="--", lw=1.0, alpha=0.7)
    ax_a.set_xlim(-3, 103); ax_a.set_ylim(-0.62, 1.05)
    ax_a.set_xlabel("Eq. (1) named-parent molecular share in tumor (%)")
    ax_a.set_ylabel(r"BayesPrism 2.2.3 partial $\rho$ (parent intrinsic | epi)")
    ax_a.set_title("a   Eq. (1) share tracks official BayesPrism 2.2.3 recovery (CRC + NSCLC, n = 264)", loc="left", pad=8)
    r_g, p_g = spearmanr(dec_g["med_mol_share"], dec_g["par_epi_bp_gibbs"])
    r_u, p_u = spearmanr(dec_g["med_mol_share"], dec_g["par_epi_bp_upd"])
    r_r, p_r = spearmanr(dec_g["med_mol_share"], dec_g["par_epi_refpost"])
    r_s, _   = spearmanr(dec_g["med_mol_share"], dec_g["par_epi_subhires"])
    nn_g, nn_r = dec_g[dec_g["tl_pred_bulk_nnls"] == "GREEN"], dec_g[dec_g["tl_pred_bulk_nnls"] == "RED"]
    p_nn = mannwhitneyu(nn_g["par_epi_bp_upd"], nn_r["par_epi_bp_upd"]).pvalue
    ax_a.text(0.98, 0.04,
              rf"BayesPrism 2.2.3 (Gibbs $Z$): $\rho = {r_g:+.3f}$ ($P = {fmt_p(p_g)}$)" + "\n"
              rf"BayesPrism 2.2.3 (Upd $\psi$): $\rho = {r_u:+.3f}$ ($P = {fmt_p(p_u)}$)" + "\n"
              rf"Bulk-NNLS tier: G ${nn_g['par_epi_bp_upd'].median():+.2f}$ vs R ${nn_r['par_epi_bp_upd'].median():+.2f}$ ($P = {fmt_p(p_nn)}$)" + "\n"
              rf"RefPost: $\rho = {r_r:+.3f}$ ($P = {fmt_p(p_r)}$) · SubHiRes: ${r_s:+.3f}$",
              transform=ax_a.transAxes, fontsize=6.6, fontweight="bold", va="bottom", ha="right",
              bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.95))
    ax_a.legend(loc="lower left", fontsize=7.3, frameon=True, edgecolor="#DDDDDD")

    # ---- b: Signed & absolute conditional epithelial bleed-through across GREEN / AMBER / RED ----
    ax_b = fig.add_subplot(gs[0, 1])
    tier_ord = ["GREEN", "AMBER", "RED"]
    xb = np.arange(3); bw = 0.22
    for mi, (col, lbl, clr) in enumerate([
        ("true_rho_PE",       r"True biological $\rho(P,E)$",      "#B0B7C3"),
        ("bleed_epi_direct",  r"Direct bulk $\rho(X,E|P)$",        "#6C757D"),
        ("bleed_epi_bp_upd",  r"BayesPrism signed $\rho(X,E|P)$",  TEAL),
        ("abs_bleed_bp_upd",  r"BayesPrism abs. $|\rho(X,E|P)|$",  RUST),
    ]):
        meds = [dec_g.loc[dec_g["tl"] == t, col].median() for t in tier_ord]
        q25s = [dec_g.loc[dec_g["tl"] == t, col].quantile(0.25) for t in tier_ord]
        q75s = [dec_g.loc[dec_g["tl"] == t, col].quantile(0.75) for t in tier_ord]
        offs = (mi - 1.5) * bw * 0.90
        ax_b.bar(xb + offs, meds, width=bw * 0.80, color=clr, alpha=0.88, edgecolor="white", label=lbl, zorder=3)
        ax_b.errorbar(xb + offs, meds, yerr=[np.array(meds) - np.array(q25s), np.array(q75s) - np.array(meds)],
                      fmt="none", ecolor="#333333", lw=0.9, capsize=2.2, zorder=4)
        for xi, mv, qv in zip(xb + offs, meds, q75s):
            ax_b.text(xi, qv + 0.022, f"{mv:+.2f}" if mi < 3 else f"{mv:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=clr if mi >= 2 else "#444444")
    ax_b.axhline(0, color="#666666", ls=":", lw=0.9)
    n_t = [int((dec_g["tl"] == t).sum()) for t in tier_ord]
    ax_b.set_xticks(xb); ax_b.set_xticklabels([f"{t} (n={n})" for t, n in zip(tier_ord, n_t)], fontsize=8.3)
    ax_b.set_ylim(-0.10, 1.08)
    ax_b.set_ylabel(r"Conditional epithelial bleed-through $\rho(X,E|P)$ / $|\rho|$")
    ax_b.set_title("b   Signed & absolute bleed-through separate GREEN vs RED beyond biology", loc="left", pad=8)
    ax_b.legend(loc="upper left", fontsize=6.7, frameon=True, edgecolor="#DDDDDD", ncol=2)
    gg, gr = dec_g[dec_g["tl"] == "GREEN"], dec_g[dec_g["tl"] == "RED"]
    ax_b.text(0.98, 0.97,
              rf"Signed BP bleed: G ${gg['bleed_epi_bp_upd'].median():+.2f}$ vs R ${gr['bleed_epi_bp_upd'].median():+.2f}$ ($P = {fmt_p(mannwhitneyu(gg['bleed_epi_bp_upd'], gr['bleed_epi_bp_upd']).pvalue)}$)" + "\n"
              rf"Absolute BP |bleed|: G {gg['abs_bleed_bp_upd'].median():.2f} vs R {gr['abs_bleed_bp_upd'].median():.2f} ($P = {fmt_p(mannwhitneyu(gg['abs_bleed_bp_upd'], gr['abs_bleed_bp_upd']).pvalue)}$)",
              transform=ax_b.transAxes, fontsize=6.5, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))

    # ---- c: Real physical bulk BRCA24 (n=24): BayesPrism 2.2.3 conditional |bleed| vs mol_share ----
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
    ax_c.set_title("c   BRCA24 physical bulk (n = 24): conditional ρ(X,E|P) & |bleed| reduction", loc="left", pad=8)
    bg, br_ = dec_b[dec_b["tl_brca"] == "GREEN"], dec_b[dec_b["tl_brca"] == "RED"]
    p_ab_lvl = mannwhitneyu(bg["abs_bleed_bp_upd"].dropna(), br_["abs_bleed_bp_upd"].dropna()).pvalue
    p_ab_del = mannwhitneyu(bg["delta_abs_bleed_bp_upd"].dropna(), br_["delta_abs_bleed_bp_upd"].dropna()).pvalue
    r_rb, p_rb = spearmanr(dec_b["brca_sc_mol_share"], dec_b["bleed_epi_refpost"], nan_policy="omit")
    ax_c.text(0.98, 0.96,
              rf"BP abs. |bleed|: G {bg['abs_bleed_bp_upd'].median():.3f} vs R {br_['abs_bleed_bp_upd'].median():.3f} (MW $P = {p_ab_lvl:.3f}$)" + "\n"
              rf"Paired $\Delta$|bleed|: G ${bg['delta_abs_bleed_bp_upd'].median():+.3f}$ vs R ${br_['delta_abs_bleed_bp_upd'].median():+.3f}$ ($P = {p_ab_del:.4f}$)" + "\n"
              rf"RefPost $\rho(X,E|P)$ vs share: $\rho = {r_rb:+.3f}$ ($P = {p_rb:.4f}$)" + "\n"
              rf"True biological $\rho(P,E)$: G ${bg['true_rho_PE'].median():+.3f}$ vs R ${br_['true_rho_PE'].median():+.3f}$",
              transform=ax_c.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))
    ax_c.legend(loc="lower left", fontsize=7.2, frameon=True, edgecolor="#DDDDDD")

    # ---- d: BRCA24 n=24 UNIFIED par|epi comparison across Direct, BayesPrism 2.2.3, RefPost, SubHiRes ----
    ax_d = fig.add_subplot(gs[1, 1])
    xd = np.arange(3); bw = 0.19
    for mi, (col, lbl, clr) in enumerate([
        ("par_epi_direct",   "Direct bulk (unified mask)",     "#8D99AE"),
        ("par_epi_bp_upd",   "BayesPrism 2.2.3 (Gibbs+upd ψ)", TEAL),
        ("par_epi_refpost",  "RefPost (fixed ref)",            SBLUE),
        ("par_epi_subhires", "SubHiRes (zero-scRNA f)",        PLUM),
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
    n_b = [int((dec_b["tl_brca"] == t).sum()) for t in tier_ord]
    ax_d.set_xticks(xd); ax_d.set_xticklabels([f"{t} (n={n})" for t, n in zip(tier_ord, n_b)], fontsize=8.3)
    ax_d.set_ylim(-0.22, 0.85)
    ax_d.set_ylabel(r"BRCA24 physical bulk partial $\rho$ (parent intrinsic | epi)")
    ax_d.set_title("d   BRCA24 physical bulk (n = 24): unified level & paired BayesPrism gain", loc="left", pad=8)
    ax_d.legend(loc="upper right", fontsize=6.8, frameon=True, edgecolor="#DDDDDD")
    p_lvl = mannwhitneyu(bg["par_epi_bp_upd"].dropna(), br_["par_epi_bp_upd"].dropna()).pvalue
    p_gn  = mannwhitneyu(bg["gain_bp_upd_vs_direct"].dropna(), br_["gain_bp_upd_vs_direct"].dropna()).pvalue
    ax_d.text(0.02, 0.96,
              f"BP level: G {bg['par_epi_bp_upd'].median():+.3f} vs R {br_['par_epi_bp_upd'].median():+.3f} (MW P = {p_lvl:.2f})\n"
              f"Unified paired BP−Direct gain: G {bg['gain_bp_upd_vs_direct'].median():+.3f} vs R {br_['gain_bp_upd_vs_direct'].median():+.3f} (P = {p_gn:.4f})",
              transform=ax_d.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.95))

    save_both(fig, "Supplementary_Figure_17")


if __name__ == "__main__":
    make_sfig_16()
    make_sfig_17()
    print("DONE Supplementary Figures 16 & 17!")
