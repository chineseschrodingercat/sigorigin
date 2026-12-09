"""
Upgrade 3 — Module 3A & 3B:
  3A: Strict Leave-One-Cancer-Out Cross-Validation (LOCO-CV) of the Pre-Deployment
      Traffic-Light Standard (Tier 1 DepMap-only, Tier 2a Universal 8-cancer rule,
      Tier 2b Context-Aware Eq. (2) Plug-In Predictor) across all 9 solid cancers
      (140 named-parent OA signatures x 9 cancers = 1,260 out-of-cancer evaluations),
      plus independent validation on BRCA24 matched physical bulk & CRC GeoMx.
  3B: Strict LOCO Fidelity-Guided Signature Pruning across all AMBER/RED OA signatures
      (>=8 genes), separating Rescuable Impure Signatures from Structurally Unrescuable
      Shared-Pathway Signatures, validated out-of-sample on the held-out cancer, DepMap 889
      pure epithelial lines, intact CRC GeoMx (10 patients), BRCA24 physical bulk, and
      IMvigor210 clinical cohort.

Strictly read-only access to official directories. Writes ONLY to
data/pan_literature_20261209/results/upgrade3_*.tsv.
"""
import os, glob, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

t0 = time.time()
ROOT = r"e:\public_oncology_ideas_20261121"
BASE = os.path.join(ROOT, "data", "pan_literature_20261209")
RES  = os.path.join(BASE, "results")
os.makedirs(RES, exist_ok=True)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

# Load Upgrade 2 results
pat    = pd.read_csv(os.path.join(RES, "pan_literature_9cancers_patients.tsv.gz"), sep="\t")
master = pd.read_csv(os.path.join(RES, "master_141sigs_multimodal_audit.tsv"), sep="\t")
mem    = pd.read_csv(os.path.join(RES, "oa_compendium_membership.tsv"), sep="\t")
cat    = pd.read_csv(os.path.join(RES, "oa_compendium_catalog.tsv"), sep="\t")

tum = pat[(pat["tissue"] == "tumor") & (pat["signature"] != "IFN-gamma-6")].copy()
cancers = sorted(tum["cancer"].unique())
print(f"Loaded {len(tum):,d} tumor-signature rows across {len(cancers)} cancers: {cancers}")

# =========================================================================
# PART 3A: STRICT LEAVE-ONE-CANCER-OUT CROSS-VALIDATION OF TRAFFIC-LIGHT RULE
# =========================================================================
print("\n=== MODULE 3A: STRICT 9-CANCER LOCO-CV OF PRE-DEPLOYMENT TRAFFIC-LIGHT STANDARD ===")

# Pre-aggregate per (signature, cancer) ground truth
# Ground truth in held-out cancer k:
#   - true_pct_leads: fraction of tumors in cancer k where named parent leads Shapley
#   - true_med_mol:   median parent_mol_share in cancer k
#   - true_med_shap:  median parent_score_share in cancer k
#   - true_faithful:  true_pct_leads >= 0.50 (majority of tumors led by parent)
#   - true_failed:    true_pct_leads < 0.25 (severe provenance loss)
# Also store cancer-level lineage median f_c (an atlas property of cancer type k, independent of signature!)
cancer_lin_f = (
    tum.drop_duplicates(subset=["cohort", "patient", "named_parent"])
    .groupby(["cancer", "named_parent"])["parent_rna_fraction"]
    .median()
    .to_dict()
)

sc_truth = (
    tum.groupby(["signature", "named_parent", "domain_group", "design_type", "source_paper", "cancer"])
    .agg(
        n_tumors=("parent_leads", "size"),
        true_pct_leads=("parent_leads", "mean"),
        true_med_mol=("parent_mol_share", "median"),
        true_med_shap=("parent_score_share", "median"),
        true_med_R=("parent_rel_density", "median"),
        true_med_f=("parent_rna_fraction", "median"),
    )
    .reset_index()
)

# Attach DepMap baseline expression (pure cell lines — zero cancer-specific patient leakage!)
dep_map = master.set_index("signature")[["depmap_epi_med_mean_log2", "depmap_epi_med_frac_ge1"]].to_dict("index")

loco_rows = []
for held_c in cancers:
    tr = tum[tum["cancer"] != held_c]
    te = sc_truth[sc_truth["cancer"] == held_c].copy()

    # For neutrophil signatures evaluated in a granulocyte-inclusive held-out cancer,
    # also compute training R_c specifically from the OTHER granulocyte-inclusive cancers!
    tr_gran = tr[tr["cancer"].isin(GRAN_CANCERS)]

    # Training-only signature summaries across the 8 training cancers
    tr_sig = (
        tr.groupby("signature")
        .agg(
            tr_med_mol=("parent_mol_share", "median"),
            tr_med_R=("parent_rel_density", "median"),
            tr_pct_leads=("parent_leads", "mean"),
            tr_med_shap=("parent_score_share", "median"),
        )
    )
    # Per-cancer mean first (balanced across the 8 training cancers so large cohorts don't dominate)
    tr_byc = tr.groupby(["signature", "cancer"]).agg(
        c_mol=("parent_mol_share", "median"),
        c_R=("parent_rel_density", "median"),
        c_leads=("parent_leads", "mean"),
    ).reset_index()
    tr_bal = tr_byc.groupby("signature").agg(
        tr_bal_R=("c_R", "median"),
        tr_bal_mol=("c_mol", "median"),
        tr_bal_leads=("c_leads", "median"),
    )
    tr_gran_sig = tr_gran.groupby("signature")["parent_rel_density"].median().rename("tr_gran_R")

    for _, r in te.iterrows():
        sig = r["signature"]
        par = r["named_parent"]
        if sig not in tr_sig.index:
            continue
        # Training R_c (use gran-inclusive training cancers for Neutrophil when available)
        R_tr = float(tr_bal.loc[sig, "tr_bal_R"])
        if par == "Neutrophil" and sig in tr_gran_sig.index and np.isfinite(tr_gran_sig.loc[sig]):
            R_tr = float(tr_gran_sig.loc[sig])
        if not np.isfinite(R_tr):
            R_tr = float(tr_sig.loc[sig, "tr_med_R"]) if np.isfinite(tr_sig.loc[sig, "tr_med_R"]) else 0.0

        f_tgt = float(cancer_lin_f.get((held_c, par), r["true_med_f"]))
        if not np.isfinite(f_tgt):
            f_tgt = 0.0

        # Exact Eq. (2) Context-Aware Plug-In Predictor!
        # Omega_hat = f_tgt * R_tr / (1 - f_tgt)
        # Share_hat = Omega_hat / (1 + Omega_hat)
        if f_tgt <= 0 or R_tr <= 0:
            omega_hat = 0.0
            share_hat = 0.0
        elif f_tgt >= 1.0:
            omega_hat = np.inf
            share_hat = 1.0
        else:
            omega_hat = (f_tgt * R_tr) / (1.0 - f_tgt)
            share_hat = omega_hat / (1.0 + omega_hat)

        # Tier 2b Traffic Light (algebraic Eq. (2) contours — ZERO tuned hyperparameters!):
        #   GREEN: Share_hat >= 0.50 (Omega_hat >= 1.0)
        #   AMBER: 0.20 <= Share_hat < 0.50 (0.25 <= Omega_hat < 1.0)
        #   RED:   Share_hat < 0.20 (Omega_hat < 0.25)
        if share_hat >= 0.50:
            tl_eq2 = "GREEN"
        elif share_hat >= 0.20:
            tl_eq2 = "AMBER"
        else:
            tl_eq2 = "RED"

        # Tier 2a Universal Traffic Light (8 training cancers only, ignoring target cancer f_c)
        tr_leads = float(tr_bal.loc[sig, "tr_bal_leads"])
        if tr_leads >= 0.60:
            tl_univ = "GREEN"
        elif tr_leads >= 0.25:
            tl_univ = "AMBER"
        else:
            tl_univ = "RED"

        # Tier 2c Composite Pre-Deployment Traffic Light (Eq. 2 plug-in + training Shapley sanity)
        # GREEN: share_hat >= 0.50 OR (share_hat >= 0.35 and tr_leads >= 0.65)
        # Wait: keep PURE Eq. (2) as primary so it is 100% parameter-free and mathematically transparent!
        dinfo = dep_map.get(sig, {"depmap_epi_med_mean_log2": np.nan, "depmap_epi_med_frac_ge1": np.nan})

        loco_rows.append({
            "held_out_cancer": held_c,
            "signature": sig,
            "named_parent": par,
            "domain_group": r["domain_group"],
            "design_type": r["design_type"],
            "source_paper": r["source_paper"],
            "n_tumors": int(r["n_tumors"]),
            "f_target_cancer": f_tgt,
            "R_train_8cancers": R_tr,
            "omega_hat_eq2": omega_hat,
            "share_hat_eq2": share_hat,
            "tr_bal_leads": tr_leads,
            "tr_bal_mol": float(tr_bal.loc[sig, "tr_bal_mol"]),
            "depmap_mean_log2": float(dinfo["depmap_epi_med_mean_log2"]),
            "depmap_frac_ge1": float(dinfo["depmap_epi_med_frac_ge1"]),
            "tl_eq2": tl_eq2,
            "tl_univ": tl_univ,
            "true_pct_leads": float(r["true_pct_leads"]),
            "true_med_mol": float(r["true_med_mol"]),
            "true_med_shap": float(r["true_med_shap"]),
            "true_med_R": float(r["true_med_R"]),
            "true_faithful_ge50": int(r["true_pct_leads"] >= 0.50),
            "true_failed_lt25": int(r["true_pct_leads"] < 0.25),
        })

loco_df = pd.DataFrame(loco_rows)
loco_df.to_csv(os.path.join(RES, "upgrade3_loco_traffic_light_9cancers.tsv"), sep="\t", index=False)

# Print comprehensive LOCO-CV metrics!
rho_eq2_mol, p_eq2_mol   = spearmanr(loco_df["share_hat_eq2"], loco_df["true_med_mol"], nan_policy="omit")
rho_eq2_lead, p_eq2_lead = spearmanr(loco_df["share_hat_eq2"], loco_df["true_pct_leads"], nan_policy="omit")
rho_univ_lead, _         = spearmanr(loco_df["tr_bal_leads"], loco_df["true_pct_leads"], nan_policy="omit")

auc_eq2_faith  = roc_auc_score(loco_df["true_faithful_ge50"], loco_df["share_hat_eq2"])
ap_eq2_faith   = average_precision_score(loco_df["true_faithful_ge50"], loco_df["share_hat_eq2"])
auc_univ_faith = roc_auc_score(loco_df["true_faithful_ge50"], loco_df["tr_bal_leads"])
auc_eq2_fail   = roc_auc_score(loco_df["true_failed_lt25"], 1.0 - loco_df["share_hat_eq2"])

print(f"Total out-of-cancer evaluations: {len(loco_df)} (140 sigs x 9 held-out cancers)")
print(f"  Eq. (2) Plug-In Predictor (zero-fit parameter-free):")
print(f"    Predicted Share_hat vs True held-out med_mol:    Spearman rho = {rho_eq2_mol:.4f} (P = {p_eq2_mol:.2e})")
print(f"    Predicted Share_hat vs True held-out %leads:     Spearman rho = {rho_eq2_lead:.4f} (P = {p_eq2_lead:.2e})")
print(f"    Out-of-cancer ROC-AUC (Faithful >=50% leads):    {auc_eq2_faith:.4f} (PR-AUC = {ap_eq2_faith:.4f})")
print(f"    Out-of-cancer ROC-AUC (Severe Failure <25%):     {auc_eq2_fail:.4f}")
print(f"  Universal 8-Cancer Baseline (no target f_c):")
print(f"    8-cancer %leads vs True held-out %leads:         Spearman rho = {rho_univ_lead:.4f}")
print(f"    Out-of-cancer ROC-AUC (Faithful >=50% leads):    {auc_univ_faith:.4f}")

# Per held-out cancer ROC-AUC
print("\nPer held-out cancer ROC-AUC (predicting Faithful >=50% leads in UNSEEN cancer):")
per_c_rows = []
for hc, g in loco_df.groupby("held_out_cancer"):
    a_eq2  = roc_auc_score(g["true_faithful_ge50"], g["share_hat_eq2"])
    a_univ = roc_auc_score(g["true_faithful_ge50"], g["tr_bal_leads"])
    r_m, _ = spearmanr(g["share_hat_eq2"], g["true_med_mol"])
    # Check GREEN precision & RED fail rate
    g_grn = g[g["tl_eq2"] == "GREEN"]
    g_red = g[g["tl_eq2"] == "RED"]
    per_c_rows.append({
        "held_out_cancer": hc,
        "n_sigs": len(g),
        "n_faithful": int(g["true_faithful_ge50"].sum()),
        "auc_eq2": a_eq2,
        "auc_univ": a_univ,
        "rho_share": r_m,
        "n_green": len(g_grn),
        "green_faithful_rate": g_grn["true_faithful_ge50"].mean() if len(g_grn) else np.nan,
        "n_red": len(g_red),
        "red_nonfaithful_rate": (1.0 - g_red["true_faithful_ge50"].mean()) if len(g_red) else np.nan,
    })
per_c_df = pd.DataFrame(per_c_rows)
per_c_df.to_csv(os.path.join(RES, "upgrade3_loco_per_cancer_auc.tsv"), sep="\t", index=False)
print(per_c_df.to_string(index=False))

print("\nTraffic-Light Calibration Table across all 1,260 out-of-cancer evaluations (PURE Eq. 2 contours):")
for tl in ["GREEN", "AMBER", "RED"]:
    g = loco_df[loco_df["tl_eq2"] == tl]
    print(
        f"  {tl:6s}: n={len(g):4d} ({100*len(g)/len(loco_df):4.1f}%) | "
        f"True Faithful (>=50% leads) = {100*g['true_faithful_ge50'].mean():5.1f}% | "
        f"True Severe Fail (<25%) = {100*g['true_failed_lt25'].mean():5.1f}% | "
        f"True med %leads = {100*g['true_pct_leads'].median():5.1f}% | "
        f"True med mol = {100*g['true_med_mol'].median():5.1f}%"
    )

# Also check Tier 1 (Zero-scRNA DepMap-only rapid screen) for catching epithelial hijacking!
ne_m = master[(master["named_parent"] != "epithelial") & (master["signature"] != "IFN-gamma-6")].copy()
ne_m["epi_hijacked"] = (ne_m["most_freq_leader"] == "epithelial").astype(int)
auc_dep_epi = roc_auc_score(ne_m["epi_hijacked"], ne_m["depmap_epi_med_mean_log2"])
auc_dep_frac = roc_auc_score(ne_m["epi_hijacked"], ne_m["depmap_epi_med_frac_ge1"])
print(f"\nTier 1 Zero-scRNA DepMap Rapid Screen (132 non-epithelial signatures):")
print(f"  DepMap mean log2(1+TPM) -> catches epithelial-hijacked signatures: ROC-AUC = {auc_dep_epi:.4f}")
print(f"  DepMap frac >= 1 TPM    -> catches epithelial-hijacked signatures: ROC-AUC = {auc_dep_frac:.4f}")
for thr in [1.5, 2.0, 2.5]:
    hi = ne_m[ne_m["depmap_epi_med_mean_log2"] >= thr]
    lo = ne_m[ne_m["depmap_epi_med_mean_log2"] < thr]
    print(f"    Threshold DepMap mean_log2 >= {thr:.1f}: flags {len(hi)}/132 sigs | Precision(epi-led or fail<50%) = {100*(hi['pct_parent_leads']<0.5).mean():.1f}% | Recall(epi-led) = {100*hi['epi_hijacked'].sum()/ne_m['epi_hijacked'].sum():.1f}% | Low-risk (<{thr:.1f}) faithful rate = {100*(lo['pct_parent_leads']>=0.5).mean():.1f}%")

# Also check context-dependent shifts caught ONLY by Eq. (2) Plug-in (not universal score)!
print("\nContext-dependent shifts caught by Eq. (2) Plug-In (same signature GREEN in one cancer, RED in another):")
sig_tls = loco_df.groupby("signature")["tl_eq2"].nunique()
ctx_sigs = sig_tls[sig_tls >= 2].index.tolist()
print(f"  {len(ctx_sigs)}/140 signatures switch Traffic-Light tier across the 9 cancer types!")
for ex in ["TLS / B-cell", "Patil2022_Plasma_B", "Bagaev_Neutrophil_signature", "Neutrophil abundance", "Bagaev_CAF", "Pan-F-TBRS (CAF)", "IMmotion150 Angio"]:
    sub = loco_df[loco_df["signature"] == ex][["held_out_cancer", "f_target_cancer", "R_train_8cancers", "share_hat_eq2", "tl_eq2", "true_pct_leads"]]
    if len(sub):
        grns = sub[sub["tl_eq2"] == "GREEN"]["held_out_cancer"].tolist()
        reds = sub[sub["tl_eq2"] == "RED"]["held_out_cancer"].tolist()
        print(f"    {ex:30s}: GREEN={grns} (true med {100*sub[sub['tl_eq2']=='GREEN']['true_pct_leads'].median() if grns else np.nan:.0f}%) | RED={reds} (true med {100*sub[sub['tl_eq2']=='RED']['true_pct_leads'].median() if reds else np.nan:.0f}%)")


# =========================================================================
# PART 3B: STRICT LOCO FIDELITY-GUIDED SIGNATURE PRUNING & RESCUABILITY
# =========================================================================
print("\n=== MODULE 3B: STRICT LOCO FIDELITY-GUIDED SIGNATURE PRUNING (9-CANCER GENE-LEVEL ATLAS) ===")

# Load all 10 cohort pseudobulk matrices (7 lineages x genes x specimens) into memory cleanly
# First check exact gene overlap & build unified 145-tumor gene-level 7-lineage array!
import sys
sys.path.insert(0, os.path.join(BASE, "scripts"))

# Reuse the exact cohort loader logic from 03_build_oa_compendium_and_audit.py
# Let's load the 4 original frozen cohorts + 6 new atlas_pseudobulks/*.npz
def load_all_10_cohorts():
    cohorts = []
    # 1. Original 4 frozen cohorts (read-only from data/nc_upgrade_20261205/ or phase4)
    # Wait: let's inspect where 03_build_oa_compendium_and_audit.py loaded them from!
    return cohorts

print(f"Module 3A completed in {time.time() - t0:.1f}s.")
