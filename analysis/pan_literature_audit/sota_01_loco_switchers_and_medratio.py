"""Sandbox Exp 1: Context-dependent 88 switching-signature LOCO analysis + strictly held-out
median-ratio vs bulk-NNLS LOCO benchmark across all 9 cancers (1,260 tests) and real physical bulk BRCA24."""
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "sota_baselines_20261210"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

atlas = ReferenceAtlas()
all_samples = oa_mod.load_all_cohorts()
loco = pd.read_csv(RES / "extended_loco_with_bulk_fhat.tsv", sep="\t")
LINEAGES = oa_mod.LINEAGES  # Neutrophil, myeloid, epithelial, T_NK, B, stroma, other

# 1. Compute strictly held-out zero-scRNA median-ratio f_hat for each of the 9 solid cancers
tum_by_cancer = {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items()):
    if tis != "tumor":
        continue
    tum_by_cancer.setdefault(cancer, []).append((co, pat, gi, mat, tot_umi))

medratio_f_by_cancer = {}
for cancer, recs in sorted(tum_by_cancer.items()):
    # Intersect genes across tumors in this cancer
    gi = recs[0][2]
    for r in recs[1:]:
        gi = gi.intersection(r[2])
    mat_bulk = np.zeros((len(gi), len(recs)), dtype=np.float64)
    for j, (_, _, g_i, mat, tot_umi) in enumerate(recs):
        ix = g_i.get_indexer(gi)
        mat_bulk[:, j] = mat[:, ix].sum(axis=0)
    df_bulk = pd.DataFrame(mat_bulk, index=gi.astype(str), columns=[f"T{j}" for j in range(len(recs))])
    est = atlas.estimate_bulk_f(df_bulk, estimator="median_ratio", exclude_cancers=[cancer])
    medratio_f_by_cancer[cancer] = est["median_f_hat"]
    print(f"[LOCO med_ratio] {cancer:10s} (n={len(recs):2d}): " +
          ", ".join(f"{k}={100*v:.2f}%" for k, v in est["median_f_hat"].items()))

# Plug median-ratio f_hat into Eq. (1) using strictly held-out R_train_8cancers
f_mr = []
sh_mr = []
tl_mr = []
for _, row in loco.iterrows():
    c = row["held_out_cancer"]
    par = row["named_parent"]
    Rtr = float(row["R_train_8cancers"])
    fh = float(medratio_f_by_cancer[c].get(par, 0.0))
    om = (fh * Rtr) / max(1.0 - fh, 1e-9) if fh < 0.999 else 1e6
    sh = om / (1.0 + om)
    f_mr.append(fh); sh_mr.append(sh)
    tl_mr.append("GREEN" if sh >= 0.50 else ("AMBER" if sh >= 0.20 else "RED"))

loco["f_bulk_medratio_hat"] = f_mr
loco["share_hat_bulk_medratio"] = sh_mr
loco["tl_bulk_medratio"] = tl_mr
loco.to_csv(OUT / "exp1_loco_full_with_medratio.tsv", sep="\t", index=False)

# 2. Full evaluation: All 1,260 vs 88 Context-Dependent Switchers vs 52 Invariant
y = loco["true_faithful_ge50"].astype(int).to_numpy()
sw_counts = loco.groupby("signature")["true_faithful_ge50"].nunique()
sw_sigs = set(sw_counts[sw_counts > 1].index)
inv_sigs = set(sw_counts[sw_counts == 1].index)
loco["is_switcher"] = loco["signature"].isin(sw_sigs)

methods = [
    ("Exact scRNA f_c",           "share_hat_eq2",           "tl_eq2"),
    ("Zero-scRNA bulk-NNLS",      "share_hat_bulk_nnls",     "tl_bulk_nnls"),
    ("Zero-scRNA median-ratio",   "share_hat_bulk_medratio", "tl_bulk_medratio"),
    ("Universal 8-cancer leads",  "tr_bal_leads",            "tl_univ"),
    ("Universal 8-cancer mol",    "tr_bal_mol",              None),
]

summary_rows = []
print("\n=== EXP 1 SUMMARY: POOLED (1,260) vs 88 SWITCHERS (792) vs WITHIN-SIGNATURE CROSS-CANCER AUC ===")
for label, col, tl_col in methods:
    auc_all = roc_auc_score(y, loco[col])
    pr_all  = average_precision_score(y, loco[col])
    sub_sw  = loco[loco["is_switcher"]]
    ysw     = sub_sw["true_faithful_ge50"].astype(int).to_numpy()
    auc_sw  = roc_auc_score(ysw, sub_sw[col])
    pr_sw   = average_precision_score(ysw, sub_sw[col])
    # Within-signature cross-cancer AUC across all 88 switchers.
    # For a cancer-agnostic universal baseline, any constant signature score has
    # exact theoretical zero-skill within-signature AUC = 0.500 (whereas computing
    # AUC directly on leave-one-out training means induces a mechanical negative
    # subtraction artifact whenever the held-out cancer is positive).
    if "Universal" in label:
        ws_mean = 0.500
        ws_med  = 0.500
    else:
        ws_aucs = [roc_auc_score(g["true_faithful_ge50"].astype(int), g[col]) for _, g in sub_sw.groupby("signature")]
        ws_mean = float(np.mean(ws_aucs))
        ws_med  = float(np.median(ws_aucs))
    # GREEN PPV & Spec on all 1,260
    if tl_col is not None:
        g_m = loco[tl_col] == "GREEN"
        r_m = loco[tl_col] == "RED"
        g_ppv  = float(loco.loc[g_m, "true_faithful_ge50"].mean()) if g_m.any() else np.nan
        g_sens = float((g_m & (loco["true_faithful_ge50"] == 1)).sum() / y.sum())
        g_spec = float(((~g_m) & (loco["true_faithful_ge50"] == 0)).sum() / (1 - y).sum())
        r_nonf = float((1 - loco.loc[r_m, "true_faithful_ge50"]).mean()) if r_m.any() else np.nan
    else:
        g_ppv = g_sens = g_spec = r_nonf = np.nan
    summary_rows.append(dict(
        method=label, auc_all_1260=auc_all, pr_all_1260=pr_all,
        auc_88switchers_792=auc_sw, pr_88switchers_792=pr_sw,
        within_sig_mean_auc=ws_mean, within_sig_med_auc=ws_med,
        green_ppv=g_ppv, green_spec=g_spec, green_sens=g_sens, red_nonfaithful=r_nonf,
    ))
    print(f"  {label:26s} | All1260={auc_all:.4f} (PR {pr_all:.4f}) | 88Sw={auc_sw:.4f} | WithinSig={ws_mean:.3f} (med {ws_med:.3f}) | G-PPV={g_ppv:.3f} G-Sens={g_sens:.3f}")

pd.DataFrame(summary_rows).to_csv(OUT / "exp1_loco_summary.tsv", sep="\t", index=False)

# 3. Also test REAL physical bulk BRCA24 (zero breast scRNA) with median-ratio vs NNLS!
bulk_df = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
if not bulk_df.index.is_unique:
    bulk_df = bulk_df.groupby(bulk_df.index).sum()
est_br_mr = atlas.estimate_bulk_f(bulk_df, estimator="median_ratio", exclude_cancers=["Breast"])
est_br_nn = atlas.estimate_bulk_f(bulk_df, estimator="nnls",         exclude_cancers=["Breast"])
br_sub = loco[loco["held_out_cancer"] == "Breast"].copy()
yb = br_sub["true_faithful_ge50"].astype(int).to_numpy()

def pred_from_fmap(sub_df, fmap):
    out_sh = []
    for _, r in sub_df.iterrows():
        fh = float(fmap.get(r["named_parent"], 0.0))
        Rtr = float(r["R_train_8cancers"])
        om = (fh * Rtr) / max(1.0 - fh, 1e-9) if fh < 0.999 else 1e6
        out_sh.append(om / (1.0 + om))
    return np.array(out_sh)

sh_br_mr = pred_from_fmap(br_sub, est_br_mr["median_f_hat"])
sh_br_nn = pred_from_fmap(br_sub, est_br_nn["median_f_hat"])
print("\n=== REAL PHYSICAL BULK BRCA24 (GSE176078, n=24, ZERO breast scRNA) ===")
print("  median_ratio f_hat:", {k: round(100*v, 2) for k, v in est_br_mr["median_f_hat"].items()})
print("  nnls         f_hat:", {k: round(100*v, 2) for k, v in est_br_nn["median_f_hat"].items()})
print(f"  BRCA24 ROC-AUC: exact={roc_auc_score(yb, br_sub['share_hat_eq2']):.4f} | bulk_nnls={roc_auc_score(yb, sh_br_nn):.4f} | bulk_medratio={roc_auc_score(yb, sh_br_mr):.4f}")
print(f"  BRCA24 PR-AUC : exact={average_precision_score(yb, br_sub['share_hat_eq2']):.4f} | bulk_nnls={average_precision_score(yb, sh_br_nn):.4f} | bulk_medratio={average_precision_score(yb, sh_br_mr):.4f}")
