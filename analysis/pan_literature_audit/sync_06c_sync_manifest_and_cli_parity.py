"""Refresh loco_fold_manifest.tsv, loco_switchers_summary.tsv, and sigorigin_cli_parity_audit.tsv
strictly from the final Rev2 SingleR-reannotated atlas, Rev2 LOCO table, and Rev2 sigorigin CLI/API."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(r"e:\public_oncology_ideas_20261121")
RES = ROOT / "data/pan_literature_audit/results"

# 1. Refresh loco_fold_manifest.tsv with exact Rev2 annotation tier & specimen site metadata
manifest_rows = [
    ("Bladder",  "Bladder",            1,  8, False, "Primary",    "SingleR_2.16.0_with_2marker_bounds", 8, 9, 137, 4, 5, "CRC;HNSCC;NSCLC;PDAC", "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("Breast",   "BRCA_Wu",            1, 26, False, "Primary",    "Author",                             8, 9, 119, 4, 5, "CRC;HNSCC;NSCLC;PDAC", "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("CRC",      "CRC",                1, 11, True,  "Primary",    "Author",                             8, 9, 134, 3, 4, "HNSCC;NSCLC;PDAC",     "HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("HNSCC",    "HNSCC_Bill",         1, 23, True,  "Primary",    "Author",                             8, 9, 122, 3, 4, "CRC;NSCLC;PDAC",       "CRC;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("Melanoma", "Melanoma",           1, 22, False, "Metastatic", "Hybrid_author_malignant_plus_2marker", 8, 9, 123, 4, 5, "CRC;HNSCC;NSCLC;PDAC", "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("NSCLC",    "NSCLC;NSCLC_Salcher",2, 22, True,  "Primary",    "Author",                             8, 8, 123, 3, 3, "CRC;HNSCC;PDAC",       "CRC;HNSCC_Bill;PDAC_Steele"),
    ("Ovarian",  "HGSOC_Ovarian",      1, 11, False, "Metastatic", "Author",                             8, 9, 134, 4, 5, "CRC;HNSCC;NSCLC;PDAC", "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
    ("PDAC",     "PDAC_Steele",        1, 16, True,  "Primary",    "SingleR_2.16.0_with_2marker_bounds", 8, 9, 129, 3, 4, "CRC;HNSCC;NSCLC",      "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher"),
    ("ccRCC",    "ccRCC_Vilnius",      1,  6, False, "Primary",    "Author",                             8, 9, 139, 4, 5, "CRC;HNSCC;NSCLC;PDAC", "CRC;HNSCC_Bill;NSCLC;NSCLC_Salcher;PDAC_Steele"),
]
df_man = pd.DataFrame(manifest_rows, columns=[
    "held_out_cancer", "test_cohorts", "n_test_cohorts", "n_test_patients",
    "granulocyte_inclusive_test", "specimen_site", "annotation_tier",
    "n_train_cancers", "n_train_cohorts", "n_train_patients",
    "n_train_gran_cancers", "n_train_gran_cohorts", "train_gran_cancers", "train_gran_cohorts"
])
df_man.to_csv(RES / "loco_fold_manifest.tsv", sep="\t", index=False)
print(f"[OK] loco_fold_manifest.tsv ({len(df_man)} folds)")

# 2. Refresh loco_switchers_summary.tsv from exact Rev2 loco_with_bulk_fhat_and_medratio.tsv
loco = pd.read_table(RES / "loco_with_bulk_fhat_and_medratio.tsv")
y = loco["true_faithful_ge50"].astype(int).values
prosp_mask = loco["is_prospective_train8_switcher"].astype(bool).values
retro_mask = loco["is_retrospective_9c_switcher"].astype(bool).values
retro_sigs = sorted(loco.loc[retro_mask, "signature"].unique())
print(f"Prospective training-only switchers: n={prosp_mask.sum()} pairs, pos={y[prosp_mask].sum()}")
print(f"Retrospective 9-cancer switchers: {len(retro_sigs)} sigs, n={retro_mask.sum()} pairs, pos={y[retro_mask].sum()}")

methods = [
    ("Exact scRNA f_c",          "share_hat_exact",    "tl_exact"),
    ("Universal 8-cancer leads", "tr_bal_leads_univ",  "tl_univ"),
    ("Zero-scRNA bulk-NNLS",     "share_hat_nnls",     "tl_nnls"),
    ("Zero-scRNA median-ratio",  "share_hat_medratio", "tl_medratio"),
]
rows = []
for mname, col, tl_col in methods:
    sc = loco[col].values.astype(float)
    tl = loco[tl_col].astype(str).values
    auc_all = roc_auc_score(y, sc)
    pr_all = average_precision_score(y, sc)
    auc_prosp = roc_auc_score(y[prosp_mask], sc[prosp_mask])
    pr_prosp = average_precision_score(y[prosp_mask], sc[prosp_mask])
    auc_retro = roc_auc_score(y[retro_mask], sc[retro_mask])
    pr_retro = average_precision_score(y[retro_mask], sc[retro_mask])
    ws_aucs = []
    for s in retro_sigs:
        sub = loco[loco["signature"] == s]
        ws_aucs.append(roc_auc_score(sub["true_faithful_ge50"].astype(int).values, sub[col].values))
    green = tl == "GREEN"
    red = tl == "RED"
    ppv = float(y[green].mean()) if green.sum() else np.nan
    spec = float((~green[y == 0]).mean())
    sens = float(green[y == 1].mean())
    red_nf = float((y[red] == 0).mean()) if red.sum() else np.nan
    rows.append({
        "method": mname,
        "auc_all_1260": auc_all,
        "pr_all_1260": pr_all,
        "n_prosp_switchers": int(prosp_mask.sum()),
        "auc_prosp_switchers": auc_prosp,
        "pr_prosp_switchers": pr_prosp,
        "n_retro_switchers_sigs": len(retro_sigs),
        "auc_retro_switchers": auc_retro,
        "pr_retro_switchers": pr_retro,
        "within_sig_mean_auc": float(np.mean(ws_aucs)),
        "within_sig_med_auc": float(np.median(ws_aucs)),
        "green_n": int(green.sum()),
        "green_fp": int((y[green] == 0).sum()),
        "green_ppv": ppv,
        "green_spec": spec,
        "green_sens": sens,
        "red_n": int(red.sum()),
        "red_nonfaithful": red_nf,
    })
df_sw = pd.DataFrame(rows)
df_sw.to_csv(RES / "loco_switchers_summary.tsv", sep="\t", index=False)
print("[OK] loco_switchers_summary.tsv:")
print(df_sw[["method", "auc_all_1260", "auc_prosp_switchers", "green_n", "green_fp", "green_ppv", "red_nonfaithful"]].to_string(index=False))

# 3. Refresh sigorigin_cli_parity_audit.tsv from pruning_strict_summary.tsv (exact 22 evaluated cores)
ps = pd.read_table(RES / "pruning_strict_summary.tsv")
print("strict_class value counts:", ps["strict_class"].value_counts().to_dict())
cores = ps[ps["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"])].copy()
assert len(cores) == 22, f"Expected 22 evaluated cores, got {len(cores)}"
print(f"Found {len(cores)} cores with CLI screening:")
parity_rows = []
for _, r in cores.iterrows():
    paper_st = str(r["strict_class"])
    cli_st = str(r["cli_state_screen_status"])
    paper_pass = ("PASS" in paper_st.upper())
    cli_pass = (cli_st == "PASS")
    parity_rows.append({
        "signature": r["signature"],
        "named_parent": r["named_parent"],
        "paper_status": paper_st,
        "paper_rho_drop": float(r["strict_rho_drop"]),
        "paper_rho_part": float(r["strict_rho_part_050"]),
        "cli_status": cli_st,
        "cli_rho_drop": float(r["cli_rho_drop"]),
        "cli_rho_part": float(r["cli_rho_part"]),
        "match": bool(paper_pass == cli_pass),
    })
df_par = pd.DataFrame(parity_rows)
df_par.to_csv(RES / "sigorigin_cli_parity_audit.tsv", sep="\t", index=False)
print(f"[OK] sigorigin_cli_parity_audit.tsv ({df_par['match'].sum()}/{len(df_par)} exact parity)")
print(df_par[["signature", "paper_status", "cli_status", "paper_rho_drop", "cli_rho_drop", "match"]].to_string(index=False))
