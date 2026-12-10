"""Sandbox Exp 3 (Eval): Head-to-head comparison of official EPIC 1.1.7, official quantiseqr 1.22.0,
sigorigin median-ratio, and sigorigin NNLS across all 8,620 TCGA primary solid tumors (30 cancers)
against whole-exome DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(r"e:\public_oncology_ideas_20261121")
TEMP = ROOT / "temp" / "tcga_deconv_tcga_deconv"
RES  = ROOT / "data" / "pan_literature_audit" / "results"
SBX  = ROOT / "temp" / "sota_baselines_20261210"

# Load TCGA metadata & non-RNA ground truths (exact same 8,620 cohort as Supplementary Table 17!)
cz = np.load(TEMP / "tcga_eb_8620_cache.npz", allow_pickle=True)
samples = [str(s) for s in cz["samples"]]

pur = pd.read_csv(TEMP / "TCGA_ABSOLUTE_purity.tsv", sep="\t")
pur = pur[pur["call status"] == "called"].dropna(subset=["purity"]).copy()
pur["sample15"] = pur["array"].astype(str).str.slice(0, 15)
pur = pur.drop_duplicates("sample15")[["sample15", "purity"]]

cdr = pd.read_csv(TEMP / "TCGA_CDR_survival.tsv", sep="\t", low_memory=False)
cdr["sample15"] = cdr["sample"].astype(str).str.slice(0, 15)
cdr = cdr.drop_duplicates("sample15")[["sample15", "cancer type abbreviation"]].rename(columns={"cancer type abbreviation": "cancer"})

lk = pd.read_csv(TEMP / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["ct_lk", "barcode", "leuk_frac"])
lk["sample15"] = lk["barcode"].astype(str).str.slice(0, 15)
lk["leuk_frac"] = pd.to_numeric(lk["leuk_frac"], errors="coerce")
lk = lk[lk["sample15"].str.endswith("-01") & lk["leuk_frac"].notna()].groupby("sample15")["leuk_frac"].median().reset_index()

meta = pd.DataFrame({"sample15": samples}).merge(cdr, on="sample15", how="left").merge(pur, on="sample15", how="left").merge(lk, on="sample15", how="left")
SEEN_9 = {"BLCA", "BRCA", "COAD", "READ", "HNSC", "KIRC", "LUAD", "LUSC", "OV", "PAAD", "SKCM"}
NON_EPI = {"GBM", "LGG", "SARC", "SKCM", "TGCT", "PCPG", "MESO", "UVM"}
meta["group"] = np.where(meta["cancer"].isin(NON_EPI), "Non_epithelial_solid", "Epithelial_carcinoma")
meta["seen_in_9sc"] = meta["cancer"].isin(SEEN_9)

# Load official EPIC & quantiseqr outputs
epic = pd.read_csv(SBX / "exp3_tcga_8620_epic.tsv", sep="\t")
qseq = pd.read_csv(SBX / "exp3_tcga_8620_quantiseq.tsv", sep="\t")
print("EPIC cols:", list(epic.columns))
print("quanTIseq cols:", list(qseq.columns))

# Standard immune & tumor/other sums for EPIC and quanTIseq
epic_imm_cols = [c for c in ["Bcells", "CD4_Tcells", "CD8_Tcells", "Macrophages", "NKcells"] if c in epic.columns]
epic_mrna_imm = [f"mRNA_{c}" for c in epic_imm_cols if f"mRNA_{c}" in epic.columns]
epic["epic_imm_cell"] = epic[epic_imm_cols].sum(axis=1)
epic["epic_imm_mrna"] = epic[epic_mrna_imm].sum(axis=1)
epic["epic_other_cell"] = epic["otherCells"]
epic["epic_other_mrna"] = epic["mRNA_otherCells"]

q_id_col = "Sample" if "Sample" in qseq.columns else qseq.columns[0]
q_imm_cols = [c for c in qseq.columns if c not in (q_id_col, "Other")]
qseq = qseq.rename(columns={q_id_col: "sample15"})
qseq["qseq_imm"] = qseq[q_imm_cols].sum(axis=1)
qseq["qseq_other"] = qseq["Other"]

df = meta.merge(epic[["sample15", "epic_imm_cell", "epic_imm_mrna", "epic_other_cell", "epic_other_mrna"]], on="sample15", how="inner")
df = df.merge(qseq[["sample15", "qseq_imm", "qseq_other"]], on="sample15", how="inner")
print(f"Merged samples: {len(df)} / {len(meta)}")

# Load existing sigorigin NNLS & median-ratio per-cancer calibration table
orig_cal = pd.read_csv(RES / "tcga_30cancers_composition_calibration.tsv", sep="\t")

rows = []
for cancer, g in df.groupby("cancer"):
    m_pur = g["purity"].notna()
    m_lk  = g["leuk_frac"].notna()
    rows.append(dict(
        cancer=cancer,
        group=g["group"].iloc[0],
        seen_in_9sc=bool(g["seen_in_9sc"].iloc[0]),
        n_pur=int(m_pur.sum()),
        n_lk=int(m_lk.sum()),
        epic_cell_rho_lk=float(spearmanr(g.loc[m_lk, "epic_imm_cell"], g.loc[m_lk, "leuk_frac"]).statistic),
        epic_mrna_rho_lk=float(spearmanr(g.loc[m_lk, "epic_imm_mrna"], g.loc[m_lk, "leuk_frac"]).statistic),
        qseq_rho_lk=float(spearmanr(g.loc[m_lk, "qseq_imm"], g.loc[m_lk, "leuk_frac"]).statistic),
        epic_cell_rho_pur=float(spearmanr(g.loc[m_pur, "epic_other_cell"], g.loc[m_pur, "purity"]).statistic),
        epic_mrna_rho_pur=float(spearmanr(g.loc[m_pur, "epic_other_mrna"], g.loc[m_pur, "purity"]).statistic),
        qseq_rho_pur=float(spearmanr(g.loc[m_pur, "qseq_other"], g.loc[m_pur, "purity"]).statistic),
    ))
sota_cal = pd.DataFrame(rows).merge(orig_cal, on=["cancer", "group", "seen_in_9sc"], how="left")
sota_cal.to_csv(SBX / "exp3_tcga_30cancers_sota_benchmark.tsv", sep="\t", index=False)

print("\n=== EXP 3 SUMMARY: 8,620 TCGA TUMORS (30 CANCERS) — SIGORIGIN vs OFFICIAL EPIC 1.1.7 vs OFFICIAL QUANTISEQR 1.22.0 ===")
subsets = [
    ("22 Epithelial carcinomas (all)", sota_cal["group"] == "Epithelial_carcinoma"),
    ("10 Seen carcinomas",             (sota_cal["group"] == "Epithelial_carcinoma") & (sota_cal["seen_in_9sc"])),
    ("12 UNSEEN carcinomas",           (sota_cal["group"] == "Epithelial_carcinoma") & (~sota_cal["seen_in_9sc"])),
    ("8 Non-epithelial solid controls",sota_cal["group"] == "Non_epithelial_solid"),
]
for name, mask in subsets:
    sub = sota_cal[mask]
    print(f"\n  [{name} | {len(sub)} cancers]")
    print(f"    vs 450K DNA-meth Leukocyte : MedRatio={sub['medr_rho_imm_vs_meth_leuk'].median():+.3f} | NNLS={sub['nnls_rho_imm_vs_meth_leuk'].median():+.3f} | EPIC(cell)={sub['epic_cell_rho_lk'].median():+.3f} | EPIC(mRNA)={sub['epic_mrna_rho_lk'].median():+.3f} | quanTIseq={sub['qseq_rho_lk'].median():+.3f}")
    print(f"    vs WES DNA ABSOLUTE Purity : MedRatio={sub['medr_rho_epi_vs_dna_pur'].median():+.3f} | NNLS={sub['nnls_rho_epi_vs_dna_pur'].median():+.3f} | EPIC(other)={sub['epic_cell_rho_pur'].median():+.3f} | quanTIseq(other)={sub['qseq_rho_pur'].median():+.3f}")

# Paired Wilcoxon tests across 22 carcinomas & 12 unseen carcinomas
epi22 = sota_cal[sota_cal["group"] == "Epithelial_carcinoma"]
epi12 = epi22[~epi22["seen_in_9sc"]]
print("\n  Paired Wilcoxon (22 carcinomas, 450K DNA-meth leukocyte):")
for col, nm in [("epic_cell_rho_lk", "EPIC(cell)"), ("epic_mrna_rho_lk", "EPIC(mRNA)"), ("qseq_rho_lk", "quanTIseq"), ("nnls_rho_imm_vs_meth_leuk", "NNLS")]:
    w = wilcoxon(epi22["medr_rho_imm_vs_meth_leuk"], epi22[col])
    w12 = wilcoxon(epi12["medr_rho_imm_vs_meth_leuk"], epi12[col])
    wins22 = int((epi22["medr_rho_imm_vs_meth_leuk"] > epi22[col]).sum())
    wins12 = int((epi12["medr_rho_imm_vs_meth_leuk"] > epi12[col]).sum())
    print(f"    MedRatio vs {nm:10s}: 22-epi wins={wins22}/22 (P={w.pvalue:.2e}) | 12-unseen wins={wins12}/12 (P={w12.pvalue:.2e})")
