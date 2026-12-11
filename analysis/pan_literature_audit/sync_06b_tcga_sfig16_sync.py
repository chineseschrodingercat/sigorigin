"""Compute exact SingleR-bundle non-overlapping TCGA 30-cancer medr_excl_med_epi & nnls_excl_lk
plus full non-overlapping n=22 TCGA pruning metrics (o/p_epiA, o/p_parA, o/p_lk_z, o/p_pur)
for Figure 3d & Supplementary Figure 16."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu, rankdata

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
RES  = DATA / "pan_literature_audit" / "results"
OUT  = ROOT / "temp" / "rev2_20261211"
TEMP_TCGA = ROOT / "temp" / "tcga_deconv_tcga_deconv"
AUD_OLD   = ROOT / "temp" / "audit_recompute_20261210"

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

atlas = ReferenceAtlas(RES / "sigorigin_pancancer_ref_bundle.npz")
SIX_LINS = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
LINEAGES = list(atlas.lineages)

# Load TCGA cache
cz = np.load(TEMP_TCGA / "tcga_eb_8620_cache.npz", allow_pickle=True)
expr_mat = cz["expr_mat"]  # (20501, 8620) log2(RSEM+1)
t_genes = [str(g) for g in cz["genes"]]
t_samples = [str(s) for s in cz["samples"]]
t_gene_idx = pd.Index(t_genes)
n_tg, n_ts = expr_mat.shape

pur = pd.read_csv(TEMP_TCGA / "TCGA_ABSOLUTE_purity.tsv", sep="\t")
pur = pur[pur["call status"] == "called"].dropna(subset=["purity"]).copy()
pur["sample15"] = pur["array"].astype(str).str.slice(0, 15)
pur = pur.drop_duplicates("sample15")[["sample15", "purity"]]
cdr = pd.read_csv(TEMP_TCGA / "TCGA_CDR_survival.tsv", sep="\t", low_memory=False)
cdr["sample15"] = cdr["sample"].astype(str).str.slice(0, 15)
cdr = cdr.drop_duplicates("sample15")[["sample15", "cancer type abbreviation"]].rename(columns={"cancer type abbreviation": "cancer"})
lk = pd.read_csv(TEMP_TCGA / "TCGA_all_leuk_estimate.masked.20170107.tsv", sep="\t", header=None, names=["ct_lk", "barcode", "leuk_frac"])
lk["sample15"] = lk["barcode"].astype(str).str.slice(0, 15)
lk["leuk_frac"] = pd.to_numeric(lk["leuk_frac"], errors="coerce")
lk = lk[lk["sample15"].str.endswith("-01") & lk["leuk_frac"].notna()].groupby("sample15")["leuk_frac"].median().reset_index()
meta = pd.DataFrame({"sample15": t_samples}).merge(cdr, on="sample15", how="left").merge(pur, on="sample15", how="left").merge(lk, on="sample15", how="left")

TCGA_TO_SC9 = {
    "BLCA": "Bladder", "BRCA": "Breast", "COAD": "CRC", "READ": "CRC",
    "HNSC": "HNSCC", "KIRC": "ccRCC", "LUAD": "NSCLC", "LUSC": "NSCLC",
    "OV": "Ovarian", "PAAD": "PDAC", "SKCM": "Melanoma",
}
NON_EPI_TCGA = {"GBM", "LGG", "MESO", "PCPG", "SARC", "SKCM", "TGCT", "UVM"}
meta["group"] = np.where(meta["cancer"].isin(NON_EPI_TCGA), "Non_epithelial_solid", "Epithelial_carcinoma")
meta["seen_in_9sc"] = meta["cancer"].isin(TCGA_TO_SC9)
meta["matched_sc9_cancer"] = meta["cancer"].map(TCGA_TO_SC9).fillna("UNSEEN")

pct_mat = np.empty((n_tg, n_ts), dtype=np.float32)
for j in range(n_ts):
    pct_mat[:, j] = rankdata(expr_mat[:, j], method="average") / float(n_tg)

pur_v = meta["purity"].to_numpy(dtype=np.float64)
lk_v  = meta["leuk_frac"].to_numpy(dtype=np.float64)

len_df = pd.read_csv(AUD_OLD / "gencode_v22_union_exon_lengths.tsv", sep="\t").set_index("gene")["union_exon_bp"].to_dict()
lengths_kb = np.array([len_df.get(g, np.nan) / 1000.0 for g in t_genes], dtype=np.float64)
med_kb = float(np.nanmedian(lengths_kb))
lengths_kb_f = np.where(np.isfinite(lengths_kb) & (lengths_kb > 0.05), lengths_kb, med_kb)

def fast_medratio_and_nnls(expr_lin_gxs, excl_cancers, do_nnls=False):
    excl = {c.strip().lower() for c in (excl_cancers or [])}
    use_ci = [i for i, c in enumerate(atlas.cancers) if c.lower() not in excl]
    lin_idx = [atlas.lineages.index(l) for l in SIX_LINS]
    ref_cpm = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    ref_R   = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    for li, (lname, l_orig) in enumerate(zip(SIX_LINS, lin_idx)):
        ci_sub = [i for i in use_ci if (lname != "Neutrophil" or atlas.cancers[i] in atlas.gran_cancers)] or use_ci
        ref_cpm[li] = np.nanmedian(atlas.cancer_cpm[ci_sub, l_orig, :], axis=0)
        ref_R[li]   = np.nanmedian(atlas.cancer_R[ci_sub, l_orig, :], axis=0)
    cg = atlas.genes.intersection(t_gene_idx)
    rix = atlas.genes.get_indexer(cg); bix = t_gene_idx.get_indexer(cg)
    R_sub = np.nan_to_num(ref_cpm[:, rix], nan=0.0)
    RR_sub = np.nan_to_num(ref_R[:, rix], nan=0.0)
    R_cpm = 1e6 * R_sub / np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)
    B_all = np.maximum(expr_lin_gxs[bix, :], 0.0)
    B_cpm = 1e6 * B_all / np.maximum(B_all.sum(axis=0, keepdims=True), 1e-9)

    raw_mass = np.zeros((B_cpm.shape[1], 6), dtype=np.float64)
    nnls_idx_list = []
    for li in range(6):
        cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
        if len(cand) < 5: cand = np.where((RR_sub[li] >= 3.0) & (R_sub[li] >= 10.0))[0]
        sc = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
        top_i = cand[np.argsort(-sc)[:25]]
        raw_mass[:, li] = np.median(B_cpm[top_i, :] / np.maximum(R_cpm[li, top_i][:, None], 1e-9), axis=0)
        cand_n = np.where((RR_sub[li] >= 3.0) & (R_sub[li] >= 20.0))[0]
        sc_n = np.log1p(R_sub[li, cand_n]) * np.log1p(RR_sub[li, cand_n])
        nnls_idx_list.append(cand_n[np.argsort(-sc_n)[:60]])
    f_medr = raw_mass / np.maximum(raw_mass.sum(axis=1, keepdims=True), 1e-9)

    f_nnls = None
    if do_nnls:
        mk = np.unique(np.concatenate(nnls_idx_list))
        A = R_cpm[:, mk].T
        w_s = 1.0 / np.maximum(A.max(axis=1), 1.0)
        Aw = A * w_s[:, None]
        f_nnls = np.zeros((B_cpm.shape[1], 6), dtype=np.float64)
        for j in range(B_cpm.shape[1]):
            coef, _ = nnls(Aw, B_cpm[mk, j] * w_s)
            s = coef.sum()
            f_nnls[j] = coef / s if s > 0 else 1.0 / 6.0
    return f_medr, f_nnls

# 1. Enrich a03_tcga_30cancers_lenTPM_vs_RSEM.tsv with medr_excl_med_epi (both RSEM & TPM) + rsem_nnls_excl_lk
t30 = pd.read_csv(RES / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t").set_index("cancer")
extra_cols = {k: [] for k in ["rsem_medr_excl_med_epi", "tpm_medr_excl_med_epi", "rsem_nnls_excl_lk", "n_tumors"]}
for ct in t30.index:
    idx = np.flatnonzero(meta["cancer"].values == ct)
    seen = bool(t30.loc[ct, "seen_in_9sc"])
    excl = [str(t30.loc[ct, "matched_sc9"])] if seen else []
    lin_rsem = np.maximum(np.power(2.0, expr_mat[:, idx].astype(np.float64)) - 1.0, 0.0)
    rpk = lin_rsem / lengths_kb_f[:, None]
    lin_tpm = 1e6 * rpk / np.maximum(rpk.sum(axis=0, keepdims=True), 1e-9)

    f_rsem_excl, f_nnls_excl = fast_medratio_and_nnls(lin_rsem, excl, do_nnls=True)
    f_tpm_excl,  _           = fast_medratio_and_nnls(lin_tpm,  excl, do_nnls=False)
    lv = lk_v[idx]; vl = np.isfinite(lv)
    r_nn = float(spearmanr((f_nnls_excl[vl, 0]+f_nnls_excl[vl, 1]+f_nnls_excl[vl, 3]+f_nnls_excl[vl, 4]), lv[vl]).statistic) if vl.sum() >= 20 else np.nan
    extra_cols["rsem_medr_excl_med_epi"].append(float(np.median(f_rsem_excl[:, 2])))
    extra_cols["tpm_medr_excl_med_epi"].append(float(np.median(f_tpm_excl[:, 2])))
    extra_cols["rsem_nnls_excl_lk"].append(r_nn)
    extra_cols["n_tumors"].append(int(len(idx)))

for k, v in extra_cols.items():
    t30[k] = v
t30_out = t30.reset_index()
t30_out.to_csv(OUT / "rev2_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t", index=False)
t30_out.to_csv(RES / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t", index=False)

e22 = t30_out[t30_out["group"] == "Epithelial_carcinoma"]
ne8 = t30_out[t30_out["group"] != "Epithelial_carcinoma"]
print(f"Updated TCGA30 medr_excl_med_epi (RSEM): 22 epi={100*e22['rsem_medr_excl_med_epi'].median():.1f}% vs 8 non-epi={100*ne8['rsem_medr_excl_med_epi'].median():.1f}% "
      f"(MW P={mannwhitneyu(e22['rsem_medr_excl_med_epi'], ne8['rsem_medr_excl_med_epi']).pvalue:.2e})", flush=True)
print(f"Updated TCGA30 medr_excl_med_epi (Len-TPM): 22 epi={100*e22['tpm_medr_excl_med_epi'].median():.1f}% vs 8 non-epi={100*ne8['tpm_medr_excl_med_epi'].median():.1f}% "
      f"(MW P={mannwhitneyu(e22['tpm_medr_excl_med_epi'], ne8['tpm_medr_excl_med_epi']).pvalue:.2e})", flush=True)
for ct in ["SARC", "GBM", "PCPG", "LGG", "TGCT", "MESO", "UVM", "SKCM"]:
    r = t30_out[t30_out["cancer"] == ct].iloc[0]
    print(f"  Non-epi {ct}: RSEM epi={100*r['rsem_medr_excl_med_epi']:.1f}%, TPM epi={100*r['tpm_medr_excl_med_epi']:.1f}%")
print(f"Updated TCGA30 RSEM NNLS(excl) 22 epi={e22['rsem_nnls_excl_lk'].median():+.3f}", flush=True)

# 2. Full non-overlapping n=22 TCGA pruning audit (o/p_epiA, o/p_parA, o/p_lk_z, o/p_pur, o/p_lk)
mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_genes_map = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}
ps_df = pd.read_csv(RES / "pruning_strict_summary.tsv", sep="\t")
pf_df = pd.read_csv(RES / "pruning_strict_by_fold.tsv", sep="\t")
m_df  = pd.read_csv(RES / "master_141sigs_multimodal_audit.tsv", sep="\t").set_index("signature")

pr_rescuable = ps_df[ps_df["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"])].copy()
pr_fold_cores = {(r["signature"], r["held_out_cancer"]): [g for g in str(r["kept_genes"]).split(";") if g] for _, r in pf_df.iterrows()}

# Consensus cores from full SingleR bundle
common_idx = atlas.genes
full_R = {}
for pi, pname in enumerate(LINEAGES):
    use_cs = [j for j, c in enumerate(atlas.cancers) if (pname != "Neutrophil" or c in atlas.gran_cancers)]
    st_R = atlas.cancer_R[use_cs, pi, :]; st_c = atlas.cancer_cpm[use_cs, pi, :]
    with np.errstate(all="ignore"):
        mR = np.nanmedian(st_R, axis=0)
        fp = np.nanmean(st_c > 0.5, axis=0)
    full_R[pi] = np.where(np.isfinite(mR) & (fp >= 0.5), mR, 0.0)
pr_cons_cores = {
    r["signature"]: [g for g in sig_genes_map[r["signature"]] if g in common_idx and full_R[LINEAGES.index(r["named_parent"])][common_idx.get_loc(g)] >= 3.0]
    for _, r in pr_rescuable.iterrows()
}

def resolve_tcga(gl):
    ix, seen = [], set()
    for g in gl:
        cand = g if g in t_gene_idx else HGNC_ALIAS_MAP.get(g, g)
        if cand in t_gene_idx:
            pos = int(t_gene_idx.get_loc(cand))
            if pos not in seen:
                seen.add(pos); ix.append(pos)
    return np.array(ix, dtype=int)

EPI_ANCHOR = resolve_tcga(["EPCAM", "KRT8", "KRT18", "KRT19"])
PAR_ANCHOR = {
    "T_NK":       resolve_tcga(sig_genes_map["Bagaev_T_cells"]),
    "B":          resolve_tcga(sig_genes_map["TLS / B-cell"]),
    "myeloid":    resolve_tcga(sig_genes_map["Bagaev_Macrophages"]),
    "stroma":     resolve_tcga(sig_genes_map["Bagaev_CAF"]),
    "Neutrophil": resolve_tcga(sig_genes_map["Bagaev_Neutrophil_signature"]),
}
epi_cancers = sorted(meta.loc[meta["group"] == "Epithelial_carcinoma", "cancer"].unique())
c_idx = {ct: np.flatnonzero(meta["cancer"].values == ct) for ct in epi_cancers}

# Precompute z-scored anchors per cancer
def z_score_vec(gix, idx):
    sub = expr_mat[gix][:, idx]
    z = (sub - sub.mean(axis=1, keepdims=True)) / np.maximum(sub.std(axis=1, keepdims=True), 1e-6)
    return z.mean(axis=0)

epiA_pct = pct_mat[EPI_ANCHOR, :].mean(axis=0)
parA_pct = {p: pct_mat[ix, :].mean(axis=0) for p, ix in PAR_ANCHOR.items()}

rows = []
for _, r in pr_rescuable.iterrows():
    sig = r["signature"]; par = r["named_parent"]
    if par == "epithelial": continue
    g_o = resolve_tcga(sig_genes_map[sig])
    sc_o_pct = pct_mat[g_o, :].mean(axis=0)

    vals = {k: [] for k in ["o_pur", "p_pur", "o_pur_seen", "p_pur_seen", "o_pur_un", "p_pur_un",
                            "o_lk", "p_lk", "o_lk_z", "p_lk_z", "o_epiA", "p_epiA", "o_parA", "p_parA"]}
    for ct in epi_cancers:
        idx = c_idx[ct]
        core_g = pr_fold_cores.get((sig, TCGA_TO_SC9[ct]), []) if ct in TCGA_TO_SC9 else pr_cons_cores[sig]
        g_p = resolve_tcga(core_g)
        if len(g_p) < 2: continue
        sc_p_pct = pct_mat[g_p, :].mean(axis=0)
        sc_o_z = z_score_vec(g_o, idx)
        sc_p_z = z_score_vec(g_p, idx)

        ro_pur = float(spearmanr(sc_o_pct[idx], pur_v[idx]).statistic)
        rp_pur = float(spearmanr(sc_p_pct[idx], pur_v[idx]).statistic)
        vals["o_pur"].append(ro_pur); vals["p_pur"].append(rp_pur)
        if ct in TCGA_TO_SC9:
            vals["o_pur_seen"].append(ro_pur); vals["p_pur_seen"].append(rp_pur)
        else:
            vals["o_pur_un"].append(ro_pur); vals["p_pur_un"].append(rp_pur)

        vals["o_epiA"].append(float(spearmanr(sc_o_pct[idx], epiA_pct[idx]).statistic))
        vals["p_epiA"].append(float(spearmanr(sc_p_pct[idx], epiA_pct[idx]).statistic))
        vals["o_parA"].append(float(spearmanr(sc_o_pct[idx], parA_pct[par][idx]).statistic))
        vals["p_parA"].append(float(spearmanr(sc_p_pct[idx], parA_pct[par][idx]).statistic))

        vl = np.isfinite(lk_v[idx])
        if vl.sum() >= 20:
            vals["o_lk"].append(float(spearmanr(sc_o_pct[idx[vl]], lk_v[idx[vl]]).statistic))
            vals["p_lk"].append(float(spearmanr(sc_p_pct[idx[vl]], lk_v[idx[vl]]).statistic))
            vals["o_lk_z"].append(float(spearmanr(sc_o_z[vl], lk_v[idx[vl]]).statistic))
            vals["p_lk_z"].append(float(spearmanr(sc_p_z[vl], lk_v[idx[vl]]).statistic))

    rows.append(dict(
        signature=sig, named_parent=par, strict_class=r["strict_class"],
        sc_epi_leads_pct=float(m_df.loc[sig, "pct_epi_leads"]),
        n_orig=int(r["n_orig"]), med_fold_kept=float(r["med_fold_kept"]),
        o_pur=float(np.median(vals["o_pur"])), p_pur=float(np.median(vals["p_pur"])),
        delta_pur_22epi=float(np.median(np.array(vals["p_pur"]) - np.array(vals["o_pur"]))),
        delta_pur_10seen_foldexcl=float(np.median(np.array(vals["p_pur_seen"]) - np.array(vals["o_pur_seen"]))),
        delta_pur_12unseen=float(np.median(np.array(vals["p_pur_un"]) - np.array(vals["o_pur_un"]))),
        o_lk=float(np.median(vals["o_lk"])), p_lk=float(np.median(vals["p_lk"])),
        o_lk_z=float(np.median(vals["o_lk_z"])), p_lk_z=float(np.median(vals["p_lk_z"])),
        o_epiA=float(np.median(vals["o_epiA"])), p_epiA=float(np.median(vals["p_epiA"])),
        o_parA=float(np.median(vals["o_parA"])), p_parA=float(np.median(vals["p_parA"])),
    ))

tpr_full = pd.DataFrame(rows)
tpr_full.to_csv(OUT / "rev2_tcga_pruning_nonoverlapping.tsv", sep="\t", index=False)
tpr_full.to_csv(RES / "tcga_pruning_nonoverlapping.tsv", sep="\t", index=False)

print(f"\n=== FULL NON-OVERLAPPING TCGA PRUNING (n={len(tpr_full)}) ===", flush=True)
for co, cp, nm in [("o_epiA", "p_epiA", "Epi anchor"), ("o_parA", "p_parA", "Parent anchor"),
                   ("o_pur", "p_pur", "DNA purity"), ("o_lk_z", "p_lk_z", "DNA-meth leuk z")]:
    p = wilcoxon(tpr_full[co], tpr_full[cp]).pvalue
    print(f"  All {len(tpr_full)} {nm:15s}: {tpr_full[co].median():+.3f} -> {tpr_full[cp].median():+.3f} (W P={p:.2e})")
imm = tpr_full[tpr_full["named_parent"].isin(["T_NK", "B", "myeloid", "Neutrophil"])]
print(f"  Immune n={len(imm)} DNA-meth leuk z: {imm['o_lk_z'].median():+.3f} -> {imm['p_lk_z'].median():+.3f} (W P={wilcoxon(imm['o_lk_z'], imm['p_lk_z']).pvalue:.2e})")
imm_ec = imm[imm["sc_epi_leads_pct"] >= 15.0]
print(f"  Epi-contam Immune (epi>=15%, n={len(imm_ec)}) DNA-meth leuk z: {imm_ec['o_lk_z'].median():+.3f} -> {imm_ec['p_lk_z'].median():+.3f} (W P={wilcoxon(imm_ec['o_lk_z'], imm_ec['p_lk_z']).pvalue:.2e})")
ec_all = tpr_full[tpr_full["sc_epi_leads_pct"] >= 15.0]
print(f"  Epi-contam All (epi>=15%, n={len(ec_all)}) EpiA: {ec_all['o_epiA'].median():+.3f} -> {ec_all['p_epiA'].median():+.3f} (W P={wilcoxon(ec_all['o_epiA'], ec_all['p_epiA']).pvalue:.2e}) | "
      f"ParA: {ec_all['o_parA'].median():+.3f} -> {ec_all['p_parA'].median():+.3f} (W P={wilcoxon(ec_all['o_parA'], ec_all['p_parA']).pvalue:.2e})")
print(tpr_full[["signature", "named_parent", "sc_epi_leads_pct", "o_epiA", "p_epiA", "o_parA", "p_parA", "o_lk_z", "p_lk_z"]].to_string(index=False))
