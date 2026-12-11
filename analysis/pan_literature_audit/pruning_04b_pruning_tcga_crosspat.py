"""Step 4B + 4C + 4D (R3-M4, R1-M4, R2-M4, R1-M5, R1-M3, A1, A2):
1. Strict fold-specific pruning on the updated SingleR 9-cancer atlas + exact CLI vs paper parity
   + same-cancer matched clinical AUC checks on Melanoma (5 cohorts) & ccRCC (Braun, n=172)
   alongside IMvigor210 (explicitly reconciling Bladder n=8 single-fold vs 9-fold median, R3-M4).
2. Pan-TCGA 8,620-tumor audit (R1-M4 & R2-M4):
   - Includes >=2-gene signatures (recovering Rooney2015_CYT -> exact 141 rows, 140 single-lineage).
   - Splits 30 TCGA cancers strictly into 10 seen epithelial (4,070), 12 unseen epithelial (3,109),
     1 seen non-epithelial (SKCM, 103), and 7 unseen non-epithelial (1,313).
   - Emits exact per-figure inclusion manifests for Fig. 2d & Fig. 2e (with & without IFN-gamma-6).
   - Re-evaluates updated normalized SingleR sigorigin median_ratio on BOTH RSEM-CPM and GENCODE v22
     Len-TPM vs cached official quanTIseq 1.22.0 and EPIC 1.1.7 outputs.
   - Re-evaluates TCGA pruning validation using strictly non-overlapping cancer-excluded cores!
3. Cross-patient covariance (n=134 8-cohort & n=145 9-cancer), 24-primary-published-study
   leave-one-study-out (R1-M5), master 141-signature table, and GeoMx IFN/Stress reconciliation (R1-M3).
"""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "rev2_20261211"
SR_DIR = OUT / "singler_pseudobulks"
TEMP_TCGA = ROOT / "temp" / "tcga_deconv_tcga_deconv"
AUD_OLD   = ROOT / "temp" / "audit_recompute_20261210"
SBX_OLD   = ROOT / "temp" / "sota_baselines_20261210"

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

LINEAGES = oa_mod.LINEAGES
SIX_LINS = LINEAGES[:6]
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}
ANCHOR_MAP = {
    "T_NK": "Bagaev_T_cells",
    "myeloid": "Bagaev_Macrophages",
    "stroma": "Bagaev_CAF",
    "B": "Bagaev_B_cells",
    "Neutrophil": "Bagaev_Neutrophil_signature",
}

# Load updated SingleR atlas
all_samples_sr = dict(oa_mod.load_all_cohorts())
for npz_p, canc in [(SR_DIR / "Bladder_Tran_SingleR.npz", "Bladder"),
                    (SR_DIR / "PDAC_Steele_SingleR.npz", "PDAC")]:
    d = np.load(npz_p, allow_pickle=True)
    gi = pd.Index(d["genes"].astype(str))
    ks, arr = d["keys"], d["counts"]
    for i in range(len(ks)):
        co, pat, tis = str(ks[i][0]), str(ks[i][1]), str(ks[i][2])
        all_samples_sr[(co, pat, tis)] = (gi, arr[i], arr[i].sum(axis=1), canc)

atlas = ReferenceAtlas(str(OUT / "sigorigin_pancancer_ref_bundle_rev2.npz"))
bundle = np.load(OUT / "sigorigin_pancancer_ref_bundle_rev2.npz", allow_pickle=True)
common_idx = pd.Index(bundle["genes"].astype(str))
b_cancers = [str(x) for x in bundle["cancers"]]
b_R = bundle["cancer_R"]
b_cpm = bundle["cancer_cpm"]

cat_df = pd.read_csv(RES / "oa_compendium_catalog.tsv", sep="\t")
mem_df = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_genes_map = {s: g["gene"].astype(str).tolist() for s, g in mem_df.groupby("signature")}
pat_df_sr = pd.read_csv(OUT / "rev2_pan_literature_9cancers_patients_singler.tsv.gz", sep="\t")
tum_sr = pat_df_sr[(pat_df_sr["tissue"] == "tumor") & (pat_df_sr["signature"] != "IFN-gamma-6")].copy()

tum_by_cancer = {}
parent_ranks = {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples_sr.items()):
    if tis != "tumor":
        continue
    tum_by_cancer.setdefault(cancer, []).append((co, pat, gi, mat, tot_umi))
    r_by_l = {}
    for li in range(7):
        if tot_umi[li] >= 500:
            r_by_l[li] = rankdata(mat[li], method="average") / len(gi)
    parent_ranks.setdefault(cancer, []).append((co, pat, gi, tot_umi, r_by_l))
cancers = sorted(tum_by_cancer.keys())

def partial_spearman(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 5:
        return np.nan
    rx, ry, rz = rankdata(x[m]), rankdata(y[m]), rankdata(z[m])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    if np.std(rz) < 1e-12:
        return float(np.corrcoef(rx, ry)[0, 1])
    bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(bx) < 1e-12 or np.std(by) < 1e-12:
        return np.nan
    return float(np.corrcoef(bx, by)[0, 1])

def partial_spearman_2cov(x, y, z1, z2):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z1) & np.isfinite(z2)
    if m.sum() < 6:
        return np.nan
    rx, ry, r1, r2 = rankdata(x[m]), rankdata(y[m]), rankdata(z1[m]), rankdata(z2[m])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    X = np.column_stack([np.ones(m.sum()), r1, r2])
    bx = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    by = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    if np.std(bx) < 1e-12 or np.std(by) < 1e-12:
        return np.nan
    return float(np.corrcoef(bx, by)[0, 1])

# =====================================================================
# 1. CROSS-PATIENT COVARIANCE (n=134 8-cohort & n=145 9-cancer) + 24-STUDY LOSO (R1-M5)
# =====================================================================
print("=== 1. CROSS-PATIENT COVARIANCE & 24-STUDY LEAVE-ONE-STUDY-OUT ===", flush=True)
def log2_cpm(c, t):
    return np.log2(1.0 + (c / max(t, 1.0)) * 1e6)

def zmat(M):
    sd = M.std(axis=0, ddof=1)
    mu = M.mean(axis=0)
    out = np.zeros_like(M)
    ok = sd > 1e-12
    out[:, ok] = (M[:, ok] - mu[ok]) / sd[ok]
    return out

def run_crosspatient(grouping_mode):
    groups = {}
    for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples_sr.items()):
        if tis != "tumor":
            continue
        if grouping_mode == "8_cohorts_n134":
            if co not in {"CRC", "NSCLC_Salcher", "PDAC_Steele", "HNSCC_Bill", "BRCA_Wu", "Melanoma", "HGSOC_Ovarian", "Bladder"}:
                continue
            key = co
        else:
            key = cancer
        groups.setdefault(key, []).append((co, pat, gi, mat, tot_umi, cancer))
    gran_keys = {"CRC", "NSCLC", "NSCLC_Salcher", "PDAC", "PDAC_Steele", "HNSCC", "HNSCC_Bill"}
    cache = {}
    for gk, recs in groups.items():
        gi = recs[0][2]
        for r in recs[1:]:
            gi = gi.intersection(r[2])
        n_p, n_g = len(recs), len(gi)
        whole_lc = np.zeros((n_p, n_g))
        tot_cpm = np.zeros((n_p, n_g))
        part_cpm = np.zeros((7, n_p, n_g))
        raw_c_all = np.zeros((n_p, n_g))
        raw_mat_lin = np.zeros((7, n_p, n_g))
        t_all_arr = np.zeros(n_p)
        lf = np.zeros((7, n_p))
        for pi_r, (co, pat, g_i, mat, tot_umi, canc) in enumerate(recs):
            pos = g_i.get_indexer(gi)
            ms = mat[:, pos]
            t_all = float(tot_umi.sum())
            c_all = ms.sum(axis=0)
            t_all_arr[pi_r] = t_all
            raw_c_all[pi_r] = c_all
            raw_mat_lin[:, pi_r, :] = ms
            whole_lc[pi_r] = log2_cpm(c_all, t_all)
            tot_cpm[pi_r] = (c_all / max(t_all, 1.0)) * 1e6
            for li in range(7):
                lf[li, pi_r] = tot_umi[li] / max(t_all, 1.0)
                part_cpm[li, pi_r] = (ms[li] / max(t_all, 1.0)) * 1e6
        cache[gk] = (gi, zmat(whole_lc), tot_cpm, part_cpm, lf, raw_c_all, raw_mat_lin, t_all_arr)

    rows = []
    for _, crow in cat_df.iterrows():
        sig = crow["signature"]
        if sig == "IFN-gamma-6":
            continue
        par = crow["named_parent"]; p_idx = LINEAGES.index(par)
        gl = sig_genes_map[sig]
        use_ks = [k for k in groups if k in gran_keys] if par == "Neutrophil" else list(groups.keys())
        vsh_l, abl_t_l = [], []
        for gk in use_ks:
            gi, zw, tot_cpm, part_cpm, lf, raw_c_all, raw_mat_lin, t_all_arr = cache[gk]
            ix = np.unique(gi.get_indexer(gl)); ix = ix[ix >= 0]
            if len(ix) < 2 or (lf[p_idx] > 0).sum() < 5:
                continue
            sw = zw[:, ix].mean(axis=1)
            targ_c_abl = raw_c_all[:, ix] - raw_mat_lin[p_idx, :, :][:, ix]
            sa_t = zmat(np.log2(1.0 + (targ_c_abl / np.maximum(t_all_arr[:, None], 1.0)) * 1e6)).mean(axis=1)
            if np.std(sw) > 1e-12 and np.std(sa_t) > 1e-12:
                abl_t_l.append(1.0 - float(spearmanr(sw, sa_t).statistic))
            tc_sub = tot_cpm[:, ix]; pc_sub = part_cpm[p_idx][:, ix]
            sds = tc_sub.std(axis=0, ddof=1); ok = sds > 1e-12
            if ok.any():
                stot = (tc_sub[:, ok] / sds[ok]).mean(axis=1)
                spar = (pc_sub[:, ok] / sds[ok]).mean(axis=1)
                vtot = np.var(stot, ddof=1)
                if vtot > 1e-12:
                    vsh_l.append(float(np.cov(stot, spar, ddof=1)[0, 1] / vtot))
        rows.append(dict(
            signature=sig, named_parent=par, design_type=crow["design_type"],
            med_crosspat_var_share=float(np.nanmedian(vsh_l)) if vsh_l else np.nan,
            med_target_only_ablation_drop=float(np.nanmedian(abl_t_l)) if abl_t_l else np.nan,
        ))
    return pd.DataFrame(rows)

cp134 = run_crosspatient("8_cohorts_n134")
cp145 = run_crosspatient("9_cancers_n145")
cp134.to_csv(OUT / "rev2_crosspatient_8cohorts_n134.tsv", sep="\t", index=False)
cp145.to_csv(OUT / "rev2_crosspatient_9cancers_n145.tsv", sep="\t", index=False)

# Build updated master 141-signature summary table (SingleR PDAC/Bladder!)
elig_mask = ~((tum_sr["named_parent"] == "Neutrophil") & (~tum_sr["cancer"].isin(GRAN_CANCERS)))
t_el = tum_sr[elig_mask].copy()
t_el["epi_leads"] = (t_el["leading_lineage"] == "epithelial")
sig_sum = t_el.groupby("signature").agg(
    total_tumors=("parent_leads", "size"),
    n_cancers=("cancer", "nunique"),
    pct_mol_gt50=("parent_mol_share", lambda s: float((s > 0.5).mean()) * 100.0),
    pct_parent_leads=("parent_leads", lambda s: float(s.mean()) * 100.0),
    pct_epi_leads=("epi_leads", lambda s: float(s.mean()) * 100.0),
    med_f=("parent_rna_fraction", "median"),
    med_R=("parent_rel_density", "median"),
    med_mol_share=("parent_mol_share", "median"),
    med_shapley=("parent_score_share", "median"),
).reset_index()

for lbl, cpdf in [("8 cohorts (n=134)", cp134), ("9 cancers (n=145)", cp145)]:
    m = sig_sum.merge(cpdf[["signature", "med_crosspat_var_share", "med_target_only_ablation_drop"]], on="signature", how="inner")
    m = m.merge(cat_df[["signature", "design_type", "source_paper"]], on="signature", how="left")
    id_m = m[m["design_type"] == "Lineage_identity"]
    sh_m = m[m["design_type"] == "Within_lineage_shared_pathway"]
    r_eq = spearmanr(m["med_mol_share"], m["med_crosspat_var_share"], nan_policy="omit")
    print(f"  [{lbl}]: cov share Identity={id_m['med_crosspat_var_share'].median()*100:.1f}% vs Shared={sh_m['med_crosspat_var_share'].median()*100:.1f}% | Eq1 vs cov rho={r_eq.statistic:.4f} (P={r_eq.pvalue:.2e})", flush=True)

# R1-M5: Leave-one-published-study-out over strictly 24 published primary studies (excluding 2 study-curated panels)
sig_ext = sig_sum.merge(cat_df[["signature", "named_parent", "design_type", "source_paper", "doi_or_id", "primary_file"]], on="signature", how="left")
sig_ext["is_external_published"] = ~sig_ext["source_paper"].str.startswith("Curated")
ext_only = sig_ext[sig_ext["is_external_published"]].copy()
pub_studies = sorted(ext_only["source_paper"].unique())
assert len(pub_studies) == 24, f"Expected 24 published studies, got {len(pub_studies)}"
loso_rows = []
for st in pub_studies:
    sub = ext_only[ext_only["source_paper"] != st]
    id_v = sub[sub["design_type"] == "Lineage_identity"]["pct_parent_leads"]
    sh_v = sub[sub["design_type"] == "Within_lineage_shared_pathway"]["pct_parent_leads"]
    loso_rows.append(dict(omitted_study=st, n_id=len(id_v), n_sh=len(sh_v),
                          id_med=id_v.median(), sh_med=sh_v.median(),
                          gap_pp=id_v.median() - sh_v.median(),
                          mw_p=mannwhitneyu(id_v, sh_v).pvalue))
loso_df = pd.DataFrame(loso_rows)
loso_df.to_csv(OUT / "rev2_loso_24_published_studies.tsv", sep="\t", index=False)
print(f"  [R1-M5 LOSO across 24 external published studies]: gap range = [{loso_df['gap_pp'].min():.1f}, {loso_df['gap_pp'].max():.1f}] pp, max MW P = {loso_df['mw_p'].max():.2e}", flush=True)

# Same-study same-parent paired contrast check (R1-M2)
same_rows = []
for (st, par), g in ext_only[ext_only["design_type"].isin(["Lineage_identity", "Within_lineage_shared_pathway"])].groupby(["source_paper", "named_parent"]):
    id_g = g[g["design_type"] == "Lineage_identity"]["pct_parent_leads"]
    sh_g = g[g["design_type"] == "Within_lineage_shared_pathway"]["pct_parent_leads"]
    if len(id_g) > 0 and len(sh_g) > 0:
        same_rows.append(dict(study=st, parent=par, n_id=len(id_g), n_sh=len(sh_g),
                              id_med=id_g.median(), sh_med=sh_g.median(), gap_pp=id_g.median() - sh_g.median()))
same_df = pd.DataFrame(same_rows)
print(f"  [R1-M2 Same-study same-parent contrasts]: {len(same_df)} pairs across {same_df['study'].nunique()} studies, {(same_df['gap_pp']>0).sum()}/{len(same_df)} positive (median gap {same_df['gap_pp'].median():+.1f} pp)", flush=True)

# =====================================================================
# 2. STRICT FOLD-SPECIFIC PRUNING ON UPDATED SINGLER ATLAS + SAME-CANCER MELANOMA/ccRCC CHECKS (R3-M4)
# =====================================================================
print("\n=== 2. STRICT FOLD-SPECIFIC PRUNING + CLI PARITY + SAME-CANCER CLINICAL CHECKS (R3-M4) ===", flush=True)
def get_train_gene_R(held_c, pi):
    par_name = LINEAGES[pi]
    tr_cs = [j for j, c in enumerate(b_cancers) if c != held_c and (par_name != "Neutrophil" or c in GRAN_CANCERS)]
    st_R = b_R[tr_cs, pi, :]; st_c = b_cpm[tr_cs, pi, :]
    with np.errstate(all="ignore"):
        mR = np.nanmedian(st_R, axis=0)
        fp = np.nanmean(st_c > 0.5, axis=0)
    return np.where(np.isfinite(mR) & (fp >= 0.5), mR, 0.0)

def get_full_gene_R(pi):
    par_name = LINEAGES[pi]
    use_cs = [j for j, c in enumerate(b_cancers) if (par_name != "Neutrophil" or c in GRAN_CANCERS)]
    st_R = b_R[use_cs, pi, :]; st_c = b_cpm[use_cs, pi, :]
    with np.errstate(all="ignore"):
        mR = np.nanmedian(st_R, axis=0)
        fp = np.nanmean(st_c > 0.5, axis=0)
    return np.where(np.isfinite(mR) & (fp >= 0.5), mR, 0.0)

def eval_genes_on_tumors(genes_list, pi, recs):
    leads, mols = [], []
    for co, pat, gi, mat, tot_umi in recs:
        ix = np.unique(gi.get_indexer(genes_list)); ix = ix[ix >= 0]
        if len(ix) < 2: continue
        mol = mat[:, ix].sum(axis=1); tm = mol.sum()
        if tm <= 0 or tot_umi.sum() <= 0: continue
        sh = oa_mod.shapley_fast(mat, ix)
        if not np.all(np.isfinite(sh)): continue
        leads.append(1.0 if int(np.argmax(sh)) == pi else 0.0)
        mols.append(float(mol[pi] / tm))
    if not leads: return np.nan, np.nan, 0
    return float(np.mean(leads)), float(np.median(mols)), len(leads)

def eval_state_in_cancer(canc, pi, orig_g, kept_g, drop_g, anch_g):
    so, sp, sd, sa, dep = [], [], [], [], []
    for co, pat, gi, tot_umi, r_by_l in parent_ranks[canc]:
        if pi not in r_by_l: continue
        rp = r_by_l[pi]
        def mg(gl):
            if not gl: return np.nan
            ix = np.unique(gi.get_indexer(gl)); ix = ix[ix >= 0]
            return float(rp[ix].mean()) if len(ix) >= 2 else np.nan
        so.append(mg(orig_g)); sp.append(mg(kept_g)); sd.append(mg(drop_g)); sa.append(mg(anch_g))
        dep.append(float(tot_umi[pi]))
    if len(so) < 5:
        return dict(n_pat=len(so), rho_op=np.nan, rho_pd=np.nan, prho_ctrl_a=np.nan, prho_ctrl_a_dep=np.nan)
    so, sp, sd, sa, dep = map(np.array, (so, sp, sd, sa, dep))
    def s_sr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(spearmanr(a[m], b[m]).statistic) if (m.sum() >= 5 and np.std(a[m]) > 1e-12 and np.std(b[m]) > 1e-12) else np.nan
    return dict(n_pat=len(so), rho_op=s_sr(so, sp), rho_pd=s_sr(sp, sd),
                prho_ctrl_a=partial_spearman(so, sp, sa), prho_ctrl_a_dep=partial_spearman_2cov(so, sp, sa, dep))

train_R_cache = {(hc, pi): get_train_gene_R(hc, pi) for hc in cancers for pi in range(7)}
full_R_cache = {pi: get_full_gene_R(pi) for pi in range(7)}

# Identify failing signatures (<50% parent leads on updated SingleR atlas, >=6 genes, non-epithelial? check all <50%!)
sig_meta_sr = sig_sum.merge(cat_df[["signature", "named_parent", "design_type", "n_genes"]], on="signature", how="left")
failing_sr = sig_meta_sr[(sig_meta_sr["pct_parent_leads"] < 50.0) & (sig_meta_sr["n_genes"] >= 6)].copy()
print(f"  Failing signatures (<50% parent leads, >=6 genes) on SingleR atlas: n={len(failing_sr)}", flush=True)

# Load IMvigor210 + Braun ccRCC + Melanoma clinical cohorts for matched-cancer checks (R3-M4)!
imv_raw = pd.read_csv(ROOT / "source code/cibersortx_imvigor210/data/IMvigor210_linear_TPM_298.tsv.gz", sep="\t", index_col=0)
imv_meta = pd.read_csv(ROOT / "source code/cibersortx_imvigor210/data/IMvigor210_label_assignments.tsv", sep="\t")
c_id = [c for c in imv_meta.columns if "id" in c.lower() or "sample" in c.lower() or "pat" in c.lower()][0]
c_ob = [c for c in imv_meta.columns if "obs" in c.lower() or "resp" in c.lower() or "label" in c.lower()][0]
imv_ym = imv_meta.set_index(c_id)[c_ob].to_dict()
imv_samps = [s for s in imv_raw.columns if s in imv_ym]
imv_y = np.array([int(imv_ym[s]) for s in imv_samps])
imv_log2 = np.log2(1.0 + np.maximum(imv_raw[imv_samps].to_numpy(dtype=np.float64), 0.0)).T
imv_genes = pd.Index(imv_raw.index.astype(str))
imv_z = zmat(imv_log2)

spec_gsva = importlib.util.spec_from_file_location("gsva_np", ROOT / "source code/open_group_simulation/gsva_np.py")
gsva_mod = importlib.util.module_from_spec(spec_gsva)
spec_gsva.loader.exec_module(gsva_mod)

# Load Braun ccRCC & Melanoma (Gide/Liu/Hugo/Riaz/VanAllen) if cleanly formatted in data/clinical_reanalysis/raw
clin_dir = DATA / "clinical_reanalysis/raw"
clin_cohorts = {}
for fn in sorted(clin_dir.glob("*.expression.tsv")):
    base = fn.name.replace(".expression.tsv", "")
    cf = clin_dir / f"{base}.clinical.tsv"
    if not cf.exists(): continue
    try:
        cdf = pd.read_csv(cf, sep="\t")
        # Identify sample ID & binary response columns
        id_c = [c for c in cdf.columns if c.lower() in ("sample_id", "sample", "patient_id", "patient", "run", "id")][0]
        r_c = [c for c in cdf.columns if "resp" in c.lower() or c.lower() in ("benefit", "y", "label", "bor")][0]
        rv = cdf[r_c].astype(str).str.upper().str.strip()
        # Map standard CR/PR/R/1 vs PD/SD/NR/0
        pos_m = rv.isin(["1", "R", "CR", "PR", "CR/PR", "RESPONDER", "CB", "YES", "TRUE"])
        neg_m = rv.isin(["0", "NR", "PD", "SD", "SD/PD", "NONRESPONDER", "NON-RESPONDER", "NCB", "NO", "FALSE"])
        valid_c = pos_m | neg_m
        if valid_c.sum() < 20: continue
        ym = dict(zip(cdf.loc[valid_c, id_c].astype(str), pos_m.loc[valid_c].astype(int)))
        edf = pd.read_csv(fn, sep="\t", index_col=0)
        samps = [s for s in edf.columns.astype(str) if s in ym]
        if len(samps) < 20: continue
        y_arr = np.array([ym[s] for s in samps])
        if len(set(y_arr)) < 2: continue
        em = edf[samps].to_numpy(dtype=np.float64).T
        if np.nanmax(em) > 50: em = np.log2(1.0 + np.maximum(em, 0.0))
        clin_cohorts[base] = (pd.Index(edf.index.astype(str)), zmat(np.nan_to_num(em, nan=0.0)), y_arr)
    except Exception:
        pass
print(f"  Loaded additional clinical cohorts for same-cancer pruning check: {list(clin_cohorts.keys())}", flush=True)

fold_rows, sig_rows = [], []
bl_gsva_sets = {}
for _, frow in failing_sr.iterrows():
    sig = frow["signature"]; par = frow["named_parent"]; pi = LINEAGES.index(par)
    orig_g = sig_genes_map[sig]
    anch_g = sig_genes_map[ANCHOR_MAP[par]] if par in ANCHOR_MAP else []
    eval_cs = sorted(GRAN_CANCERS) if par == "Neutrophil" else cancers
    fR = full_R_cache[pi]
    cons_kept = [g for g in orig_g if g in common_idx and fR[common_idx.get_loc(g)] >= 3.0]

    n_res_eval = 0
    jaccards, f_orig_l, f_prun_l, f_n_tum, f_prun_mol, f_k_sizes = [], [], [], [], [], []
    f_rho_pd, f_prho_a, f_prho_adep, f_rho_op = [], [], [], []
    by_fold_map = {}

    for hc in eval_cs:
        tR = train_R_cache[(hc, pi)]
        scored = sorted([(g, float(tR[common_idx.get_loc(g)])) for g in orig_g if g in common_idx], key=lambda x: -x[1])
        kept = [g for g, rv in scored if rv >= 3.0]
        drop = [g for g in orig_g if g not in set(kept)]
        rescuable = (len(kept) >= 5)
        f_k_sizes.append(len(kept))
        jac = len(set(kept) & set(cons_kept)) / max(1, len(set(kept) | set(cons_kept)))
        if rescuable:
            n_res_eval += 1; jaccards.append(jac)
        o_lead, o_mol, n_ev = eval_genes_on_tumors(orig_g, pi, tum_by_cancer[hc])
        if rescuable:
            p_lead, p_mol, _ = eval_genes_on_tumors(kept, pi, tum_by_cancer[hc])
            st_c = eval_state_in_cancer(hc, pi, orig_g, kept, drop, anch_g)
            f_orig_l.append(o_lead); f_prun_l.append(p_lead); f_n_tum.append(n_ev); f_prun_mol.append(p_mol)
            if np.isfinite(st_c["rho_pd"]): f_rho_pd.append(st_c["rho_pd"])
            if np.isfinite(st_c["prho_ctrl_a"]): f_prho_a.append(st_c["prho_ctrl_a"])
            if np.isfinite(st_c["prho_ctrl_a_dep"]): f_prho_adep.append(st_c["prho_ctrl_a_dep"])
            if np.isfinite(st_c["rho_op"]): f_rho_op.append(st_c["rho_op"])
        else:
            p_lead = p_mol = np.nan
            st_c = dict(n_pat=0, rho_op=np.nan, rho_pd=np.nan, prho_ctrl_a=np.nan, prho_ctrl_a_dep=np.nan)
        k_hash = hashlib.sha256(";".join(sorted(kept)).encode()).hexdigest()[:12]
        by_fold_map[hc] = (kept, st_c["rho_pd"], st_c["prho_ctrl_a"])
        fold_rows.append(dict(
            signature=sig, named_parent=par, held_out_cancer=hc,
            n_orig=len(orig_g), n_kept=len(kept), n_drop=len(drop), rescuable=int(rescuable),
            jaccard_vs_consensus=jac, core_hash=k_hash,
            orig_pct_leads=o_lead, pruned_pct_leads=p_lead, orig_med_mol=o_mol, pruned_med_mol=p_mol,
            n_tumors_eval=n_ev, n_state_pat=st_c["n_pat"],
            fold_rho_op=st_c["rho_op"], fold_rho_pd=st_c["rho_pd"],
            fold_prho_ctrl_a=st_c["prho_ctrl_a"], fold_prho_ctrl_a_dep=st_c["prho_ctrl_a_dep"],
            kept_genes=";".join(kept),
        ))

    req_folds = 3 if par == "Neutrophil" else 7
    has_core = (n_res_eval >= req_folds)
    if has_core and len(f_n_tum) > 0:
        p_o = float(np.average(f_orig_l, weights=f_n_tum))
        p_p = float(np.average(f_prun_l, weights=f_n_tum))
        d_p = p_p - p_o
        p_m = float(np.nanmedian(f_prun_mol))
        m_rd = float(np.nanmedian(f_rho_pd)) if f_rho_pd else np.nan
        m_rp = float(np.nanmedian(f_prho_a)) if f_prho_a else np.nan
        m_rpd = float(np.nanmedian(f_prho_adep)) if f_prho_adep else np.nan
        m_ro = float(np.nanmedian(f_rho_op)) if f_rho_op else np.nan
        m_jc = float(np.nanmedian(jaccards)) if jaccards else np.nan
    else:
        p_o = float(frow["pct_parent_leads"]) / 100.0
        p_p = d_p = p_m = m_rd = m_rp = m_rpd = m_ro = m_jc = np.nan

    was_pruned = bool(has_core and (np.median(f_k_sizes) < len(orig_g)) and (d_p > 0.01))
    if not has_core:
        scls = "Unrescuable_no_core"
    elif not (np.isfinite(p_m) and p_m >= 0.20):
        scls = "Still_RED_rare_lineage"
    elif not was_pruned:
        scls = "Already_pure_rare_anchor"
    elif (np.isfinite(m_rd) and m_rd >= 0.30) and (np.isfinite(m_rp) and m_rp >= 0.50):
        scls = "Pass_within_parent_corr_screen"
    else:
        scls = "Fail_within_parent_corr_screen"

    # IMvigor210 strictly Bladder-held-out core
    bl_kept = [g for g in orig_g if g in common_idx and train_R_cache[("Bladder", pi)][common_idx.get_loc(g)] >= 3.0]
    def z_auc(gidx, zm, yv, gl):
        ix = np.unique(gidx.get_indexer(gl)); ix = ix[ix >= 0]
        return float(roc_auc_score(yv, zm[:, ix].mean(axis=1))) if len(ix) >= 2 else np.nan
    imv_z_o = z_auc(imv_genes, imv_z, imv_y, orig_g)
    imv_z_p = z_auc(imv_genes, imv_z, imv_y, bl_kept) if len(bl_kept) >= 5 else np.nan
    if has_core and len(bl_kept) >= 5:
        bl_gsva_sets[sig] = (orig_g, bl_kept)

    # CLI audit_signature parity check on this exact signature!
    cli_res = atlas.audit_signature(orig_g, parent_lineage=par, signature_name=sig)
    cli_st = cli_res["pruning"]["state_screen_status"]

    bl_rd = by_fold_map["Bladder"][1] if "Bladder" in by_fold_map else np.nan
    bl_rp = by_fold_map["Bladder"][2] if "Bladder" in by_fold_map else np.nan

    sig_rows.append(dict(
        signature=sig, named_parent=par, design_type=frow["design_type"],
        n_orig=len(orig_g), n_cons_untrunc=len(cons_kept), med_fold_kept=float(np.median(f_k_sizes)),
        rescuable_eval_folds=n_res_eval, total_eval_folds=len(eval_cs),
        med_jaccard_fold_vs_cons=m_jc,
        orig_pct_leads_paired=p_o, pruned_pct_leads_paired=p_p, delta_pct_leads_paired=d_p,
        pruned_med_mol=p_m, strict_rho_op=m_ro, strict_rho_drop=m_rd,
        strict_rho_part_050=m_rp, strict_rho_part_ctrl_depth=m_rpd,
        bladder_fold_rho_drop=bl_rd, bladder_fold_rho_part=bl_rp,
        pruned_leads_ge50=bool(np.isfinite(p_p) and p_p >= 0.50),
        imv_z_auc_orig=imv_z_o, imv_z_auc_pruned=imv_z_p,
        strict_class=scls, cli_state_screen_status=cli_st,
        cli_rho_drop=cli_res["pruning"]["within_parent_rho_drop"],
        cli_rho_part=cli_res["pruning"]["within_parent_rho_part"],
    ))

# Compute exact GSVA AUCs on IMvigor210 for Bladder-held-out pruned cores
if bl_gsva_sets:
    gs_dict = {}
    for sig, (og, pk) in bl_gsva_sets.items():
        gs_dict[f"{sig}__ORIG"] = og
        gs_dict[f"{sig}__PRUN"] = pk
    gsva_dict, _ = gsva_mod.gsva(imv_log2.T, list(imv_genes), gs_dict, partial=True)
    g_aucs = {k: float(roc_auc_score(imv_y, v)) for k, v in gsva_dict.items() if v is not None}
else:
    g_aucs = {}

for r in sig_rows:
    s = r["signature"]
    r["imv_gsva_auc_orig"] = g_aucs.get(f"{s}__ORIG", np.nan)
    r["imv_gsva_auc_pruned"] = g_aucs.get(f"{s}__PRUN", np.nan)

pf_df = pd.DataFrame(fold_rows)
ps_df = pd.DataFrame(sig_rows)
pf_df.to_csv(OUT / "rev2_pruning_strict_by_fold.tsv", sep="\t", index=False)
ps_df.to_csv(OUT / "rev2_pruning_strict_summary.tsv", sep="\t", index=False)
print("  Strict pruning class counts on SingleR atlas:\n", ps_df["strict_class"].value_counts().to_string(), flush=True)

# CLI vs Paper strict screen parity across Pass/Fail cores
sub_pf = ps_df[ps_df["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"])].copy()
sub_pf["paper_pass"] = (sub_pf["strict_class"] == "Pass_within_parent_corr_screen")
sub_pf["cli_pass"] = (sub_pf["cli_state_screen_status"] == "PASS")
print(f"  CLI vs Paper pruning state-screen parity: {(sub_pf['paper_pass']==sub_pf['cli_pass']).sum()}/{len(sub_pf)}", flush=True)
print(sub_pf[["signature", "med_fold_kept", "orig_pct_leads_paired", "pruned_pct_leads_paired", "strict_rho_drop", "strict_rho_part_050", "bladder_fold_rho_drop", "imv_gsva_auc_orig", "imv_gsva_auc_pruned", "strict_class", "cli_state_screen_status"]].round(3).to_string(index=False), flush=True)

# Check same-cancer clinical AUC on Melanoma cohorts where Melanoma fold FAILS state screen!
print("\n  [R3-M4 Same-cancer Melanoma & ccRCC pruning check]:", flush=True)
mel_cohorts = [k for k in clin_cohorts if "melanoma" in k.lower() or any(n in k.lower() for n in ("gide","liu","hugo","riaz","vanallen"))]
for sig in ["Senbabaoglu_NK_cells", "Jiang2018_TIDE_Tex", "3CA_Mac_MP7_StressHSP"]:
    if sig not in set(pf_df["signature"]): continue
    for cc_name, co_list in [("Melanoma", mel_cohorts), ("ccRCC", [k for k in clin_cohorts if "braun" in k.lower() or "rcc" in k.lower()])]:
        fr = pf_df[(pf_df["signature"] == sig) & (pf_df["held_out_cancer"] == cc_name)]
        if len(fr) == 0 or not co_list: continue
        fr = fr.iloc[0]
        kept_g = [g for g in str(fr["kept_genes"]).split(";") if g]
        orig_g = sig_genes_map[sig]
        for cn in co_list:
            gi_c, zm_c, y_c = clin_cohorts[cn]
            ao = z_auc(gi_c, zm_c, y_c, orig_g); ap = z_auc(gi_c, zm_c, y_c, kept_g)
            print(f"    {sig:22s} | {cc_name:8s} (fold rho_d={fr['fold_rho_pd']:+.2f}, rho_p={fr['fold_prho_ctrl_a']:+.2f}) | {cn:24s}: AUC {ao:.3f} -> {ap:.3f} (delta={ap-ao:+.3f})", flush=True)

# =====================================================================
# 3. PAN-TCGA 8,620-TUMOR AUDIT (R1-M4 & R2-M4)
#    - Includes >=2-gene signatures (recovering Rooney2015_CYT!)
#    - Splits 10 seen epi (4,070) / 12 unseen epi (3,109) / 1 seen non-epi (SKCM 103) / 7 unseen non-epi (1,313)
#    - Re-evaluates updated normalized SingleR sigorigin median_ratio on RSEM-CPM & Len-TPM
#    - Non-overlapping cancer-excluded cores for TCGA pruning verification!
# =====================================================================
print("\n=== 3. PAN-TCGA 8,620-TUMOR DUAL NON-RNA & NON-OVERLAPPING AUDIT (R1-M4, R2-M4) ===", flush=True)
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

# Exact cancer overlap map between TCGA 30 cancers and 9 reference scRNA cancers
TCGA_TO_SC9 = {
    "BLCA": "Bladder", "BRCA": "Breast", "COAD": "CRC", "READ": "CRC",
    "HNSC": "HNSCC", "SKCM": "Melanoma", "LUAD": "NSCLC", "LUSC": "NSCLC",
    "OV": "Ovarian", "PAAD": "PDAC", "KIRC": "ccRCC",
}
NON_EPI_TCGA = {"GBM", "LGG", "MESO", "PCPG", "SARC", "SKCM", "TGCT", "UVM"}
meta["group"] = np.where(meta["cancer"].isin(NON_EPI_TCGA), "Non_epithelial_solid", "Epithelial_carcinoma")
meta["seen_in_9sc"] = meta["cancer"].isin(TCGA_TO_SC9)
meta["matched_sc9_cancer"] = meta["cancer"].map(TCGA_TO_SC9).fillna("UNSEEN")

print(f"  TCGA 30-cancer split: seen_epi={((meta['group']=='Epithelial_carcinoma') & meta['seen_in_9sc']).sum()} (10 cancers) | "
      f"unseen_epi={((meta['group']=='Epithelial_carcinoma') & (~meta['seen_in_9sc'])).sum()} (12 cancers) | "
      f"seen_nonepi={((meta['group']=='Non_epithelial_solid') & meta['seen_in_9sc']).sum()} (SKCM) | "
      f"unseen_nonepi={((meta['group']=='Non_epithelial_solid') & (~meta['seen_in_9sc'])).sum()} (7 cancers)", flush=True)

# Midrank percentile matrix (n_tg x 8620)
pct_mat = np.empty((n_tg, n_ts), dtype=np.float32)
for j in range(n_ts):
    pct_mat[:, j] = rankdata(expr_mat[:, j], method="average") / float(n_tg)

def resolve_tcga(glist):
    ix, seen = [], set()
    for g in glist:
        cand = g if g in t_gene_idx else HGNC_ALIAS_MAP.get(g, g)
        if cand in t_gene_idx:
            pos = int(t_gene_idx.get_loc(cand))
            if pos not in seen:
                seen.add(pos); ix.append(pos)
    return np.array(ix, dtype=int)

epi_cancers = sorted(meta.loc[meta["group"] == "Epithelial_carcinoma", "cancer"].unique())
seen_epi_cancers = [c for c in epi_cancers if c in TCGA_TO_SC9]
unseen_epi_cancers = [c for c in epi_cancers if c not in TCGA_TO_SC9]
c_idx = {ct: np.flatnonzero(meta["cancer"].values == ct) for ct in epi_cancers}
pur_v = meta["purity"].to_numpy(dtype=np.float64)
lk_v = meta["leuk_frac"].to_numpy(dtype=np.float64)

# Score ALL 141 signatures (threshold >= 2 genes so Rooney2015_CYT is included!)
# Merge updated SingleR sc_pct_epi_leads & sc_pct_parent_leads
sig_sr_map = sig_sum.set_index("signature").to_dict("index")
# Also get IFN-gamma-6 epi_leads from full pat_df_sr
ifn6_sub = pat_df_sr[(pat_df_sr["tissue"] == "tumor") & (pat_df_sr["signature"] == "IFN-gamma-6")]
sig_sr_map["IFN-gamma-6"] = dict(
    pct_parent_leads=float(ifn6_sub["parent_leads"].mean()) * 100.0,
    pct_epi_leads=float((ifn6_sub["leading_lineage"] == "epithelial").mean()) * 100.0,
    med_mol_share=float(ifn6_sub["parent_mol_share"].median()),
)

tcga_sig_rows = []
for _, crow in cat_df.iterrows():
    sig = crow["signature"]; par = crow["named_parent"]; dt = crow["design_type"]
    gix = resolve_tcga(sig_genes_map[sig])
    if len(gix) < 2:
        continue
    sc_pct = pct_mat[gix, :].mean(axis=0)
    rp_all, rp_seen, rp_un, rl_all, rl_seen, rl_un, rz_all = [], [], [], [], [], [], []
    for ct in epi_cancers:
        idx = c_idx[ct]
        rp = float(spearmanr(sc_pct[idx], pur_v[idx]).statistic)
        rp_all.append(rp)
        (rp_seen if ct in seen_epi_cancers else rp_un).append(rp)
        sub_e = expr_mat[gix][:, idx]
        sc_z = ((sub_e - sub_e.mean(axis=1, keepdims=True)) / np.maximum(sub_e.std(axis=1, keepdims=True), 1e-6)).mean(axis=0)
        rz_all.append(float(spearmanr(sc_z, pur_v[idx]).statistic))
        vl = np.isfinite(lk_v[idx])
        if vl.sum() >= 20:
            rl = float(spearmanr(sc_pct[idx[vl]], lk_v[idx[vl]]).statistic)
            rl_all.append(rl)
            (rl_seen if ct in seen_epi_cancers else rl_un).append(rl)
    sm = sig_sr_map[sig]
    in_fig2d = (par != "epithelial") and (sig != "IFN-gamma-6")
    in_fig2e = (par in ("T_NK", "B", "myeloid", "Neutrophil")) and (sig != "IFN-gamma-6")
    tcga_sig_rows.append(dict(
        signature=sig, named_parent=par, design_category=dt,
        n_genes_orig=int(crow["n_genes"]), n_genes_tcga=int(len(gix)),
        in_fig2d_single_lineage_nonepi=in_fig2d,
        in_fig2e_single_lineage_immune=in_fig2e,
        sc_pct_parent_leads=sm["pct_parent_leads"],
        sc_pct_epi_leads=sm["pct_epi_leads"],
        sc_med_parent_share=sm["med_mol_share"],
        tcga22_rho_pur=float(np.median(rp_all)),
        tcga10_seen_rho_pur=float(np.median(rp_seen)),
        tcga12_unseen_rho_pur=float(np.median(rp_un)),
        tcga22_rho_pur_zscore=float(np.median(rz_all)),
        tcga22_rho_meth_leuk=float(np.median(rl_all)),
        tcga10_seen_rho_meth_leuk=float(np.median(rl_seen)),
        tcga12_unseen_rho_meth_leuk=float(np.median(rl_un)),
    ))

tcga_sig_df = pd.DataFrame(tcga_sig_rows)
tcga_sig_df.to_csv(OUT / "rev2_tcga_141sigs_dual_dna_audit.tsv", sep="\t", index=False)
d2 = tcga_sig_df[tcga_sig_df["in_fig2d_single_lineage_nonepi"]]
e2 = tcga_sig_df[tcga_sig_df["in_fig2e_single_lineage_immune"]]
print(f"  [TCGA Fig 2d (n={len(d2)} single-lineage non-epi, incl Rooney2015_CYT, excl IFN-g-6)]:", flush=True)
for c_col, lbl in [("tcga22_rho_pur", "22 epi"), ("tcga10_seen_rho_pur", "10 seen epi"), ("tcga12_unseen_rho_pur", "12 unseen epi"), ("tcga22_rho_pur_zscore", "22 epi z-score")]:
    r = spearmanr(d2["sc_pct_epi_leads"], d2[c_col])
    print(f"    {lbl:15s}: rho={r.statistic:+.4f} (P={r.pvalue:.2e})", flush=True)
print(f"  [TCGA Fig 2e (n={len(e2)} single-lineage immune, incl Rooney2015_CYT, excl IFN-g-6)]:", flush=True)
for c_col, lbl in [("tcga22_rho_meth_leuk", "22 epi"), ("tcga10_seen_rho_meth_leuk", "10 seen epi"), ("tcga12_unseen_rho_meth_leuk", "12 unseen epi")]:
    r = spearmanr(e2["sc_pct_epi_leads"], e2[c_col])
    print(f"    {lbl:15s}: rho={r.statistic:+.4f} (P={r.pvalue:.2e})", flush=True)

# Re-evaluate TCGA 30-cancer composition calibration with UPDATED SingleR normalized sigorigin median_ratio
# (BOTH RSEM-CPM and GENCODE v22 Len-TPM!) + strictly non-overlapping cancer-excluded reference on overlapping cancers!
len_df = pd.read_csv(AUD_OLD / "gencode_v22_union_exon_lengths.tsv", sep="\t").set_index("gene")["union_exon_bp"].to_dict()
lengths_kb = np.array([len_df.get(g, np.nan) / 1000.0 for g in t_genes], dtype=np.float64)
med_kb = float(np.nanmedian(lengths_kb))
lengths_kb_f = np.where(np.isfinite(lengths_kb) & (lengths_kb > 0.05), lengths_kb, med_kb)

# Load cached official quanTIseq & EPIC results on RSEM-CPM (SBX_OLD) and Len-TPM (AUD_OLD)
def load_cached_sota(out_dir, prefix):
    dfs = []
    for ci in range(9):
        p = out_dir / f"{prefix}_chunk{ci}.tsv"
        if p.exists():
            dfs.append(pd.read_csv(p, sep="\t"))
    return pd.concat(dfs, ignore_index=True)

# Check existing a03_tcga_30cancers_lenTPM_vs_RSEM.tsv to keep exact cached quanTIseq & EPIC columns,
# and recompute sigorigin median_ratio (BOTH full 9-cancer bundle AND strictly cancer-excluded for seen TCGA cancers!)
a03_old = pd.read_csv(RES / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t").set_index("cancer")

def fast_medratio_batch(expr_lin_gxs, excl_cancers):
    """Exact same median_ratio estimator as atlas.estimate_bulk_f across all samples of a cancer."""
    excl = {c.strip().lower() for c in (excl_cancers or [])}
    use_ci = [i for i, c in enumerate(atlas.cancers) if c.lower() not in excl]
    lin_idx = [atlas.lineages.index(l) for l in SIX_LINS]
    ref_cpm = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    ref_R = np.zeros((6, len(atlas.genes)), dtype=np.float64)
    for li, (lname, l_orig) in enumerate(zip(SIX_LINS, lin_idx)):
        ci_sub = [i for i in use_ci if (lname != "Neutrophil" or atlas.cancers[i] in atlas.gran_cancers)] or use_ci
        ref_cpm[li] = np.nanmedian(atlas.cancer_cpm[ci_sub, l_orig, :], axis=0)
        ref_R[li] = np.nanmedian(atlas.cancer_R[ci_sub, l_orig, :], axis=0)
    cg = atlas.genes.intersection(t_gene_idx)
    rix = atlas.genes.get_indexer(cg); bix = t_gene_idx.get_indexer(cg)
    R_sub = np.nan_to_num(ref_cpm[:, rix], nan=0.0)
    RR_sub = np.nan_to_num(ref_R[:, rix], nan=0.0)
    R_cpm = 1e6 * R_sub / np.maximum(R_sub.sum(axis=1, keepdims=True), 1e-9)
    B_all = np.maximum(expr_lin_gxs[bix, :], 0.0)
    B_cpm = 1e6 * B_all / np.maximum(B_all.sum(axis=0, keepdims=True), 1e-9)
    raw_mass = np.zeros((B_cpm.shape[1], 6), dtype=np.float64)
    for li in range(6):
        cand = np.where((RR_sub[li] >= 5.0) & (R_sub[li] >= 50.0))[0]
        if len(cand) < 5: cand = np.where((RR_sub[li] >= 3.0) & (R_sub[li] >= 10.0))[0]
        sc = np.log1p(R_sub[li, cand]) * np.log1p(RR_sub[li, cand])
        top_i = cand[np.argsort(-sc)[:25]]
        raw_mass[:, li] = np.median(B_cpm[top_i, :] / np.maximum(R_cpm[li, top_i][:, None], 1e-9), axis=0)
    return raw_mass / np.maximum(raw_mass.sum(axis=1, keepdims=True), 1e-9)

t30_rows = []
for ct in sorted(meta["cancer"].unique()):
    idx = np.flatnonzero(meta["cancer"].values == ct)
    grp = meta.loc[idx[0], "group"]
    seen = bool(meta.loc[idx[0], "seen_in_9sc"])
    matched_sc = meta.loc[idx[0], "matched_sc9_cancer"]
    excl = [matched_sc] if seen else []

    lin_rsem = np.maximum(np.power(2.0, expr_mat[:, idx].astype(np.float64)) - 1.0, 0.0)
    rpk = lin_rsem / lengths_kb_f[:, None]
    lin_tpm = 1e6 * rpk / np.maximum(rpk.sum(axis=0, keepdims=True), 1e-9)

    # Full 9-cancer reference AND strictly cancer-excluded (for seen cancers)
    f_rsem_full = fast_medratio_batch(lin_rsem, [])
    f_tpm_full  = fast_medratio_batch(lin_tpm, [])
    f_rsem_excl = fast_medratio_batch(lin_rsem, excl) if seen else f_rsem_full
    f_tpm_excl  = fast_medratio_batch(lin_tpm, excl) if seen else f_tpm_full

    pv = pur_v[idx]; lv = lk_v[idx]; vl = np.isfinite(lv)
    def r_lk(fh): return float(spearmanr((fh[vl, 0]+fh[vl, 1]+fh[vl, 3]+fh[vl, 4]), lv[vl]).statistic) if vl.sum() >= 20 else np.nan
    def r_pu(fh): return float(spearmanr(fh[:, 2], pv).statistic)

    orow = a03_old.loc[ct]
    t30_rows.append(dict(
        cancer=ct, group=grp, seen_in_9sc=seen, matched_sc9=matched_sc,
        n_pur=len(idx), n_lk=int(vl.sum()),
        rsem_medr_lk=r_lk(f_rsem_full), rsem_medr_excl_lk=r_lk(f_rsem_excl),
        rsem_qseq_lk=float(orow["rsem_qseq_lk"]), rsem_epic_mrna_lk=float(orow["rsem_epic_mrna_lk"]),
        rsem_medr_pur=r_pu(f_rsem_full), rsem_medr_excl_pur=r_pu(f_rsem_excl),
        rsem_qseq_pur=float(orow["rsem_qseq_pur"]), rsem_epic_pur=float(orow["rsem_epic_pur"]),
        tpm_medr_lk=r_lk(f_tpm_full), tpm_medr_excl_lk=r_lk(f_tpm_excl),
        tpm_qseq_lk=float(orow["tpm_qseq_lk"]), tpm_epic_mrna_lk=float(orow["tpm_epic_mrna_lk"]),
        tpm_medr_pur=r_pu(f_tpm_full), tpm_medr_excl_pur=r_pu(f_tpm_excl),
        tpm_qseq_pur=float(orow["tpm_qseq_pur"]), tpm_epic_pur=float(orow["tpm_epic_pur"]),
    ))

t30_df = pd.DataFrame(t30_rows)
t30_df.to_csv(OUT / "rev2_tcga_30cancers_lenTPM_vs_RSEM.tsv", sep="\t", index=False)
print("\n  [Updated SingleR-bundle TCGA 30-cancer calibration (full vs strictly cancer-excluded)]:", flush=True)
for lbl, m in [
    ("22 epi (all)", t30_df["group"] == "Epithelial_carcinoma"),
    ("10 seen epi (excl ref)", (t30_df["group"] == "Epithelial_carcinoma") & t30_df["seen_in_9sc"]),
    ("12 unseen epi", (t30_df["group"] == "Epithelial_carcinoma") & (~t30_df["seen_in_9sc"])),
    ("8 non-epi (all)", t30_df["group"] == "Non_epithelial_solid"),
    ("7 unseen non-epi", (t30_df["group"] == "Non_epithelial_solid") & (~t30_df["seen_in_9sc"])),
]:
    s = t30_df[m]
    print(f"    {lbl:22s}: Len-TPM MedR(excl)={s['tpm_medr_excl_lk'].median():+.3f} (full {s['tpm_medr_lk'].median():+.3f}) vs qSeq={s['tpm_qseq_lk'].median():+.3f} vs EPIC={s['tpm_epic_mrna_lk'].median():+.3f} | RSEM MedR(excl)={s['rsem_medr_excl_lk'].median():+.3f} vs qSeq={s['rsem_qseq_lk'].median():+.3f}", flush=True)

# Non-overlapping TCGA pruning validation (R1-M4: on overlapping TCGA cancers, use cancer-excluded fold core!)
print("\n  [R1-M4 Non-overlapping TCGA pruning validation]:", flush=True)
pr_rescuable = ps_df[ps_df["strict_class"].isin(["Pass_within_parent_corr_screen", "Fail_within_parent_corr_screen"])].copy()
pr_fold_cores = {(r["signature"], r["held_out_cancer"]): [g for g in str(r["kept_genes"]).split(";") if g] for _, r in pf_df.iterrows()}
pr_cons_cores = {r["signature"]: [g for g in sig_genes_map[r["signature"]] if g in common_idx and full_R_cache[LINEAGES.index(r["named_parent"])][common_idx.get_loc(g)] >= 3.0] for _, r in pr_rescuable.iterrows()}

tcga_pr_rows = []
for _, r in pr_rescuable.iterrows():
    sig = r["signature"]; par = r["named_parent"]
    if par == "epithelial": continue
    g_o = resolve_tcga(sig_genes_map[sig])
    if len(g_o) < 2: continue
    sc_o = pct_mat[g_o, :].mean(axis=0)
    dp_all, dp_seen, dp_un = [], [], []
    for ct in epi_cancers:
        idx = c_idx[ct]
        # STRICT NON-OVERLAPPING CORE: use cancer-excluded fold core for seen cancers, full core for unseen cancers!
        if ct in TCGA_TO_SC9:
            mc = TCGA_TO_SC9[ct]
            core_g = pr_fold_cores.get((sig, mc), [])
        else:
            core_g = pr_cons_cores[sig]
        g_p = resolve_tcga(core_g)
        if len(g_p) < 2: continue
        sc_p = pct_mat[g_p, :].mean(axis=0)
        ro = float(spearmanr(sc_o[idx], pur_v[idx]).statistic)
        rp = float(spearmanr(sc_p[idx], pur_v[idx]).statistic)
        dp_all.append(rp - ro)
        (dp_seen if ct in TCGA_TO_SC9 else dp_un).append(rp - ro)
    if dp_all:
        tcga_pr_rows.append(dict(signature=sig, named_parent=par, strict_class=r["strict_class"],
                                 delta_pur_22epi=float(np.median(dp_all)),
                                 delta_pur_10seen_foldexcl=float(np.median(dp_seen)),
                                 delta_pur_12unseen=float(np.median(dp_un))))
tpr_df = pd.DataFrame(tcga_pr_rows)
tpr_df.to_csv(OUT / "rev2_tcga_pruning_nonoverlapping.tsv", sep="\t", index=False)
print(f"    n={len(tpr_df)} pruned non-epi sigs: med delta DNA purity 22epi={tpr_df['delta_pur_22epi'].median():+.3f} (W P={wilcoxon(tpr_df['delta_pur_22epi']).pvalue:.2e}) | "
      f"10 seen (fold-excl)={tpr_df['delta_pur_10seen_foldexcl'].median():+.3f} | 12 unseen={tpr_df['delta_pur_12unseen'].median():+.3f} (W P={wilcoxon(tpr_df['delta_pur_12unseen']).pvalue:.2e})", flush=True)

print("\nDONE Step 4B + 4C + 4D!", flush=True)
