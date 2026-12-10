"""Sandbox Exp 2 (Eval): Head-to-head evaluation of official BayesPrism 2.2.3 (full Gibbs Z +
updated psi_env & theta_final) vs Direct bulk, RefPost, SubHiRes, and OracleSub on exact same
CRC + Salcher NSCLC (264 LOCO pairs) and real physical bulk BRCA24 (114 non-epithelial signatures)."""
import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, mannwhitneyu, wilcoxon

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
SBX  = ROOT / "temp" / "sota_baselines_20261210"
BP_IN  = SBX / "bp_inputs"
BP_OUT = SBX / "bp_outputs"

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

SIX_LINS = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
epi_idx = SIX_LINS.index("epithelial")

mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_genes = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}
all_samples = oa_mod.load_all_cohorts()
orig_gr = pd.read_csv(RES / "granulocyte_tumors_deconv_ceiling.tsv", sep="\t")
orig_br = pd.read_csv(RES / "brca24_physical_bulk_deconv_ceiling.tsv", sep="\t")


def partial_spearman(x, y, z):
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 8:
        return np.nan
    rx, ry, rz = rankdata(x[mask]), rankdata(y[mask]), rankdata(z[mask])
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return np.nan
    if np.std(rz) < 1e-12:
        return float(np.corrcoef(rx, ry)[0, 1])
    bx = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    by = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    if np.std(bx) < 1e-12 or np.std(by) < 1e-12:
        return np.nan
    return float(np.corrcoef(bx, by)[0, 1])


def score_log2_mean(mat_cpm: np.ndarray, ix: np.ndarray) -> np.ndarray:
    return np.log2(1.0 + np.maximum(mat_cpm[:, ix], 0.0)).mean(axis=1)


def load_bp_cohort(tag: str, pats_order: list):
    """Load official BayesPrism 2.2.3 Z_init (full Gibbs) and construct Z_updated (updated psi_env + theta_final)."""
    th_init = pd.read_csv(BP_OUT / f"{tag}_theta_init.tsv", sep="\t").set_index("patient").loc[pats_order]
    th_fin  = pd.read_csv(BP_OUT / f"{tag}_theta_final.tsv", sep="\t").set_index("patient").loc[pats_order]
    ctypes = list(th_fin.columns)

    # Load Z_init per cell type & normalize each patient's cell-type profile to 1e6 CPM (intrinsic expression)
    Z_raw = {}
    Z_cpm = {}
    bp_genes = None
    for ct in ctypes:
        dfz = pd.read_csv(BP_OUT / f"{tag}_Zinit_{ct}.tsv.gz", sep="\t").set_index("patient").loc[pats_order]
        if bp_genes is None:
            bp_genes = pd.Index(dfz.columns.astype(str))
        arr = np.maximum(dfz.to_numpy(dtype=np.float64), 0.0)
        Z_raw[ct] = arr
        Z_cpm[ct] = 1e6 * arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-9)

    # Also build updated-reference posterior expression using BayesPrism's MLE-updated psi_env + patient-specific malignant Z_epi + theta_final
    psi_df = pd.read_csv(BP_OUT / f"{tag}_psi_env_updated.tsv.gz", sep="\t").set_index("cell_type")
    psi_genes = pd.Index(psi_df.columns.astype(str))
    common_bp = bp_genes.intersection(psi_genes)
    # Mix counts over common_bp
    df_mix = pd.read_csv(BP_IN / f"{tag}_mixture.tsv", sep="\t", index_col=0).loc[pats_order, common_bp]
    mix_arr = np.maximum(df_mix.to_numpy(dtype=np.float64), 0.0)

    # For each patient n, expected expression rate across all K types = theta_final[n, k] * phi_{n,k,g}
    # where phi_{n, epi, g} = normalized patient-specific Z_raw['epithelial'][n, g], and non-epi phi_{k, g} = psi_env[k, g]
    N, G = len(pats_order), len(common_bp)
    bp_ix = bp_genes.get_indexer(common_bp)
    epi_phi = Z_raw["epithelial"][:, bp_ix]
    epi_phi = epi_phi / np.maximum(epi_phi.sum(axis=1, keepdims=True), 1e-12)

    phi_stack = {}
    for ct in ctypes:
        if ct == "epithelial":
            phi_stack[ct] = epi_phi
        else:
            v = np.maximum(psi_df.loc[ct, common_bp].to_numpy(dtype=np.float64), 0.0)
            v = v / max(v.sum(), 1e-12)
            phi_stack[ct] = np.broadcast_to(v[None, :], (N, G))

    denom = np.zeros((N, G), dtype=np.float64)
    for ct in ctypes:
        denom += th_fin[ct].to_numpy(dtype=np.float64)[:, None] * phi_stack[ct]
    denom = np.maximum(denom, 1e-15)

    Z_upd_cpm = {}
    for ct in ctypes:
        num = th_fin[ct].to_numpy(dtype=np.float64)[:, None] * phi_stack[ct]
        z_u = mix_arr * (num / denom)
        Z_upd_cpm[ct] = 1e6 * z_u / np.maximum(z_u.sum(axis=1, keepdims=True), 1e-9)

    return bp_genes, common_bp, th_init, th_fin, Z_cpm, Z_upd_cpm


# =====================================================================
# PART 1: CRC + SALCHER NSCLC (EXACT SAME 264 LOCO PAIRS)
# =====================================================================
print("=== PART 1: OFFICIAL BAYESPRISM 2.2.3 ON CRC + SALCHER NSCLC (n=264 LOCO pairs) ===")
bp_gr_rows = []
for co_name in ["CRC", "NSCLC_Salcher"]:
    samps = [(pat, gi, mat) for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items())
             if co == co_name and tis == "tumor"]
    pats = [s[0] for s in samps]
    gi = samps[0][1]
    bp_genes, upd_genes, th_init, th_fin, Z_cpm, Z_upd_cpm = load_bp_cohort(co_name, pats)

    # Ground truth isolated single-cell CPM over bp_genes
    cg = pd.Index(sorted(set(gi.astype(str)).intersection(bp_genes)))
    g_pos_sc = gi.get_indexer(cg)
    g_pos_bp = bp_genes.get_indexer(cg)
    g_pos_up = upd_genes.get_indexer(cg)

    N = len(samps)
    sc_m = np.stack([s[2][:, g_pos_sc].astype(np.float64) for s in samps], axis=0)
    tot_u = sc_m.sum(axis=2)
    true_f6 = tot_u[:, :6] / np.maximum(tot_u[:, :6].sum(axis=1, keepdims=True), 1.0)
    sc_lin_c = np.zeros((N, 6, len(cg)), dtype=np.float64)
    for li in range(6):
        sc_lin_c[:, li, :] = 1e6 * sc_m[:, li, :] / np.maximum(tot_u[:, li:li + 1], 1.0)

    # Check fraction correlation of official BayesPrism theta_final vs true scRNA f_c!
    print(f"  [{co_name}] BayesPrism theta_final vs true scRNA f_c patient Spearman rho:")
    for li, ln in enumerate(SIX_LINS):
        if ln in th_fin.columns and np.std(true_f6[:, li]) > 0:
            r_th = spearmanr(th_fin[ln].to_numpy(), true_f6[:, li]).statistic
            print(f"    {ln:10s}: med BP_final={th_fin[ln].median()*100:5.1f}% vs true={np.median(true_f6[:, li])*100:5.1f}% | rho={r_th:+.3f}")

    sub_orig = orig_gr[orig_gr["cohort"] == co_name]
    for _, orow in sub_orig.iterrows():
        sig = orow["signature"]
        par = orow["named_parent"]
        pi = SIX_LINS.index(par)
        ix = np.array(sorted({int(cg.get_loc(g if g in cg else HGNC_ALIAS_MAP.get(g, g)))
                              for g in sig_genes[sig]
                              if (g if g in cg else HGNC_ALIAS_MAP.get(g, g)) in cg}), dtype=int)
        if len(ix) < 2 or par not in Z_cpm:
            continue
        valid = (tot_u[:, pi] > 0) & (tot_u[:, epi_idx] > 0)
        y_par = score_log2_mean(sc_lin_c[valid, pi, :], ix)
        y_epi = score_log2_mean(sc_lin_c[valid, epi_idx, :], ix)
        s_bp_init = score_log2_mean(Z_cpm[par][valid][:, g_pos_bp], ix)
        s_bp_upd  = score_log2_mean(Z_upd_cpm[par][valid][:, g_pos_up], ix)

        row_d = dict(orow)
        row_d["prho_bp_gibbs"]  = partial_spearman(s_bp_init, y_par, y_epi)
        row_d["prho_bp_upd"]    = partial_spearman(s_bp_upd,  y_par, y_epi)
        row_d["rho_bp_gibbs"]   = float(spearmanr(s_bp_init, y_par).statistic)
        row_d["rho_bp_upd"]     = float(spearmanr(s_bp_upd,  y_par).statistic)
        row_d["rho_epi_bp_gibbs"] = float(spearmanr(s_bp_init, y_epi).statistic)
        row_d["rho_epi_bp_upd"]   = float(spearmanr(s_bp_upd,  y_epi).statistic)
        bp_gr_rows.append(row_d)

df_gr = pd.DataFrame(bp_gr_rows)
df_gr.to_csv(SBX / "exp2_granulocyte_with_bayesprism.tsv", sep="\t", index=False)

r_bp_g = spearmanr(df_gr["med_mol_share"], df_gr["prho_bp_gibbs"], nan_policy="omit")
r_bp_u = spearmanr(df_gr["med_mol_share"], df_gr["prho_bp_upd"],   nan_policy="omit")
print(f"\n  CRC + NSCLC (n={len(df_gr)} LOCO pairs) Eq.(1) mol share vs partial par|epi:")
print(f"    RefPost (fixed)           : rho = {spearmanr(df_gr['med_mol_share'], df_gr['prho_bayes_nn'], nan_policy='omit').statistic:+.3f}")
print(f"    BayesPrism 2.2.3 (Gibbs Z): rho = {r_bp_g.statistic:+.3f} (P = {r_bp_g.pvalue:.2e})")
print(f"    BayesPrism 2.2.3 (Upd psi): rho = {r_bp_u.statistic:+.3f} (P = {r_bp_u.pvalue:.2e})")
for tl in ["GREEN", "AMBER", "RED"]:
    g = df_gr[df_gr["tl"] == tl]
    print(f"    [{tl:5s} n={len(g):3d}] par|epi: Dir={g['prho_direct'].median():+.3f} RefPost={g['prho_bayes_nn'].median():+.3f} SubHiRes={g['prho_sub_nn'].median():+.3f} BP_Gibbs={g['prho_bp_gibbs'].median():+.3f} BP_Upd={g['prho_bp_upd'].median():+.3f} | EpiConf: Dir={g['rho_epi_direct'].median():+.3f} RefPost={g['rho_epi_bayes_nn'].median():+.3f} BP_Gibbs={g['rho_epi_bp_gibbs'].median():+.3f} BP_Upd={g['rho_epi_bp_upd'].median():+.3f}")

p_mw_g = mannwhitneyu(df_gr.loc[df_gr["tl"]=="GREEN", "prho_bp_gibbs"].dropna(), df_gr.loc[df_gr["tl"]=="RED", "prho_bp_gibbs"].dropna()).pvalue
p_mw_u = mannwhitneyu(df_gr.loc[df_gr["tl"]=="GREEN", "prho_bp_upd"].dropna(),   df_gr.loc[df_gr["tl"]=="RED", "prho_bp_upd"].dropna()).pvalue
print(f"    GREEN vs RED Mann-Whitney P: BP_Gibbs={p_mw_g:.2e} | BP_Upd={p_mw_u:.2e}")

print("\n  Neutrophil spotlight (CRC + Salcher NSCLC medians across cohorts):")
for s in ["Bagaev_Neutrophil_signature", "Danaher_Neutrophils", "NeutIFN-15", "NeuMap_hIFN_top20", "NeuMap_hPreNeu_cycle_top20"]:
    g = df_gr[df_gr["signature"] == s]
    if len(g) == 0: continue
    print(f"    {s:28s} (mol={g['med_mol_share'].mean()*100:4.1f}%): par|epi Dir={g['prho_direct'].mean():+.3f} RefPost={g['prho_bayes_nn'].mean():+.3f} BP_Gibbs={g['prho_bp_gibbs'].mean():+.3f} BP_Upd={g['prho_bp_upd'].mean():+.3f} | Epi: Dir={g['rho_epi_direct'].mean():+.3f} BP_Gibbs={g['rho_epi_bp_gibbs'].mean():+.3f} BP_Upd={g['rho_epi_bp_upd'].mean():+.3f}")

# =====================================================================
# PART 2: REAL PHYSICAL BULK BRCA24 (GSE176078, n = 24, ZERO BREAST scRNA)
# =====================================================================
print("\n=== PART 2: OFFICIAL BAYESPRISM 2.2.3 ON REAL PHYSICAL BULK BRCA24 (n=24) ===")
d_sc = np.load(PAN / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
sc_genes = pd.Index(d_sc["genes"].astype(str))
sc_pats = [str(k[1]) for k in d_sc["keys"]]
sc_arr  = d_sc["counts"]
pat_to_si = {p: i for i, p in enumerate(sc_pats)}
bulk_df = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
common_pats = sorted(set(bulk_df.columns).intersection(sc_pats))

bp_genes_b, upd_genes_b, th_init_b, th_fin_b, Z_cpm_b, Z_upd_cpm_b = load_bp_cohort("BRCA24", common_pats)
cg_b = pd.Index(sorted(set(sc_genes).intersection(bp_genes_b)))
s_ix_b = sc_genes.get_indexer(cg_b)
bp_ix_b = bp_genes_b.get_indexer(cg_b)
up_ix_b = upd_genes_b.get_indexer(cg_b)

sc_mat_b = np.stack([sc_arr[pat_to_si[p]][:, s_ix_b] for p in common_pats], axis=0).astype(np.float64)
tot_u_b = sc_mat_b.sum(axis=2)
true_f6_b = tot_u_b[:, :6] / np.maximum(tot_u_b[:, :6].sum(axis=1, keepdims=True), 1.0)
sc_lin_b = np.zeros((len(common_pats), 6, len(cg_b)), dtype=np.float64)
for li in range(6):
    sc_lin_b[:, li, :] = 1e6 * sc_mat_b[:, li, :] / np.maximum(tot_u_b[:, li:li + 1], 1.0)

print("  [BRCA24] BayesPrism theta_final vs true scRNA f_c patient Spearman rho:")
for li, ln in enumerate(SIX_LINS):
    if ln in th_fin_b.columns and np.std(true_f6_b[:, li]) > 0:
        r_th = spearmanr(th_fin_b[ln].to_numpy(), true_f6_b[:, li]).statistic
        print(f"    {ln:10s}: med BP_final={th_fin_b[ln].median()*100:5.1f}% vs true={np.median(true_f6_b[:, li])*100:5.1f}% | rho={r_th:+.3f}")

bp_br_rows = []
for _, orow in orig_br.iterrows():
    sig = orow["signature"]
    par = orow["named_parent"]
    pi = SIX_LINS.index(par)
    ix = np.array(sorted({int(cg_b.get_loc(g if g in cg_b else HGNC_ALIAS_MAP.get(g, g)))
                          for g in sig_genes[sig]
                          if (g if g in cg_b else HGNC_ALIAS_MAP.get(g, g)) in cg_b}), dtype=int)
    if len(ix) < 2 or par not in Z_cpm_b:
        continue
    valid = (tot_u_b[:, pi] > 0) & (tot_u_b[:, epi_idx] > 0)
    y_par = score_log2_mean(sc_lin_b[valid, pi, :], ix)
    y_epi = score_log2_mean(sc_lin_b[valid, epi_idx, :], ix)
    s_bp_init = score_log2_mean(Z_cpm_b[par][valid][:, bp_ix_b], ix)
    s_bp_upd  = score_log2_mean(Z_upd_cpm_b[par][valid][:, up_ix_b], ix)
    row_d = dict(orow)
    row_d["prho_bp_gibbs"] = partial_spearman(s_bp_init, y_par, y_epi)
    row_d["prho_bp_upd"]   = partial_spearman(s_bp_upd,  y_par, y_epi)
    row_d["rho_epi_bp_gibbs"] = float(spearmanr(s_bp_init, y_epi).statistic)
    row_d["rho_epi_bp_upd"]   = float(spearmanr(s_bp_upd,  y_epi).statistic)
    bp_br_rows.append(row_d)

df_br = pd.DataFrame(bp_br_rows)
df_br.to_csv(SBX / "exp2_brca24_with_bayesprism.tsv", sep="\t", index=False)

r_epi_g = spearmanr(df_br["brca_sc_mol_share"], df_br["rho_epi_bp_gibbs"], nan_policy="omit")
r_epi_u = spearmanr(df_br["brca_sc_mol_share"], df_br["rho_epi_bp_upd"],   nan_policy="omit")
p_epi_g = mannwhitneyu(df_br.loc[df_br["tl_brca"]=="GREEN", "rho_epi_bp_gibbs"].dropna(), df_br.loc[df_br["tl_brca"]=="RED", "rho_epi_bp_gibbs"].dropna()).pvalue
p_epi_u = mannwhitneyu(df_br.loc[df_br["tl_brca"]=="GREEN", "rho_epi_bp_upd"].dropna(),   df_br.loc[df_br["tl_brca"]=="RED", "rho_epi_bp_upd"].dropna()).pvalue
p_par_g = mannwhitneyu(df_br.loc[df_br["tl_brca"]=="GREEN", "prho_bp_gibbs"].dropna(),    df_br.loc[df_br["tl_brca"]=="RED", "prho_bp_gibbs"].dropna()).pvalue
p_par_u = mannwhitneyu(df_br.loc[df_br["tl_brca"]=="GREEN", "prho_bp_upd"].dropna(),      df_br.loc[df_br["tl_brca"]=="RED", "prho_bp_upd"].dropna()).pvalue

print(f"\n  BRCA24 real physical bulk (n={len(df_br)} signatures):")
print(f"    Eq.(1) mol share vs residual epi conf: RefPost={spearmanr(df_br['brca_sc_mol_share'], df_br['rho_bayes_nn_epi']).statistic:+.3f} | BP_Gibbs={r_epi_g.statistic:+.3f} (P={r_epi_g.pvalue:.2e}) | BP_Upd={r_epi_u.statistic:+.3f} (P={r_epi_u.pvalue:.2e})")
print(f"    GREEN vs RED epi conf MW P: BP_Gibbs={p_epi_g:.3e} | BP_Upd={p_epi_u:.3e}")
print(f"    GREEN vs RED par|epi  MW P: BP_Gibbs={p_par_g:.3e} | BP_Upd={p_par_u:.3e}")
for tl in ["GREEN", "AMBER", "RED"]:
    g = df_br[df_br["tl_brca"] == tl]
    print(f"    [{tl:5s} n={len(g):2d}] par|epi: Dir={g['prho_direct_par_ctrl_epi'].median():+.3f} RefPost={g['prho_bayes_nn_par_ctrl_epi'].median():+.3f} BP_Gibbs={g['prho_bp_gibbs'].median():+.3f} BP_Upd={g['prho_bp_upd'].median():+.3f} | EpiConf: Dir={g['rho_direct_epi'].median():+.3f} RefPost={g['rho_bayes_nn_epi'].median():+.3f} BP_Gibbs={g['rho_epi_bp_gibbs'].median():+.3f} BP_Upd={g['rho_epi_bp_upd'].median():+.3f}")
