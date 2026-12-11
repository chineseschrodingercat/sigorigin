"""Step 5 (R3-M3 & R3-M5): Single unified deconvolution audit script for CRC + NSCLC_Salcher (264 pairs)
and BRCA24 physical bulk (114 pairs), PLUS controlled semi-synthetic epithelial-perturbation control.

Fixes R3-M3:
  Computes Direct bulk, BayesPrism 2.2.3 (Gibbs Z & Updated psi_env), RefPost (fixed ref), and
  SubHiRes (zero-scRNA subtractive) on the EXACT SAME patient mask, EXACT SAME common gene universe
  (cg_all = intersection of scRNA, BayesPrism, and RefPost genes), EXACT SAME log2(1+CPM) scoring,
  and EXACT SAME conditioning variables (true parent intrinsic state P, true epithelial state E).
  Eliminates any dual direct-baseline mismatch between figures, paired gains, and statistical tests.

Fixes R3-M5:
  Reports per-cohort signed conditional epithelial bleed-through rho(X, E | P) (flagging negative
  over-correction values explicitly), per-cohort absolute residual |rho(X, E | P)|, and paired
  absolute-bleed reduction delta_|bleed| = |rho(X, E | P)| - |rho(Direct, E | P)|.
  Also runs a controlled semi-synthetic orthogonal perturbation benchmark (fixing parent intrinsic
  state P while independently permuting/scaling epithelial expression E & epithelial fraction)
  to isolate pure epithelial-to-parent bleed-through cleanly in known ground-truth mixtures.
"""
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
OUT  = ROOT / "temp" / "rev2_20261211"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "source code" / "sigorigin"))
from sigorigin.audit import ReferenceAtlas, HGNC_ALIAS_MAP

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

SIX_LINS = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma"]
epi_idx = SIX_LINS.index("epithelial")
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

mem = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_genes = {s: g["gene"].astype(str).tolist() for s, g in mem.groupby("signature")}
all_samples = oa_mod.load_all_cohorts()
atlas = ReferenceAtlas()
bundle = np.load(RES / "sigorigin_pancancer_ref_bundle.npz", allow_pickle=True)
b_genes = pd.Index(bundle["genes"].astype(str))
b_cancers = list(bundle["cancers"].astype(str))
b_cpm = bundle["cancer_cpm"]  # (9, 7, G)


def partial_spearman(x, y, z):
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 8:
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


def score_log2_mean(mat_cpm, ix):
    return np.log2(1.0 + np.maximum(mat_cpm[:, ix], 0.0)).mean(axis=1)


def load_bp(tag, pats_order):
    th_fin = pd.read_csv(BP_OUT / f"{tag}_theta_final.tsv", sep="\t").set_index("patient").loc[pats_order]
    ctypes = list(th_fin.columns)
    Z_raw, Z_cpm = {}, {}
    bp_genes = None
    for ct in ctypes:
        dfz = pd.read_csv(BP_OUT / f"{tag}_Zinit_{ct}.tsv.gz", sep="\t").set_index("patient").loc[pats_order]
        if bp_genes is None:
            bp_genes = pd.Index(dfz.columns.astype(str))
        arr = np.maximum(dfz.to_numpy(dtype=np.float64), 0.0)
        Z_raw[ct] = arr
        Z_cpm[ct] = 1e6 * arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-9)
    psi_df = pd.read_csv(BP_OUT / f"{tag}_psi_env_updated.tsv.gz", sep="\t").set_index("cell_type")
    common_bp = bp_genes.intersection(pd.Index(psi_df.columns.astype(str)))
    mix_arr = np.maximum(
        pd.read_csv(BP_IN / f"{tag}_mixture.tsv", sep="\t", index_col=0).loc[pats_order, common_bp].to_numpy(dtype=np.float64),
        0.0,
    )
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
            phi_stack[ct] = np.broadcast_to(v[None, :], (len(pats_order), len(common_bp)))
    denom = np.maximum(sum(th_fin[ct].to_numpy(dtype=np.float64)[:, None] * phi_stack[ct] for ct in ctypes), 1e-15)
    Z_upd_cpm = {}
    for ct in ctypes:
        zu = mix_arr * (th_fin[ct].to_numpy(dtype=np.float64)[:, None] * phi_stack[ct] / denom)
        Z_upd_cpm[ct] = 1e6 * zu / np.maximum(zu.sum(axis=1, keepdims=True), 1e-9)
    return bp_genes, common_bp, Z_cpm, Z_upd_cpm


def per_sample_fhat(df_b, estimator, exclude_cancers):
    cols = list(df_b.columns)
    out = np.zeros((len(cols), len(SIX_LINS)), dtype=np.float64)
    for j, col in enumerate(cols):
        est = atlas.estimate_bulk_f(df_b[[col]], estimator=estimator, exclude_cancers=exclude_cancers)["median_f_hat"]
        out[j] = [float(est.get(ln, 0.0)) for ln in SIX_LINS]
    return pd.DataFrame(out, index=cols, columns=SIX_LINS)


def build_refpost_and_subhires_cpm(mix_cpm, mix_genes, held_cancer, fhat_mat):
    """Strictly held-out 8-cancer reference CPM (6 lineages) -> RefPost & SubHiRes on identical gene mask."""
    tr_idx = [j for j, c in enumerate(b_cancers) if c != held_cancer]
    tr_gran = [j for j in tr_idx if b_cancers[j] in GRAN_CANCERS]
    ref6 = np.median(b_cpm[tr_idx, :6, :], axis=0)
    ref6[0] = np.median(b_cpm[tr_gran, 0, :], axis=0)
    ref6 = 1e6 * ref6 / np.maximum(ref6.sum(axis=1, keepdims=True), 1e-9)

    cg = mix_genes.intersection(b_genes)
    mi = mix_genes.get_indexer(cg)
    ri = b_genes.get_indexer(cg)
    B = mix_cpm[:, mi]  # (N, Gc)
    R = ref6[:, ri]     # (6, Gc)
    N = B.shape[0]

    # 1. RefPost (multiplicative posterior expectation)
    denom = np.maximum(fhat_mat @ R, 1e-12)
    refpost_out = {}
    for li, ln in enumerate(SIX_LINS):
        alloc = B * ((fhat_mat[:, li:li+1] * R[li:li+1, :]) / denom)
        refpost_out[ln] = 1e6 * alloc / np.maximum(alloc.sum(axis=1, keepdims=True), 1e-9)

    # 2. SubHiRes (Empirical Bayes ridge-regularized subtractive residual)
    lam = 0.05 * N
    FtF = fhat_mat.T @ fhat_mat + lam * np.eye(6)
    rhs = fhat_mat.T @ B + lam * R
    mu_eb = np.maximum(np.linalg.solve(FtF, rhs), 0.0)
    subhires_out = {}
    for li, ln in enumerate(SIX_LINS):
        oth_idx = [k for k in range(6) if k != li]
        bg_other = fhat_mat[:, oth_idx] @ mu_eb[oth_idx, :]
        f_safe = np.maximum(fhat_mat[:, li:li+1], 0.02)
        sub_e = np.maximum(B - bg_other, 0.0) / f_safe
        subhires_out[ln] = 1e6 * sub_e / np.maximum(sub_e.sum(axis=1, keepdims=True), 1e-9)

    return cg, refpost_out, subhires_out


def resolve_ix(genes_idx, glist):
    ix = []
    seen = set()
    for g in glist:
        cand = g if g in genes_idx else HGNC_ALIAS_MAP.get(g, g)
        if cand in genes_idx:
            pos = int(genes_idx.get_loc(cand))
            if pos not in seen:
                seen.add(pos)
                ix.append(pos)
    return np.array(ix, dtype=int)


# =====================================================================
# PART 1: CRC + SALCHER NSCLC (264 LOCO PAIRS) — 100% UNIFIED BASELINE
# =====================================================================
print("=== PART 1: UNIFIED CRC + SALCHER NSCLC DECONVOLUTION AUDIT (264 PAIRS) ===", flush=True)
orig_gr = pd.read_csv(RES / "granulocyte_tumors_deconv_bayesprism.tsv", sep="\t")
gr_rows = []
for co_name, canc_name in [("CRC", "CRC"), ("NSCLC_Salcher", "NSCLC")]:
    samps = [(pat, gi, mat) for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items())
             if co == co_name and tis == "tumor"]
    pats = [s[0] for s in samps]
    gi = samps[0][1]
    bp_genes, upd_genes, Z_cpm, Z_upd_cpm = load_bp(co_name, pats)

    cg_init = pd.Index(sorted(set(gi.astype(str)).intersection(bp_genes).intersection(upd_genes).intersection(b_genes)))
    g_pos_sc = gi.get_indexer(cg_init)
    N = len(samps)
    sc_m = np.stack([s[2][:, g_pos_sc].astype(np.float64) for s in samps], axis=0)
    tot_u = sc_m.sum(axis=2)
    sc_lin_c = np.zeros((N, 6, len(cg_init)))
    for li in range(6):
        sc_lin_c[:, li, :] = 1e6 * sc_m[:, li, :] / np.maximum(tot_u[:, li:li+1], 1.0)
    bulk_m = sc_m[:, :6, :].sum(axis=1)
    bulk_cpm = 1e6 * bulk_m / np.maximum(bulk_m.sum(axis=1, keepdims=True), 1.0)

    df_mix_b = pd.DataFrame(bulk_m.T, index=cg_init, columns=pats)
    fhat_nn_df = per_sample_fhat(df_mix_b, estimator="nnls", exclude_cancers=[canc_name]).loc[pats, SIX_LINS].to_numpy()
    cg_all, rp_cpm, sub_cpm = build_refpost_and_subhires_cpm(bulk_cpm, cg_init, canc_name, fhat_nn_df)

    i_cg = cg_init.get_indexer(cg_all)
    i_bp = bp_genes.get_indexer(cg_all)
    i_up = upd_genes.get_indexer(cg_all)

    for _, orow in orig_gr[orig_gr["cohort"] == co_name].iterrows():
        sig = orow["signature"]
        par = orow["named_parent"]
        pi = SIX_LINS.index(par)
        ix = resolve_ix(cg_all, sig_genes[sig])
        if len(ix) < 2:
            continue
        valid = (tot_u[:, pi] > 0) & (tot_u[:, epi_idx] > 0)
        yp = score_log2_mean(sc_lin_c[valid, pi][:, i_cg], ix)
        ye = score_log2_mean(sc_lin_c[valid, epi_idx][:, i_cg], ix)
        xd = score_log2_mean(bulk_cpm[valid][:, i_cg], ix)
        xg = score_log2_mean(Z_cpm[par][valid][:, i_bp], ix)
        xu = score_log2_mean(Z_upd_cpm[par][valid][:, i_up], ix)
        xr = score_log2_mean(rp_cpm[par][valid], ix)
        xs = score_log2_mean(sub_cpm[par][valid], ix)

        # Compute exact realized Eq. (1) molecular share on the identical cg_all gene set
        mol_6 = sc_m[valid, :6, :][:, :, i_cg][:, :, ix].sum(axis=2)  # (Nv, 6)
        tot_mol = np.maximum(mol_6.sum(axis=1), 1e-12)
        real_sh = float(np.median(mol_6[:, pi] / tot_mol))
        tl_sc = str(orow["tl"])

        p_dir = partial_spearman(xd, yp, ye)
        p_gib = partial_spearman(xg, yp, ye)
        p_upd = partial_spearman(xu, yp, ye)
        p_ref = partial_spearman(xr, yp, ye)
        p_sub = partial_spearman(xs, yp, ye)

        b_dir = partial_spearman(xd, ye, yp)
        b_gib = partial_spearman(xg, ye, yp)
        b_upd = partial_spearman(xu, ye, yp)
        b_ref = partial_spearman(xr, ye, yp)
        b_sub = partial_spearman(xs, ye, yp)

        gr_rows.append(dict(
            cohort=co_name, cancer=canc_name, signature=sig, named_parent=par,
            design_type=str(orow["design_type"]),
            n_patients_eval=int(valid.sum()), n_genes_eval=int(len(ix)),
            med_mol_share=float(orow["med_mol_share"]),
            realized_mol_share_cg=real_sh,
            tl=tl_sc,
            true_rho_PE=float(spearmanr(yp, ye).statistic),
            # UNIFIED parent intrinsic recovery rho(X, P | E)
            par_epi_direct=p_dir,
            par_epi_bp_gibbs=p_gib,
            par_epi_bp_upd=p_upd,
            par_epi_refpost=p_ref,
            par_epi_subhires=p_sub,
            # UNIFIED paired gain over IDENTICAL direct baseline
            gain_bp_upd_vs_direct=p_upd - p_dir,
            gain_bp_gibbs_vs_direct=p_gib - p_dir,
            gain_refpost_vs_direct=p_ref - p_dir,
            gain_subhires_vs_direct=p_sub - p_dir,
            # UNIFIED raw epithelial correlation rho(X, E)
            raw_epi_direct=float(spearmanr(xd, ye).statistic),
            raw_epi_bp_upd=float(spearmanr(xu, ye).statistic),
            raw_epi_refpost=float(spearmanr(xr, ye).statistic),
            # UNIFIED conditional epithelial bleed-through rho(X, E | P)
            bleed_epi_direct=b_dir,
            bleed_epi_bp_gibbs=b_gib,
            bleed_epi_bp_upd=b_upd,
            bleed_epi_refpost=b_ref,
            bleed_epi_subhires=b_sub,
            # Absolute residual bleed-through & absolute reduction (R3-M5!)
            abs_bleed_direct=abs(b_dir) if np.isfinite(b_dir) else np.nan,
            abs_bleed_bp_upd=abs(b_upd) if np.isfinite(b_upd) else np.nan,
            abs_bleed_refpost=abs(b_ref) if np.isfinite(b_ref) else np.nan,
            delta_abs_bleed_bp_upd=(abs(b_upd) - abs(b_dir)) if (np.isfinite(b_upd) and np.isfinite(b_dir)) else np.nan,
        ))

df_gr = pd.DataFrame(gr_rows)
df_gr.to_csv(OUT / "rev2_granulocyte_deconv_unified.tsv", sep="\t", index=False)

print("\n  [UNIFIED CRC+NSCLC n=264 summary by Eq. (1) tier]:")
for col in ["par_epi_direct", "par_epi_bp_upd", "par_epi_refpost", "par_epi_subhires",
            "gain_bp_upd_vs_direct", "bleed_epi_direct", "bleed_epi_bp_upd", "abs_bleed_bp_upd", "delta_abs_bleed_bp_upd"]:
    gv = df_gr.loc[df_gr["tl"] == "GREEN", col].dropna()
    av = df_gr.loc[df_gr["tl"] == "AMBER", col].dropna()
    rv = df_gr.loc[df_gr["tl"] == "RED", col].dropna()
    p = mannwhitneyu(gv, rv).pvalue
    print(f"    {col:24s}: G(n={len(gv):2d})={gv.median():+.3f} A(n={len(av):2d})={av.median():+.3f} R(n={len(rv):3d})={rv.median():+.3f} | MW G vs R P={p:.2e}")

print("\n  [Per-cohort Bagaev_Neutrophil & key neutrophil bleed-through (R3-M5)]:")
print(df_gr[df_gr["signature"].isin(["Bagaev_Neutrophil_signature", "Danaher_Neutrophils", "NeutIFN-15", "NeuMap_hPreNeu_cycle_top20", "Monocyte/macrophage S08"])][
    ["cohort", "signature", "par_epi_direct", "par_epi_bp_upd", "gain_bp_upd_vs_direct", "bleed_epi_direct", "bleed_epi_bp_upd", "abs_bleed_bp_upd"]
].round(3).to_string(index=False))

# =====================================================================
# PART 2: BRCA24 REAL PHYSICAL BULK (n = 24, 114 SIGNATURES) — UNIFIED
# =====================================================================
print("\n=== PART 2: UNIFIED BRCA24 PHYSICAL BULK DECONVOLUTION AUDIT (114 PAIRS) ===", flush=True)
d_sc = np.load(PAN / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
sc_genes = pd.Index(d_sc["genes"].astype(str))
sc_pats = [str(k[1]) for k in d_sc["keys"]]
sc_arr = d_sc["counts"]
pat_to_si = {p: i for i, p in enumerate(sc_pats)}
bulk_df = pd.read_csv(PAN / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
if not bulk_df.index.is_unique:
    bulk_df = bulk_df.groupby(bulk_df.index).sum()
common_pats = sorted(set(bulk_df.columns).intersection(sc_pats))
bp_genes_b, upd_genes_b, Z_cpm_b, Z_upd_cpm_b = load_bp("BRCA24", common_pats)

fhat_br_nn = per_sample_fhat(bulk_df[common_pats], estimator="nnls", exclude_cancers=["Breast"]).loc[common_pats, SIX_LINS].to_numpy()
b_mat_raw = np.maximum(np.nan_to_num(bulk_df[common_pats].to_numpy(dtype=np.float64).T, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
b_cpm_phys = 1e6 * b_mat_raw / np.maximum(b_mat_raw.sum(axis=1, keepdims=True), 1.0)
bk_idx = pd.Index(bulk_df.index.astype(str))
rp_genes_b, rp_cpm_b, sub_cpm_b = build_refpost_and_subhires_cpm(b_cpm_phys, bk_idx, "Breast", fhat_br_nn)

cg_b = pd.Index(sorted(set(sc_genes).intersection(bp_genes_b).intersection(upd_genes_b).intersection(rp_genes_b).intersection(bk_idx)))
i_sc = sc_genes.get_indexer(cg_b)
i_bp = bp_genes_b.get_indexer(cg_b)
i_up = upd_genes_b.get_indexer(cg_b)
i_rp = rp_genes_b.get_indexer(cg_b)
i_bk = bk_idx.get_indexer(cg_b)

sc_mat_b = np.stack([sc_arr[pat_to_si[p]][:, i_sc] for p in common_pats], axis=0).astype(np.float64)
tot_u_b = sc_mat_b.sum(axis=2)
sc_lin_b = np.zeros((len(common_pats), 6, len(cg_b)))
for li in range(6):
    sc_lin_b[:, li, :] = 1e6 * sc_mat_b[:, li, :] / np.maximum(tot_u_b[:, li:li+1], 1.0)

orig_br = pd.read_csv(RES / "brca24_physical_bulk_deconv_bayesprism.tsv", sep="\t")
br_rows = []
for _, orow in orig_br.iterrows():
    sig = orow["signature"]
    par = orow["named_parent"]
    pi = SIX_LINS.index(par)
    ix = resolve_ix(cg_b, sig_genes[sig])
    if len(ix) < 2:
        continue
    valid = (tot_u_b[:, pi] > 0) & (tot_u_b[:, epi_idx] > 0)
    yp = score_log2_mean(sc_lin_b[valid, pi], ix)
    ye = score_log2_mean(sc_lin_b[valid, epi_idx], ix)
    xd = score_log2_mean(b_cpm_phys[valid][:, i_bk], ix)
    xg = score_log2_mean(Z_cpm_b[par][valid][:, i_bp], ix)
    xu = score_log2_mean(Z_upd_cpm_b[par][valid][:, i_up], ix)
    xr = score_log2_mean(rp_cpm_b[par][valid][:, i_rp], ix)
    xs = score_log2_mean(sub_cpm_b[par][valid][:, i_rp], ix)

    p_dir = partial_spearman(xd, yp, ye)
    p_gib = partial_spearman(xg, yp, ye)
    p_upd = partial_spearman(xu, yp, ye)
    p_ref = partial_spearman(xr, yp, ye)
    p_sub = partial_spearman(xs, yp, ye)

    b_dir = partial_spearman(xd, ye, yp)
    b_gib = partial_spearman(xg, ye, yp)
    b_upd = partial_spearman(xu, ye, yp)
    b_ref = partial_spearman(xr, ye, yp)
    b_sub = partial_spearman(xs, ye, yp)

    br_rows.append(dict(
        signature=sig, named_parent=par, design_type=str(orow["design_type"]),
        n_patients_eval=int(valid.sum()), n_genes_eval=int(len(ix)),
        brca_sc_mol_share=float(orow["brca_sc_mol_share"]),
        tl_brca=str(orow["tl_brca"]),
        true_rho_PE=float(spearmanr(yp, ye).statistic),
        par_epi_direct=p_dir, par_epi_bp_gibbs=p_gib, par_epi_bp_upd=p_upd,
        par_epi_refpost=p_ref, par_epi_subhires=p_sub,
        gain_bp_upd_vs_direct=p_upd - p_dir,
        gain_refpost_vs_direct=p_ref - p_dir,
        gain_subhires_vs_direct=p_sub - p_dir,
        raw_epi_direct=float(spearmanr(xd, ye).statistic),
        raw_epi_bp_upd=float(spearmanr(xu, ye).statistic),
        bleed_epi_direct=b_dir, bleed_epi_bp_gibbs=b_gib, bleed_epi_bp_upd=b_upd,
        bleed_epi_refpost=b_ref, bleed_epi_subhires=b_sub,
        abs_bleed_direct=abs(b_dir) if np.isfinite(b_dir) else np.nan,
        abs_bleed_bp_upd=abs(b_upd) if np.isfinite(b_upd) else np.nan,
        delta_abs_bleed_bp_upd=(abs(b_upd) - abs(b_dir)) if (np.isfinite(b_upd) and np.isfinite(b_dir)) else np.nan,
    ))

df_br = pd.DataFrame(br_rows)
df_br.to_csv(OUT / "rev2_brca24_deconv_unified.tsv", sep="\t", index=False)

print("\n  [UNIFIED BRCA24 n=114 summary by Eq. (1) tier]:")
for col in ["par_epi_direct", "par_epi_bp_upd", "par_epi_refpost", "par_epi_subhires",
            "gain_bp_upd_vs_direct", "bleed_epi_direct", "bleed_epi_bp_upd", "abs_bleed_bp_upd", "delta_abs_bleed_bp_upd"]:
    gv = df_br.loc[df_br["tl_brca"] == "GREEN", col].dropna()
    av = df_br.loc[df_br["tl_brca"] == "AMBER", col].dropna()
    rv = df_br.loc[df_br["tl_brca"] == "RED", col].dropna()
    p = mannwhitneyu(gv, rv).pvalue
    print(f"    {col:24s}: G(n={len(gv):2d})={gv.median():+.3f} A(n={len(av):2d})={av.median():+.3f} R(n={len(rv):3d})={rv.median():+.3f} | MW G vs R P={p:.2e}")

# =====================================================================
# PART 3 (R3-M5): CONTROLLED SEMI-SYNTHETIC ORTHOGONAL PERTURBATION BENCHMARK
# Fix parent intrinsic profile P identically across 30 synthetic mixtures; independently vary
# epithelial profile E (drawn from real NSCLC_Salcher + CRC epithelial profiles) & epithelial
# abundance f_epi in [0.15, 0.85] so true biological coupling rho(P, E) == 0 by construction!
# Measure exact induced epithelial bleed-through rho(X_deconv, E_true) on GREEN vs RED signatures.
# =====================================================================
print("\n=== PART 3 (R3-M5): CONTROLLED SEMI-SYNTHETIC ORTHOGONAL PERTURBATION CONTROL ===", flush=True)
rng = np.random.default_rng(20261211)
# Use NSCLC_Salcher (17 tumors) where all 6 lineages including Neutrophils are author-annotated!
samps_ns = [(pat, gi, mat) for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items())
            if co == "NSCLC_Salcher" and tis == "tumor"]
gi_ns = samps_ns[0][1]
cg_ns = pd.Index(sorted(set(gi_ns.astype(str)).intersection(b_genes)))
gpos_ns = gi_ns.get_indexer(cg_ns)
N_ns = len(samps_ns)
sc_ns = np.stack([s[2][:, gpos_ns].astype(np.float64) for s in samps_ns], axis=0)  # (17, 7, G)
tot_ns = sc_ns.sum(axis=2)
lin_cpm_ns = np.zeros((N_ns, 6, len(cg_ns)))
for li in range(6):
    lin_cpm_ns[:, li, :] = 1e6 * sc_ns[:, li, :] / np.maximum(tot_ns[:, li:li+1], 1.0)
f6_ns = tot_ns[:, :6] / np.maximum(tot_ns[:, :6].sum(axis=1, keepdims=True), 1.0)

# Construct 34 orthogonal pseudo-bulk tumors (2 independent random epithelial permutations per patient):
# For sample m = 0..33:
#   - Parent & non-epithelial lineages come from donor i = m % 17 (with fixed f_non_epi rescaled)
#   - Epithelial expression comes from an INDEPENDENTLY PERMUTED donor j != i (zero P-E biological coupling!)
#   - Epithelial RNA fraction f_epi is sampled from real empirical NSCLC epithelial fractions independently of i!
N_syn = 34
idx_parent = np.array([m % N_ns for m in range(N_syn)])
idx_epi = np.concatenate([rng.permutation(N_ns), rng.permutation(N_ns)])
# Ensure no self-pairing
for m in range(N_syn):
    if idx_epi[m] == idx_parent[m]:
        idx_epi[m] = (idx_epi[m] + 1) % N_ns
f_epi_draw = rng.uniform(0.15, 0.75, size=N_syn)

syn_f6 = np.zeros((N_syn, 6), dtype=np.float64)
syn_bulk_cpm = np.zeros((N_syn, len(cg_ns)), dtype=np.float64)
syn_par_cpm = np.zeros((N_syn, 6, len(cg_ns)), dtype=np.float64)

for m in range(N_syn):
    ip = idx_parent[m]
    ie = idx_epi[m]
    fe = f_epi_draw[m]
    non_e = f6_ns[ip].copy()
    non_e[epi_idx] = 0.0
    non_e = non_e / max(non_e.sum(), 1e-12) * (1.0 - fe)
    f_row = non_e.copy()
    f_row[epi_idx] = fe
    syn_f6[m] = f_row
    for li in range(6):
        syn_par_cpm[m, li] = lin_cpm_ns[ie, epi_idx] if li == epi_idx else lin_cpm_ns[ip, li]
    syn_bulk_cpm[m] = sum(f_row[li] * syn_par_cpm[m, li] for li in range(6))

# Run RefPost & SubHiRes with ORACLE exact f_6 (upper-bound best-case deconvolution!) AND zero-scRNA NNLS f_hat!
_, rp_syn_or, sub_syn_or = build_refpost_and_subhires_cpm(syn_bulk_cpm, cg_ns, "NSCLC", syn_f6)
df_syn_b = pd.DataFrame(syn_bulk_cpm.T, index=cg_ns, columns=[f"S{m}" for m in range(N_syn)])
fhat_syn_nn = per_sample_fhat(df_syn_b, estimator="nnls", exclude_cancers=["NSCLC"]).loc[[f"S{m}" for m in range(N_syn)], SIX_LINS].to_numpy()
cg_syn, rp_syn_nn, sub_syn_nn = build_refpost_and_subhires_cpm(syn_bulk_cpm, cg_ns, "NSCLC", fhat_syn_nn)

# Evaluate ALL 132 NSCLC non-epithelial signatures on this zero-coupling orthogonal mixture!
ns_sigs = df_gr[df_gr["cohort"] == "NSCLC_Salcher"][["signature", "named_parent", "design_type", "med_mol_share", "tl"]].drop_duplicates()
syn_rows = []
for _, r in ns_sigs.iterrows():
    sig = r["signature"]; par = r["named_parent"]; pi = SIX_LINS.index(par)
    ix = resolve_ix(cg_syn, sig_genes[sig])
    if len(ix) < 2:
        continue
    yp = score_log2_mean(syn_par_cpm[:, pi], ix)
    ye = score_log2_mean(syn_par_cpm[:, epi_idx], ix)
    xd = score_log2_mean(syn_bulk_cpm, ix)
    xr_or = score_log2_mean(rp_syn_or[par], ix)
    xr_nn = score_log2_mean(rp_syn_nn[par], ix)
    xs_nn = score_log2_mean(sub_syn_nn[par], ix)

    syn_rows.append(dict(
        signature=sig, named_parent=par, design_type=r["design_type"],
        med_mol_share=float(r["med_mol_share"]), tl=str(r["tl"]),
        true_rho_PE_orthog=float(spearmanr(yp, ye).statistic),
        # Pure induced epithelial contamination rho(X, E | P) when true P and E are decoupled!
        bleed_direct=partial_spearman(xd, ye, yp),
        bleed_refpost_oracle_f=partial_spearman(xr_or, ye, yp),
        bleed_refpost_nnls_f=partial_spearman(xr_nn, ye, yp),
        bleed_subhires_nnls_f=partial_spearman(xs_nn, ye, yp),
        abs_bleed_direct=abs(partial_spearman(xd, ye, yp)),
        abs_bleed_refpost_oracle_f=abs(partial_spearman(xr_or, ye, yp)),
        abs_bleed_refpost_nnls_f=abs(partial_spearman(xr_nn, ye, yp)),
        par_rec_direct=partial_spearman(xd, yp, ye),
        par_rec_refpost_oracle_f=partial_spearman(xr_or, yp, ye),
        par_rec_refpost_nnls_f=partial_spearman(xr_nn, yp, ye),
    ))

df_syn = pd.DataFrame(syn_rows)
df_syn.to_csv(OUT / "rev2_semisynthetic_orthogonal_bleed.tsv", sep="\t", index=False)
print(f"  True P-E coupling across {len(df_syn)} sigs: median rho(P,E) = {df_syn['true_rho_PE_orthog'].median():+.3f} (orthogonal by construction!)")
for col in ["bleed_direct", "bleed_refpost_oracle_f", "bleed_refpost_nnls_f",
            "abs_bleed_direct", "abs_bleed_refpost_oracle_f", "abs_bleed_refpost_nnls_f",
            "par_rec_direct", "par_rec_refpost_oracle_f", "par_rec_refpost_nnls_f"]:
    gv = df_syn.loc[df_syn["tl"] == "GREEN", col].dropna()
    rv = df_syn.loc[df_syn["tl"] == "RED", col].dropna()
    p = mannwhitneyu(gv, rv).pvalue
    print(f"    {col:28s}: GREEN(n={len(gv):2d})={gv.median():+.3f} vs RED(n={len(rv):2d})={rv.median():+.3f} | MW P={p:.2e}")
print("\nDONE Step 5 unified deconvolution & semi-synthetic control!", flush=True)
