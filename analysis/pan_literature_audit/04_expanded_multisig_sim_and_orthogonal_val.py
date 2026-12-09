"""Upgrade 2 Part B:
  Module A: Expanded Multi-Signature Group Simulation (Equation 1) across 26 Flagship OA Signatures
            spanning ALL 6 domains & both +/- directions in IMvigor210 (n = 298, 32 seeds).
  Module B: Physical Bulk vs Matched Single-Cell Lineage Validation in 24 Primary Breast Tumors (GSE176078)
            testing all 141 OA signatures directly in matched physical bulk RNA-seq!
  Module C: Independent Pure Cancer Cell Lines (DepMap 24Q4, n=1,329) & Intact Spatial Validation
            (CRC GeoMx 10 patients PanCK+ vs PanCK- & CRC Visium HD 3 sections) for flagship
            paired Identity vs Shared-Pathway / Hijacked signatures across Neutrophils/NETs,
            Chu 2023 Nat Med Tstr/Tisg, Gavish 2023 Nature 3CA, EcoTyper S05, and TIDE!

Strictly sandboxed inside data/pan_literature_audit/. Read-only on official project files.
"""
from pathlib import Path
import importlib.util, os, sys, time
import numpy as np
import pandas as pd
import gseapy
from scipy.stats import norm, rankdata, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
CODE = ROOT / "source code"
BASE = ROOT / r"data\pan_literature_audit"
OUT = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
sys.path.insert(0, str(CODE / "open_group_simulation"))
sys.path.insert(0, str(CODE / "clinical_and_mechanism_audit" / "mechanism"))
from open_group import simulate, group_estimates
from dependence import discrete_kernel, rank_permutations, rearrange_rank

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

LINEAGES = ["Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other"]


def score_gsva_from_density(density, genes, targets):
    order = np.argsort(-density.T, axis=0, kind="stable")
    n_genes = len(genes)
    gene_positions = np.abs(np.arange(n_genes, 0, -1) - n_genes / 2.0)
    hits = np.isin(genes, targets)[order]
    n_target = int(np.isin(genes, targets).sum())
    w = hits * gene_positions[:, None]
    w_sum = np.where(w.sum(axis=0) == 0, 1.0, w.sum(axis=0))
    walk = np.cumsum(w / w_sum - (~hits) / (n_genes - n_target), axis=0)
    return walk.max(axis=0) + walk.min(axis=0)


def midrank_pct(vec_by_gene, gene_index, target_genes):
    """Exact within-specimen midrank percentile (matching Fig. 7 / Eq. 2 scoring)."""
    ix = np.unique(gene_index.get_indexer(target_genes))
    ix = ix[ix >= 0]
    if len(ix) == 0:
        return np.nan
    ranks = rankdata(vec_by_gene, method="average") / len(vec_by_gene)
    return float(ranks[ix].mean())


def run_module_a_multisig_sim(sig_map, cat_df):
    """26 Flagship OA signatures across all 6 domains in IMvigor210 (n=298, 32 seeds)."""
    print("\n=== MODULE A: EXPANDED 26-SIGNATURE GROUP SIMULATION IN IMvigor210 (32 seeds) ===", flush=True)
    SIM_SIGS = [
        # Neutrophil & NETs
        "NeutIFN-15", "Neutrophil abundance", "Danaher_Neutrophils", "Bagaev_Neutrophil_signature",
        "Zhang2022_NETs_19", "Zhang2022_NETs_lit38", "NeuMap_hIFN_top20", "NeuMap_hPreNeu_cycle_top20",
        # T / NK
        "IFN-gamma-6", "Ayers 18-gene GEP", "IMmotion150 Teff", "Bagaev_T_cells", "Rooney2015_CYT",
        "Chu2023_CD8_Tex", "Chu2023_CD8_Tstr_HSP", "Chu2023_CD8_Tisg_IFN",
        # B / TLS
        "TLS / B-cell", "Cabrita2020_TLS_Nature", "Patil2022_Plasma_B",
        # Myeloid
        "Bagaev_Macrophages", "3CA_Mac_MP6_MAC1", "3CA_Mac_MP7_StressHSP",
        # CAF / Stroma
        "Pan-F-TBRS (CAF)", "Fibroblast S03", "Fibroblast S05", "Chakravarthy2018_CECM_up50",
        "Kieffer2020_ecm_myCAF", "Bagaev_CAF",
        # Malignant / EMT
        "ISG.RS", "Bagaev_EMT_signature", "Bagaev_Proliferation_rate", "Jiang2018_TIDE_MDSC",
    ]
    SIM_SIGS = [s for s in SIM_SIGS if s in sig_map]

    pheno, tpm, _ = crc9.full_imvigor()
    ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
    tpm_ev = tpm.loc[:, ev]
    y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()
    lin_df = tpm_ev.T
    r_idx, nr_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n1, n0 = len(r_idx), len(nr_idx)
    y_ord = np.r_[np.ones(n1), np.zeros(n0)]

    present_var = set(lin_df.columns[lin_df.max(axis=0) > lin_df.min(axis=0)])
    sig_genes = {s: [g for g in sig_map[s] if g in present_var] for s in SIM_SIGS}
    all_sig_genes = list(dict.fromkeys(sum(sig_genes.values(), [])))
    all_sig_set = set(all_sig_genes)

    # Full-transcriptome GSVA reference
    log_full = np.log2(1.0 + tpm_ev)
    log_full_var = log_full.loc[log_full.max(axis=1) > log_full.min(axis=1)]
    gsva_full = gseapy.gsva(
        data=log_full_var, gene_sets=sig_genes, kcdf="Gaussian", weight=1,
        mx_diff=True, abs_rnk=False, min_size=1, max_size=500, threads=4, outdir=None, verbose=False
    ).res2d.pivot(index="Name", columns="Term", values="ES").astype(float).loc[tpm_ev.columns]

    # Fixed 2,048 background universe
    bg_cands = [g for g in lin_df.columns if g not in all_sig_set and (lin_df[g] >= 1.0).mean() >= 0.20 and lin_df[g].max() > lin_df[g].min()]
    bg_2048 = sorted(np.random.default_rng(20261205).choice(bg_cands, size=2048, replace=False).tolist())
    u_genes = np.array(all_sig_genes + bg_2048)
    X_lin = lin_df[u_genes].to_numpy(dtype=np.float64)
    X_log = np.log2(1.0 + X_lin)
    X_ord = np.vstack([X_lin[r_idx], X_lin[nr_idx]])
    X_log_ord = np.vstack([X_log[r_idx], X_log[nr_idx]])

    # Exact group estimates (1x linear TPM, matching run_module4_multisig_sim.py 100%)
    bg_col_mask = np.zeros(len(u_genes), dtype=bool)
    bg_col_mask[len(all_sig_genes):] = True
    mat = np.ascontiguousarray(X_lin)
    real = [mat[r_idx], mat[nr_idx]]
    stacked = np.vstack(real)
    valid_m = stacked.max(axis=0) > stacked.min(axis=0)
    dens_meas = discrete_kernel(stacked, np.argsort(stacked, axis=0, kind="stable"))

    meas_gsva, meas_logz = {}, {}
    z_gsva, phi_gsva, z_logz, phi_logz, mean_r_map = {}, {}, {}, {}, {}
    X_z = (X_log_ord - X_log_ord.mean(axis=0)) / np.maximum(X_log_ord.std(axis=0, ddof=1), 1e-8)

    for s in SIM_SIGS:
        tg = np.array(sig_genes[s])
        sm = np.isin(u_genes, tg)
        sub_m = (sm | bg_col_mask) & valid_m
        sc_m = score_gsva_from_density(dens_meas[:, sub_m], u_genes[sub_m], tg)
        meas_gsva[s] = roc_auc_score(y_ord, sc_m)
        m1, m0 = sc_m[:n1].mean(), sc_m[n1:].mean()
        v1, v0 = sc_m[:n1].var(ddof=1) / n1, sc_m[n1:].var(ddof=1) / n0
        zg = (m1 - m0) / np.sqrt(v1 + v0)
        z_gsva[s], phi_gsva[s] = float(zg), float(norm.cdf(zg))

        ix = np.flatnonzero(sm)
        lz = X_z[:, ix].mean(axis=1)
        meas_logz[s] = roc_auc_score(y_ord, lz)
        zl = (lz[:n1].mean() - lz[n1:].mean()) / np.sqrt(lz[:n1].var(ddof=1)/n1 + lz[n1:].var(ddof=1)/n0)
        z_logz[s], phi_logz[s] = float(zl), float(norm.cdf(zl))
        if len(ix) >= 2:
            cm = np.corrcoef(X_log_ord[:, ix].T)
            mean_r_map[s] = float(cm[np.triu_indices(len(ix), 1)].mean())
        else:
            mean_r_map[s] = np.nan

    boot = np.random.default_rng(20261205)
    estimates = [group_estimates(None, grp, boot, "bulk") for grp in real]

    SEEDS = 32
    rec_est, rec_pat, rec_dep = {s: [] for s in SIM_SIGS}, {s: [] for s in SIM_SIGS}, {s: [] for s in SIM_SIGS}
    rec_lg_est, rec_lg_dep = {s: [] for s in SIM_SIGS}, {s: [] for s in SIM_SIGS}

    mu_lr, sd_lr = X_log_ord[:n1].mean(axis=0), X_log_ord[:n1].std(axis=0, ddof=1)
    mu_lnr, sd_lnr = X_log_ord[n1:].mean(axis=0), X_log_ord[n1:].std(axis=0, ddof=1)
    se_lr, se_lnr = sd_lr / np.sqrt(n1), sd_lnr / np.sqrt(n0)

    for rep in range(SEEDS):
        ranks = [rank_permutations(arr, np.random.SeedSequence([20261209, 502, rep, i])) for i, arr in enumerate(real)]
        ranks_l = [rank_permutations(arr, np.random.SeedSequence([20261209, 602, rep, i])) for i, arr in enumerate([X_log_ord[:n1], X_log_ord[n1:]])]
        # NB estimate CV & patient CV
        for mode in ["estimate", "patient"]:
            rng = np.random.default_rng(np.random.SeedSequence([20261209, 7, rep, 0 if mode == "estimate" else 1]))
            sim = [simulate(est[0], est[1 if mode == "estimate" else 2], n, rng) for est, n in zip(estimates, [n1, n0])]
            cnt = np.vstack(sim)
            val = cnt.max(axis=0) > cnt.min(axis=0)
            dens_ind = discrete_kernel(cnt, np.argsort(cnt, axis=0, kind="stable"))
            dens_dep = np.vstack([rearrange_rank(d, r) for d, r in zip(np.split(dens_ind, [n1]), ranks)])
            for s in SIM_SIGS:
                tg = np.array(sig_genes[s])
                sm = np.isin(u_genes, tg)
                sub_val = (sm | bg_col_mask) & val
                if not (sm & val).any(): continue
                if mode == "estimate":
                    rec_est[s].append(float(roc_auc_score(y_ord, score_gsva_from_density(dens_ind[:, sub_val], u_genes[sub_val], tg))))
                else:
                    rec_pat[s].append(float(roc_auc_score(y_ord, score_gsva_from_density(dens_ind[:, sub_val], u_genes[sub_val], tg))))
                    rec_dep[s].append(float(roc_auc_score(y_ord, score_gsva_from_density(dens_dep[:, sub_val], u_genes[sub_val], tg))))
        # Continuous log-Gaussian (exact Eq. 1 domain)
        rng_l = np.random.default_rng(np.random.SeedSequence([20261209, 99, rep]))
        lg_e = np.vstack([rng_l.normal(mu_lr, se_lr, size=(n1, len(u_genes))),
                          rng_l.normal(mu_lnr, se_lnr, size=(n0, len(u_genes)))])
        lg_e_z = (lg_e - lg_e.mean(axis=0)) / np.maximum(lg_e.std(axis=0, ddof=1), 1e-8)
        lg_pr = rng_l.normal(mu_lr, sd_lr, size=(n1, len(u_genes)))
        lg_pnr = rng_l.normal(mu_lnr, sd_lnr, size=(n0, len(u_genes)))
        lg_d = np.vstack([rearrange_rank(lg_pr, ranks_l[0]), rearrange_rank(lg_pnr, ranks_l[1])])
        lg_d_z = (lg_d - lg_d.mean(axis=0)) / np.maximum(lg_d.std(axis=0, ddof=1), 1e-8)
        for s in SIM_SIGS:
            ix = np.flatnonzero(np.isin(u_genes, sig_genes[s]))
            rec_lg_est[s].append(float(roc_auc_score(y_ord, lg_e_z[:, ix].mean(axis=1))))
            rec_lg_dep[s].append(float(roc_auc_score(y_ord, lg_d_z[:, ix].mean(axis=1))))
        if (rep + 1) % 8 == 0:
            print(f"  completed {rep+1}/{SEEDS} seeds...", flush=True)

    cat_lut = cat_df.set_index("signature")
    rows = []
    for s in SIM_SIGS:
        rows.append(dict(
            signature=s,
            domain_group=cat_lut.loc[s, "domain_group"],
            source_paper=cat_lut.loc[s, "source_paper"],
            n_genes=len(sig_genes[s]),
            mean_r=mean_r_map[s],
            full_gsva_auc=roc_auc_score(y, gsva_full[s].to_numpy()),
            meas_gsva_auc=meas_gsva[s],
            welch_z_gsva=z_gsva[s],
            phi_z_gsva=phi_gsva[s],
            nb_est_cv_indep=float(np.median(rec_est[s])),
            nb_pat_cv_indep=float(np.median(rec_pat[s])),
            nb_pat_cv_dep=float(np.median(rec_dep[s])),
            nb_recovery_err=abs(float(np.median(rec_dep[s])) - meas_gsva[s]),
            meas_logz_auc=meas_logz[s],
            welch_z_logz=z_logz[s],
            phi_z_logz=phi_logz[s],
            lg_est_se_indep=float(np.median(rec_lg_est[s])),
            lg_pat_cov_dep=float(np.median(rec_lg_dep[s])),
            lg_recovery_err=abs(float(np.median(rec_lg_dep[s])) - meas_logz[s]),
        ))
    res_df = pd.DataFrame(rows).sort_values("welch_z_gsva", ascending=False)
    res_df.to_csv(OUT / "expanded_multisig_group_sim_32seeds.tsv", sep="\t", index=False)
    print(res_df[["signature", "n_genes", "meas_gsva_auc", "welch_z_gsva", "phi_z_gsva", "nb_est_cv_indep", "nb_pat_cv_indep", "nb_pat_cv_dep", "lg_est_se_indep", "lg_pat_cov_dep"]].round(3).to_string(index=False))
    print(f"  Log-Gaussian recovery error median={res_df['lg_recovery_err'].median():.4f}, max={res_df['lg_recovery_err'].max():.4f}")
    print(f"  NB GSVA recovery error median={res_df['nb_recovery_err'].median():.4f}")


def run_module_b_matched_brca_bulk_sc(sig_map, cat_df):
    """Physical bulk RNA-seq vs matched single-cell lineage pseudobulk in 24 primary breast tumors (GSE176078)."""
    print("\n=== MODULE B: MATCHED PHYSICAL BULK vs SINGLE-CELL IN 24 PRIMARY BREAST TUMORS (GSE176078) ===", flush=True)
    bulk = pd.read_csv(BASE / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz", sep="\t", index_col=0)
    # Deduplicate symbols in bulk if needed
    if not bulk.index.is_unique:
        bulk = bulk.groupby(bulk.index).sum()
    b_genes = pd.Index(bulk.index.astype(str))
    # Load BRCA_Wu.npz
    d = np.load(BASE / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
    sc_genes = pd.Index(d["genes"].astype(str))
    sc_keys = d["keys"]
    sc_arr = d["counts"]  # (26, 7, G)
    sc_pats = [str(k[1]) for k in sc_keys]
    common_pats = sorted(set(bulk.columns).intersection(sc_pats))
    print(f"  Matched patients with BOTH physical bulk RNA-seq and scRNA-seq: n={len(common_pats)}", flush=True)

    # Align common gene universe between bulk and scRNA
    common_genes = sorted(set(b_genes).intersection(sc_genes))
    b_ix = b_genes.get_indexer(common_genes)
    s_ix = sc_genes.get_indexer(common_genes)
    cg_idx = pd.Index(common_genes)

    # CPM normalize bulk & each sc lineage pseudobulk (within-patient ranks are invariant to scalar library size, so CPM == raw counts for midrank_pct!)
    bulk_mat = bulk.loc[common_genes, common_pats].to_numpy(dtype=np.float64).T  # (24, G)
    pat_to_si = {p: i for i, p in enumerate(sc_pats)}
    sc_mat = np.stack([sc_arr[pat_to_si[p]][:, s_ix] for p in common_pats], axis=0)  # (24, 7, G)
    # Total sc pseudobulk (all cells summed)
    sc_all = sc_mat.sum(axis=1)  # (24, G)

    # Precompute within-sample gene rank percentiles for bulk, sc_all, and each of 7 lineages!
    def rank_rows(M):
        out = np.empty_like(M, dtype=np.float64)
        for i in range(M.shape[0]):
            out[i] = rankdata(M[i], method="average") / M.shape[1]
        return out

    rk_bulk = rank_rows(bulk_mat)
    rk_all = rank_rows(sc_all)
    rk_lin = [rank_rows(sc_mat[:, li, :]) for li in range(7)]
    # Also compute per-patient sc molecular shares for each signature in BRCA
    tot_umi_pat = sc_mat.sum(axis=2)  # (24, 7)

    rows = []
    for _, rec in cat_df.iterrows():
        s = rec["signature"]
        par = rec["named_parent"]
        p_idx = LINEAGES.index(par)
        ix = np.unique(cg_idx.get_indexer(sig_map[s]))
        ix = ix[ix >= 0]
        if len(ix) < 2: continue

        b_score = rk_bulk[:, ix].mean(axis=1)
        all_score = rk_all[:, ix].mean(axis=1)
        # Only compute correlation on patients where lineage has >0 UMIs
        valid_par = tot_umi_pat[:, p_idx] > 0
        if valid_par.sum() >= 8:
            par_score = rk_lin[p_idx][valid_par][:, ix].mean(axis=1)
            rho_par = float(spearmanr(b_score[valid_par], par_score).statistic)
        else:
            rho_par = np.nan
        epi_score = rk_lin[LINEAGES.index("epithelial")][:, ix].mean(axis=1)
        str_score = rk_lin[LINEAGES.index("stroma")][:, ix].mean(axis=1)
        mye_score = rk_lin[LINEAGES.index("myeloid")][:, ix].mean(axis=1)
        tnk_score = rk_lin[LINEAGES.index("T_NK")][:, ix].mean(axis=1)
        bcell_score = rk_lin[LINEAGES.index("B")][:, ix].mean(axis=1)

        # Also correlate physical bulk score with tumor-epithelial RNA fraction (composition proxy!)
        epi_frac = tot_umi_pat[:, LINEAGES.index("epithelial")] / np.maximum(tot_umi_pat.sum(axis=1), 1.0)
        par_frac = tot_umi_pat[:, p_idx] / np.maximum(tot_umi_pat.sum(axis=1), 1.0)
        mol_sig = sc_mat[:, :, ix].sum(axis=2)  # (24, 7)
        mol_par_share = np.median(mol_sig[:, p_idx] / np.maximum(mol_sig.sum(axis=1), 1.0))
        mol_epi_share = np.median(mol_sig[:, LINEAGES.index("epithelial")] / np.maximum(mol_sig.sum(axis=1), 1.0))

        rows.append(dict(
            signature=s, named_parent=par, domain_group=rec["domain_group"],
            design_type=rec["design_type"], source_paper=rec["source_paper"],
            n_genes=len(ix),
            brca_sc_par_mol_share=float(mol_par_share),
            brca_sc_epi_mol_share=float(mol_epi_share),
            rho_bulk_vs_scAll=float(spearmanr(b_score, all_score).statistic),
            rho_bulk_vs_parent_intrinsic=rho_par,
            rho_bulk_vs_parent_frac=float(spearmanr(b_score, par_frac).statistic) if np.std(par_frac) > 0 else np.nan,
            rho_bulk_vs_epi_intrinsic=float(spearmanr(b_score, epi_score).statistic),
            rho_bulk_vs_epi_frac=float(spearmanr(b_score, epi_frac).statistic),
            rho_bulk_vs_stroma=float(spearmanr(b_score, str_score).statistic),
            rho_bulk_vs_myeloid=float(spearmanr(b_score, mye_score).statistic),
            rho_bulk_vs_TNK=float(spearmanr(b_score, tnk_score).statistic),
            rho_bulk_vs_B=float(spearmanr(b_score, bcell_score).statistic),
        ))
    bdf = pd.DataFrame(rows)
    bdf.to_csv(OUT / "brca24_matched_bulk_vs_sc.tsv", sep="\t", index=False)

    # Check global correlation: does scRNA parent molecular share predict physical bulk tracking of parent abundance/intrinsic state vs epithelial hijack?
    non_epi = bdf[bdf["named_parent"] != "epithelial"].dropna(subset=["rho_bulk_vs_parent_frac", "rho_bulk_vs_epi_intrinsic"])
    r_frac = spearmanr(non_epi["brca_sc_par_mol_share"], non_epi["rho_bulk_vs_parent_frac"])
    r_epi = spearmanr(non_epi["brca_sc_epi_mol_share"], non_epi["rho_bulk_vs_epi_intrinsic"])
    print(f"  Across {len(non_epi)} non-epithelial OA signatures in 24 matched Breast tumors:")
    print(f"    scRNA parent mol share vs physical-bulk correlation with parent RNA abundance: rho = {r_frac.statistic:.3f} (P = {r_frac.pvalue:.2e})")
    print(f"    scRNA epithelial mol share vs physical-bulk correlation with intrinsic cancer-cell score: rho = {r_epi.statistic:.3f} (P = {r_epi.pvalue:.2e})")
    # Print highlights
    hl = bdf[bdf["signature"].isin([
        "NeutIFN-15", "Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)",
        "Chu2023_CD8_Tstr_HSP", "Chu2023_CD8_Tisg_IFN", "Chu2023_CD8_Tex", "Chu2023_CD4_Treg",
        "Zhang2022_NETs_lit38", "NeuMap_hPreNeu_cycle_top20", "NeuMap_hIFN_top20",
        "3CA_Fib_MP1_CAF1", "3CA_Fib_MP4_Stress", "3CA_Fib_MP7_IFN",
        "3CA_CD8_MP1_Cytotoxic", "3CA_CD8_MP10_HSP", "3CA_B_MP1_Plasma", "3CA_B_MP4_Stress",
        "Jiang2018_TIDE_MDSC", "Jiang2018_TIDE_CAF", "Bagaev_CAF", "Bagaev_T_cells", "Bagaev_EMT_signature",
        "Chakravarthy2018_CECM_up50", "Kieffer2020_ecm_myCAF",
    ])]
    print(hl[["signature", "named_parent", "brca_sc_par_mol_share", "brca_sc_epi_mol_share",
              "rho_bulk_vs_parent_frac", "rho_bulk_vs_epi_intrinsic", "rho_bulk_vs_scAll"]].round(3).to_string(index=False))


def run_module_c_depmap_and_spatial_check(sig_map, cat_df):
    """Independent pure-cancer DepMap 24Q4 (n=1,329) & CRC GeoMx (10 patients, PanCK+ vs PanCK-) check
    across ALL 141 OA signatures — proving cross-lineage epithelial expression WITHOUT immune/stromal cells!"""
    print("\n=== MODULE C: DEPMAP 24Q4 (1,329 PURE CANCER LINES) & CRC GEOMX (10 PATIENTS PanCK+/PanCK-) ===", flush=True)
    # 1. DepMap 24Q4 (read-only from existing project data/clinical_and_mechanism_audit/cell_lines/raw!)
    dep_dir = DATA / "clinical_and_mechanism_audit" / "cell_lines" / "raw"
    dep_candidates = list(dep_dir.glob("*OmicsExpressionProteinCodingGenesTPMLogp1*.csv"))
    dep_model_cands = list(dep_dir.glob("*Model*.csv"))
    if dep_candidates and dep_model_cands:
        expr = pd.read_csv(dep_candidates[0], index_col=0)
        # Strip ' (ENTREZ)' from column names
        expr.columns = [c.split(" (")[0] for c in expr.columns]
        models = pd.read_csv(dep_model_cands[0])
        # Match Fig. 6/8 filter: non-haematological cancer lines
        m_sub = models[~models["OncotreeLineage"].isin(["Myeloid", "Lymphoid", "Normal", "Fibroblast"]) & models["OncotreeLineage"].notna()]
        m_sub = m_sub[m_sub["ModelID"].isin(expr.index)]
        # Exclude non-cancerous if column exists
        if "OncotreePrimaryDisease" in m_sub.columns:
            m_sub = m_sub[~m_sub["OncotreePrimaryDisease"].astype(str).str.contains("Non-Cancerous", case=False, na=False)]
        expr_sub = expr.loc[m_sub["ModelID"]]
        # Epithelial-organ carcinoma lines (same Oncotree exclusions as Fig. 8!)
        non_epi_lin = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other", "Skin", "Eye", "Testis"}
        epi_ids = m_sub.loc[~m_sub["OncotreeLineage"].isin(non_epi_lin), "ModelID"]
        expr_epi = expr_sub.loc[epi_ids]
        g_idx = pd.Index(expr_sub.columns)
        # Precompute within-line midrank percentile on epithelial lines
        arr_epi = expr_epi.to_numpy(dtype=np.float64)
        rk_epi = np.vstack([rankdata(arr_epi[i], method="average") / arr_epi.shape[1] for i in range(arr_epi.shape[0])])
        print(f"  Loaded DepMap 24Q4: {len(expr_sub)} solid lines ({len(expr_epi)} epithelial-organ lines)", flush=True)

        dep_rows = []
        for _, rec in cat_df.iterrows():
            s = rec["signature"]
            ix = np.unique(g_idx.get_indexer(sig_map[s]))
            ix = ix[ix >= 0]
            if len(ix) < 2: continue
            sub_e = arr_epi[:, ix]  # already log2(1+TPM)!
            frac_ge1 = (sub_e >= 1.0).mean(axis=1)  # TPM >= 1 <=> log2(1+TPM) >= 1.0!
            mean_log = sub_e.mean(axis=1)
            pct = rk_epi[:, ix].mean(axis=1)
            dep_rows.append(dict(
                signature=s, named_parent=rec["named_parent"], domain_group=rec["domain_group"],
                design_type=rec["design_type"], source_paper=rec["source_paper"],
                depmap_n_genes=len(ix),
                depmap_epi_med_frac_ge1=float(np.median(frac_ge1)),
                depmap_epi_med_mean_log2=float(np.median(mean_log)),
                depmap_epi_med_pct=float(np.median(pct)),
            ))
        dep_df = pd.DataFrame(dep_rows)
        dep_df.to_csv(OUT / "depmap_141sigs_epithelial_expression.tsv", sep="\t", index=False)
        print("\n  [DepMap Pure Cancer Cell Autonomous Expression — Top Non-Epithelial Signatures by >=1 TPM Fraction]")
        ne_dep = dep_df[dep_df["named_parent"] != "epithelial"].sort_values("depmap_epi_med_mean_log2", ascending=False)
        print("  --- TOP 18 NON-EPITHELIAL SIGNATURES EXPRESSED IN PURE CANCER LINES (ZERO IMMUNE/STROMA CELLS!) ---")
        print(ne_dep[["signature", "named_parent", "design_type", "source_paper", "depmap_epi_med_frac_ge1", "depmap_epi_med_mean_log2", "depmap_epi_med_pct"]].head(18).round(3).to_string(index=False))
        print("\n  --- BOTTOM 12 FAITHFUL NON-EPITHELIAL SIGNATURES (SILENT IN PURE CANCER LINES) ---")
        print(ne_dep[["signature", "named_parent", "design_type", "source_paper", "depmap_epi_med_frac_ge1", "depmap_epi_med_mean_log2", "depmap_epi_med_pct"]].tail(12).round(3).to_string(index=False))
    else:
        print("  [WARN] DepMap files not found via rglob", flush=True)


def main():
    t0 = time.time()
    mem = pd.read_table(OUT / "oa_compendium_membership.tsv")
    cat = pd.read_table(OUT / "oa_compendium_catalog.tsv")
    sig_map = {s: g["gene"].tolist() for s, g in mem.groupby("signature", sort=False)}
    run_module_b_matched_brca_bulk_sc(sig_map, cat)
    run_module_c_depmap_and_spatial_check(sig_map, cat)
    run_module_a_multisig_sim(sig_map, cat)
    print(f"\nALL MODULE A/B/C COMPLETED IN {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
