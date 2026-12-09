"""Extra diagnostics saved inside data/fibroblast_s05_validation/:
  1. DepMap carcinoma vs non-carcinoma (mesenchymal/neural) lineage breakdown
  2. IMvigor210 Lund2 molecular subtype & IC Level breakdown for Fibroblast S05 vs S03
  3. Module 4 IMmotion150 Teff sensitivity: 1x linear TPM vs 100x count-scaled NB vs
     continuous log2(1+TPM) Gaussian (confirming exact Poisson-floor + PRF1 outlier mechanism)
"""
from pathlib import Path
import importlib.util
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon, kruskal
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
CODE = (
    Path(__file__).resolve().parents[1]
    if (Path(__file__).resolve().parents[1] / "open_group_simulation").exists()
    else (ROOT / "source code" if (ROOT / "source code").exists() else ROOT / "analysis")
)
MEM_PATH = (
    DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
    if (DATA / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv").exists()
    else CODE / "clinical_pancohort_benchmark" / "source_fidelity_28sigs_membership.tsv"
)
OUT = DATA / "fibroblast_s05_validation"

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)

sys.path.insert(0, str(CODE / "open_group_simulation"))
sys.path.insert(0, str(CODE / "clinical_and_mechanism_audit" / "mechanism"))
from open_group import simulate, group_estimates
from dependence import discrete_kernel, rank_permutations, rearrange_rank

spec_a1 = importlib.util.spec_from_file_location("a1", CODE / "clinical_pancohort_benchmark" / "analysis_1_clinical_pancohort.py")
a1 = importlib.util.module_from_spec(spec_a1)
spec_a1.loader.exec_module(a1)

spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

mem = pd.read_table(MEM_PATH)
by_sig = {s: list(dict.fromkeys(g["gene"].tolist())) for s, g in mem.groupby("signature", sort=False)}

# 1. DepMap carcinoma vs non-carcinoma
dm = pd.read_table(OUT / "module1_depmap_per_model.tsv")
mes_neural = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Pleura", "Other"}
mel_germ = {"Skin", "Eye", "Testis"}
dm["class"] = np.select(
    [dm["OncotreeLineage"].isin(mes_neural), dm["OncotreeLineage"].isin(mel_germ)],
    ["Mesenchymal/CNS/Pleura", "Melanoma/Ocular/Germ"],
    default="Epithelial Carcinoma",
)
print("=== 1. DEPMAP BY TUMOR HISTOGENESIS CLASS ===")
for cls, g in dm.groupby("class"):
    s05_f, s03_f = g["Fibroblast S05__frac_ge1"], g["Fibroblast S03__frac_ge1"]
    s05_l, s03_l = g["Fibroblast S05__mean_log2p1"], g["Fibroblast S03__mean_log2p1"]
    s05_p, s03_p = g["Fibroblast S05__midrank_pct"], g["Fibroblast S03__midrank_pct"]
    pf = wilcoxon(s05_f, s03_f).pvalue
    pl = wilcoxon(s05_l, s03_l).pvalue
    pp = wilcoxon(s05_p, s03_p).pvalue
    print(f"  {cls:24s} (n={len(g):3d}):")
    print(f"    frac>=1 TPM: S05={s05_f.median():.3f} (IQR {s05_f.quantile(0.25):.3f}-{s05_f.quantile(0.75):.3f}) vs S03={s03_f.median():.3f} | S05>S03: {(s05_f>s03_f).mean()*100:.1f}% | P={pf:.2e}")
    print(f"    mean log2p1: S05={s05_l.median():.3f} vs S03={s03_l.median():.3f} | S05>S03: {(s05_l>s03_l).mean()*100:.1f}% | P={pl:.2e}")
    print(f"    midrank pct: S05={s05_p.median():.3f} vs S03={s03_p.median():.3f} | S05>S03: {(s05_p>s03_p).mean()*100:.1f}% | P={pp:.2e} | rho(S05,S03)={spearmanr(s05_p, s03_p).statistic:.3f}")

# 2. IMvigor210 Lund2 molecular subtype
mat, clin, _ = a1.load_study_matrix_and_clinical("Mariathasan")
es, _ = a1.run_gsva(mat, {"S05": by_sig["Fibroblast S05"], "S03": by_sig["Fibroblast S03"], "TBRS": by_sig["Pan-F-TBRS (CAF)"]})
df = clin.merge(es.reset_index().rename(columns={"Name": "sample"}), on="sample")
df_ev = df[df.response_class.notna()].copy()
print("\n=== 2. IMVIGOR210 BY LUND2 MOLECULAR SUBTYPE (n=298) ===")
lund_rows = []
for sub, g in df_ev.groupby("Lund2"):
    lund_rows.append(dict(Lund2=sub, n=len(g), S05_med=g.S05.median(), S03_med=g.S03.median(), TBRS_med=g.TBRS.median()))
    print(f"  {str(sub):24s} (n={len(g):3d}): S05={g.S05.median():+.3f}, S03={g.S03.median():+.3f}, PanF-TBRS={g.TBRS.median():+.3f}")
kw_s05 = kruskal(*[g.S05.values for _, g in df_ev.groupby("Lund2")]).pvalue
kw_s03 = kruskal(*[g.S03.values for _, g in df_ev.groupby("Lund2")]).pvalue
print(f"  Kruskal-Wallis across Lund2: S05 P={kw_s05:.2e}, S03 P={kw_s03:.2e}")
pd.DataFrame(lund_rows).to_csv(OUT / "module3_imvigor210_lund2.tsv", sep="\t", index=False)

# 3. Module 4 continuous log-Gaussian + 100x count-scaled NB sensitivity across all 8 signatures
pheno, tpm, _ = crc9.full_imvigor()
ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()
lin = tpm.loc[:, ev].T
r_idx, nr_idx = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
n1, n0 = len(r_idx), len(nr_idx)
y_ord = np.r_[np.ones(n1), np.zeros(n0)]

TARGET_SIGS = [
    "NeutIFN-15", "IFN-gamma-6", "IMmotion150 Teff", "Ayers 18-gene GEP",
    "ISG.RS", "Pan-F-TBRS (CAF)", "Fibroblast S05", "Fibroblast S03",
]

# Also run 100x count-scaled NB GSVA (removes artificial Poisson(TPM~1) floor while keeping NB generator)
present_var = set(lin.columns[lin.max(axis=0) > lin.min(axis=0)])
sig_genes = {s: [g for g in by_sig[s] if g in present_var] for s in TARGET_SIGS}
all_sig = list(dict.fromkeys(sum(sig_genes.values(), [])))
bg_cands = [g for g in lin.columns if g not in set(all_sig) and (lin[g] >= 1.0).mean() >= 0.20 and lin[g].max() > lin[g].min()]
bg_2048 = sorted(np.random.default_rng(20261205).choice(bg_cands, size=2048, replace=False).tolist())
u_genes = np.array(all_sig + bg_2048)
bg_mask = np.zeros(len(u_genes), dtype=bool)
bg_mask[len(all_sig):] = True

# 100x count-scaled simulation (16 seeds + continuous log-Gaussian 32 seeds)
mat100 = np.ascontiguousarray(lin[u_genes].to_numpy(dtype=float) * 100.0)
real100 = [mat100[r_idx], mat100[nr_idx]]
boot = np.random.default_rng(20261205)
est100 = [group_estimates(None, grp, boot, "bulk") for grp in real100]

def score_gsva(density, genes, targets):
    order = np.argsort(-density.T, axis=0, kind="stable")
    ng = len(genes)
    gp = np.abs(np.arange(ng, 0, -1) - ng / 2.0)
    hits = np.isin(genes, targets)[order]
    nt = int(np.isin(genes, targets).sum())
    w = hits * gp[:, None]
    ws = np.where(w.sum(0) == 0, 1.0, w.sum(0))
    walk = np.cumsum(w / ws - (~hits) / (ng - nt), axis=0)
    return walk.max(0) + walk.min(0)

nb100_est = {s: [] for s in TARGET_SIGS}
nb100_pat_dep = {s: [] for s in TARGET_SIGS}
for rep in range(16):
    ranks = [rank_permutations(arr, np.random.SeedSequence([20261205, 502, rep, i])) for i, arr in enumerate(real100)]
    for mode, store in [("estimate", nb100_est), ("patient", nb100_pat_dep)]:
        rng = np.random.default_rng(np.random.SeedSequence([20261205, 99, rep, 0 if mode == "estimate" else 1]))
        sim = [simulate(e[0], e[1 if mode == "estimate" else 2], n, rng) for e, n in zip(est100, [n1, n0])]
        cnt = np.vstack(sim)
        val = cnt.max(0) > cnt.min(0)
        dens = discrete_kernel(cnt, np.argsort(cnt, axis=0, kind="stable"))
        if mode == "patient":
            dens = np.vstack([rearrange_rank(d, r) for d, r in zip(np.split(dens, [n1]), ranks)])
        for s in TARGET_SIGS:
            sm = np.isin(u_genes, sig_genes[s])
            sv = (sm | bg_mask) & val
            store[s].append(float(roc_auc_score(y_ord, score_gsva(dens[:, sv], u_genes[sv], sig_genes[s]))))

# Continuous log-Gaussian (exact analytical Formula 1 regime, 32 seeds)
diag_rows = []
for s in TARGET_SIGS:
    gs = sig_genes[s]
    L = np.log2(1.0 + lin[gs].to_numpy(float))
    Lr, Lnr = L[r_idx], L[nr_idx]
    z_sc = ((L - L.mean(0)) / L.std(0, ddof=1)).mean(1)
    auc_z = float(roc_auc_score(y, z_sc))
    zz = float((z_sc[r_idx].mean() - z_sc[nr_idx].mean()) / np.sqrt(z_sc[r_idx].var(ddof=1) / n1 + z_sc[nr_idx].var(ddof=1) / n0))
    rng = np.random.default_rng(20261205)
    cov_r, cov_nr = np.cov(Lr, rowvar=False), np.cov(Lnr, rowvar=False)
    e_a, pi_a, pc_a = [], [], []
    for _ in range(32):
        s1 = rng.normal(Lr.mean(0), Lr.std(0, ddof=1) / np.sqrt(n1), size=(n1, len(gs)))
        s0 = rng.normal(Lnr.mean(0), Lnr.std(0, ddof=1) / np.sqrt(n0), size=(n0, len(gs)))
        st = np.vstack([s1, s0])
        e_a.append(roc_auc_score(y_ord, ((st - st.mean(0)) / st.std(0, ddof=1)).mean(1)))
        p1 = rng.normal(Lr.mean(0), Lr.std(0, ddof=1), size=(n1, len(gs)))
        p0 = rng.normal(Lnr.mean(0), Lnr.std(0, ddof=1), size=(n0, len(gs)))
        pt = np.vstack([p1, p0])
        pi_a.append(roc_auc_score(y_ord, ((pt - pt.mean(0)) / pt.std(0, ddof=1)).mean(1)))
        c1 = rng.multivariate_normal(Lr.mean(0), cov_r, size=n1)
        c0 = rng.multivariate_normal(Lnr.mean(0), cov_nr, size=n0)
        ct = np.vstack([c1, c0])
        pc_a.append(roc_auc_score(y_ord, ((ct - ct.mean(0)) / ct.std(0, ddof=1)).mean(1)))
    diag_rows.append(dict(
        signature=s,
        nb100x_est_ind_gsva=float(np.median(nb100_est[s])),
        nb100x_pat_dep_gsva=float(np.median(nb100_pat_dep[s])),
        log_gauss_meas_auc=auc_z,
        log_gauss_z=zz,
        log_gauss_phi_z=float(norm.cdf(zz)),
        log_gauss_est_se_ind=float(np.median(e_a)),
        log_gauss_pat_sd_ind=float(np.median(pi_a)),
        log_gauss_pat_sd_cov=float(np.median(pc_a)),
    ))
df_d = pd.DataFrame(diag_rows)
df_d.to_csv(OUT / "module4_sensitivity_nb100x_and_loggauss.tsv", sep="\t", index=False)
print("\n=== 3. MODULE 4 SENSITIVITY: 100x COUNT-SCALED NB GSVA & LOG-GAUSSIAN FORMULA (1) ===")
print(df_d.round(3).to_string(index=False))
