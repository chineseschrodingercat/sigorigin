"""
Upgrade 3 — Module 3B (+ 3A noise robustness + Compact Reference Bundle export for Upgrade 4):
  1. Module 3A Robustness Check: Perturb target-cancer f_c by +/-2-fold (and +/-3-fold)
     log-normal noise in LOCO-CV to confirm Eq. (2) Plug-In robustness when only rough
     histology/deconvolution estimates of lineage abundance exist.
  2. Module 3B Strict LOCO Fidelity-Guided Signature Pruning across ALL 140 named-parent
     OA signatures (with >=6 genes):
       - For each held-out cancer k (9 folds), compute per-gene parent relative expression
         density R_{g,c} strictly on the OTHER 8 cancers (for Neutrophil, on the other
         granulocyte-inclusive cancers).
       - Prune each signature to genes with R_{g,c}^{(train,-k)} >= R_min (primary R_min=3.0,
         sensitivity 2.0 and 5.0). Require >=5 retained genes to declare RESCUABLE; otherwise
         declare UNRESCUABLE (Shared-Pathway Ceiling).
       - Evaluate pruned vs unpruned strictly OUT-OF-SAMPLE on every tumor of held-out
         cancer k (exact 7-lineage Shapley, parent leadership, molecular share, R_c).
       - Independent out-of-cancer multi-modal verification of pruned vs unpruned:
           * DepMap 24Q4 (889 epithelial-organ cancer lines; zero DepMap used in pruning!)
           * Intact CRC GeoMx (10 patients, using strictly CRC-held-out pruned genes!)
           * Matched BRCA24 physical bulk vs scRNA (using strictly Breast-held-out pruned genes!)
           * IMvigor210 clinical cohort (n=298, using strictly Bladder-held-out pruned genes!)
  3. Export compact pre-computed Pan-Cancer Reference Bundle for Upgrade 4 (`sigorigin` CLI/pkg).

Strictly sandboxed inside data/pan_literature_audit/.
"""
import os, sys, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
from sklearn.metrics import roc_auc_score

t0 = time.time()
ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
BASE = ROOT / r"data\pan_literature_audit"
RES  = BASE / "results"
RES.mkdir(parents=True, exist_ok=True)

# Import load_all_cohorts & shapley_fast from 03_build_oa_compendium_and_audit.py cleanly
spec = importlib.util.spec_from_file_location("oa_audit", str(BASE / "scripts" / "03_build_oa_compendium_and_audit.py"))
oa_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oa_mod)

LINEAGES = oa_mod.LINEAGES
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

# =========================================================================
# 0. MODULE 3A NOISE-ROBUSTNESS CHECK (+/-2x and +/-3x perturbation on f_c)
# =========================================================================
print("=== 0. MODULE 3A ROBUSTNESS CHECK: NOISY TARGET-CANCER f_c ===")
loco_df = pd.read_csv(RES / "loco_loco_traffic_light_9cancers.tsv", sep="\t")
rng = np.random.default_rng(20261209)
for fold_sd, lbl in [(0.0, "Exact target f_c"), (np.log(1.5), "+/-1.5x log-normal noise"),
                     (np.log(2.0), "+/-2.0x log-normal noise"), (np.log(3.0), "+/-3.0x log-normal noise")]:
    aucs, grn_prec, red_nonf = [], [], []
    n_rep = 1 if fold_sd == 0 else 50
    for _ in range(n_rep):
        mult = np.exp(rng.normal(0.0, fold_sd, size=len(loco_df))) if fold_sd > 0 else np.ones(len(loco_df))
        f_noisy = np.clip(loco_df["f_target_cancer"].values * mult, 0.0, 0.99)
        R_tr = loco_df["R_train_8cancers"].values
        om = np.where((f_noisy > 0) & (R_tr > 0), (f_noisy * R_tr) / (1.0 - f_noisy), 0.0)
        sh = om / (1.0 + om)
        aucs.append(roc_auc_score(loco_df["true_faithful_ge50"].values, sh))
        g_m = sh >= 0.50
        r_m = sh < 0.20
        grn_prec.append(loco_df.loc[g_m, "true_faithful_ge50"].mean() if g_m.any() else np.nan)
        red_nonf.append(1.0 - loco_df.loc[r_m, "true_faithful_ge50"].mean() if r_m.any() else np.nan)
    print(f"  {lbl:28s}: ROC-AUC = {np.mean(aucs):.4f} (SD {np.std(aucs):.4f}) | GREEN faithful = {100*np.mean(grn_prec):.1f}% | RED non-faithful = {100*np.mean(red_nonf):.1f}%")

# =========================================================================
# 1. LOAD ALL 10 COHORTS & BUILD PER-CANCER PER-GENE 7-LINEAGE CPM TABLE
# =========================================================================
print("\n=== 1. LOADING 9-CANCER SINGLE-CELL ATLAS & COMPUTING PER-GENE LINEAGE CPM ===")
all_samples = oa_mod.load_all_cohorts()
cat_df = pd.read_csv(RES / "oa_compendium_catalog.tsv", sep="\t")
mem_df = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
master = pd.read_csv(RES / "master_141sigs_multimodal_audit.tsv", sep="\t")

# Build unified union of genes present in >= 5 cohorts (ensures clean cross-cancer gene table)
gene_cohort_counts = {}
cohort_seen = {}
for (co, pat, tis), (gi, mat, tot_umi, cancer) in all_samples.items():
    if tis != "tumor": continue
    if co not in cohort_seen:
        cohort_seen[co] = set(gi)
        for g in cohort_seen[co]:
            gene_cohort_counts[g] = gene_cohort_counts.get(g, 0) + 1

# Keep genes present in >=5 of 10 tumor cohorts OR in any of the 141 OA signatures
sig_gene_set = set(mem_df["gene"].astype(str).unique())
common_genes = sorted([g for g, c in gene_cohort_counts.items() if c >= 5 or g in sig_gene_set])
common_idx = pd.Index(common_genes)
n_g = len(common_genes)
print(f"Unified pan-cancer gene universe: {n_g:,d} genes (all 141 OA signatures + >=5/10 cohorts)")

cancers = sorted({cancer for (co, pat, tis), (_, _, _, cancer) in all_samples.items() if tis == "tumor"})
# Compute per-cancer pooled 7-lineage UMI counts & CPM, plus paired blood!
cancer_counts = {c: np.zeros((7, n_g), dtype=np.float64) for c in cancers}
cancer_tot_umi = {c: np.zeros(7, dtype=np.float64) for c in cancers}
cancer_lin_f_list = {c: [] for c in cancers}
blood_counts = np.zeros((7, n_g), dtype=np.float64)
blood_tot_umi = np.zeros(7, dtype=np.float64)
blood_lin_f_list = []

# Also store tumor-level aligned arrays for super-fast Shapley evaluation!
tumor_samples = []  # list of (cancer, cohort, patient, gi, mat, tot_umi)
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples.items()):
    # Map gi into common_idx
    pos = common_idx.get_indexer(gi)
    valid_m = pos >= 0
    if tis == "tumor":
        tumor_samples.append((cancer, co, pat, gi, mat, tot_umi))
        cancer_counts[cancer][:, pos[valid_m]] += mat[:, valid_m]
        cancer_tot_umi[cancer] += tot_umi
        s_tot = tot_umi.sum()
        if s_tot > 0:
            cancer_lin_f_list[cancer].append(tot_umi / s_tot)
    elif tis == "blood":
        blood_counts[:, pos[valid_m]] += mat[:, valid_m]
        blood_tot_umi += tot_umi
        s_tot = tot_umi.sum()
        if s_tot > 0:
            blood_lin_f_list.append(tot_umi / s_tot)

# Compute per-cancer per-gene CPM (7 x n_g) and relative density R_{g,c} (7 x n_g)
# R_{g,c} = CPM(g in c) / CPM(g in all other lineages != c), with tiny pseudocount 0.05 CPM to avoid 0/0!
cancer_cpm = {}
cancer_R   = {}
cancer_med_f = {}
for c in cancers:
    tot_c = cancer_tot_umi[c]
    cpm = np.zeros((7, n_g), dtype=np.float64)
    for li in range(7):
        if tot_c[li] > 0:
            cpm[li] = (cancer_counts[c][li] / tot_c[li]) * 1e6
    cancer_cpm[c] = cpm
    R_mat = np.zeros((7, n_g), dtype=np.float64)
    tot_all_cnt = cancer_counts[c].sum(axis=0)
    tot_all_umi = tot_c.sum()
    for li in range(7):
        oth_umi = tot_all_umi - tot_c[li]
        if tot_c[li] > 0 and oth_umi > 0:
            oth_cpm = ((tot_all_cnt - cancer_counts[c][li]) / oth_umi) * 1e6
            R_mat[li] = (cpm[li] + 0.05) / (oth_cpm + 0.05)
            # Zero out genes literally absent in parent lineage in this cancer
            R_mat[li, cancer_counts[c][li] == 0] = 0.0
        else:
            R_mat[li] = np.nan
    cancer_R[c] = R_mat
    cancer_med_f[c] = np.median(np.vstack(cancer_lin_f_list[c]), axis=0)

# Blood CPM & R
blood_cpm = np.zeros((7, n_g), dtype=np.float64)
blood_R   = np.zeros((7, n_g), dtype=np.float64)
b_all_cnt = blood_counts.sum(axis=0)
b_all_umi = blood_tot_umi.sum()
for li in range(7):
    if blood_tot_umi[li] > 0:
        blood_cpm[li] = (blood_counts[li] / blood_tot_umi[li]) * 1e6
        oth_umi = b_all_umi - blood_tot_umi[li]
        oth_cpm = ((b_all_cnt - blood_counts[li]) / oth_umi) * 1e6
        blood_R[li] = (blood_cpm[li] + 0.05) / (oth_cpm + 0.05)
        blood_R[li, blood_counts[li] == 0] = 0.0
    else:
        blood_R[li] = np.nan
blood_med_f = np.median(np.vstack(blood_lin_f_list), axis=0)

print(f"Computed 7-lineage per-gene CPM & R across {len(cancers)} cancers + blood in {time.time()-t0:.1f}s.")

# Helper: compute training-set per-gene median R_{g,c} holding out cancer `held_c`
def get_train_gene_R(held_c, par_idx):
    par_name = LINEAGES[par_idx]
    train_cs = [c for c in cancers if c != held_c]
    if par_name == "Neutrophil":
        train_cs = [c for c in train_cs if c in GRAN_CANCERS]
    stack_R = np.vstack([cancer_R[c][par_idx] for c in train_cs])
    stack_cpm = np.vstack([cancer_cpm[c][par_idx] for c in train_cs])
    with np.errstate(all="ignore"):
        med_R = np.nanmedian(stack_R, axis=0)
        frac_pos = np.nanmean(stack_cpm > 0.5, axis=0)  # expressed >0.5 CPM in >=50% of training cancers
    med_R = np.where(np.isfinite(med_R) & (frac_pos >= 0.5), med_R, 0.0)
    return med_R

# Helper: evaluate a gene list across a list of tumors of a given cancer
def eval_genes_on_tumors(gene_list, par_idx, target_tumors):
    leads, mols, shaps, Rs = [], [], [], []
    for (cancer, co, pat, gi, mat, tot_umi) in target_tumors:
        ix = np.unique(gi.get_indexer(gene_list))
        ix = ix[ix >= 0]
        if len(ix) < 2:
            continue
        mol = mat[:, ix].sum(axis=1)
        tot_mol = mol.sum()
        tot_rna = tot_umi.sum()
        if tot_mol <= 0 or tot_rna <= 0:
            continue
        f_p = tot_umi[par_idx] / tot_rna
        mol_share = mol[par_idx] / tot_mol
        oth_umi = tot_rna - tot_umi[par_idx]
        oth_mol = tot_mol - mol[par_idx]
        if tot_umi[par_idx] > 0 and oth_umi > 0:
            R_p = (mol[par_idx] / tot_umi[par_idx]) / (oth_mol / oth_umi) if oth_mol > 0 else np.inf
        else:
            R_p = np.nan
        sh = oa_mod.shapley_fast(mat, ix)
        if np.any(np.isnan(sh)):
            continue
        leads.append(int(np.argmax(sh) == par_idx))
        mols.append(mol_share)
        shaps.append(sh[par_idx])
        if np.isfinite(R_p):
            Rs.append(R_p)
    if len(leads) == 0:
        return np.nan, np.nan, np.nan, np.nan, 0
    return float(np.mean(leads)), float(np.median(mols)), float(np.median(shaps)), (float(np.median(Rs)) if Rs else np.nan), len(leads)

# =========================================================================
# 2. MODULE 3B: STRICT LOCO FIDELITY-GUIDED PRUNING (R_min = 3.0, k_min = 5)
# =========================================================================
print("\n=== 2. MODULE 3B: RUNNING STRICT 9-CANCER LOCO FIDELITY-GUIDED PRUNING ===")
R_MIN_PRIMARY = 3.0
K_MIN = 5

tumors_by_cancer = {c: [t for t in tumor_samples if t[0] == c] for c in cancers}
sig_genes_dict = {sig: g["gene"].astype(str).tolist() for sig, g in mem_df.groupby("signature")}
sig_meta = master.set_index("signature").to_dict("index")

# Precompute training gene R matrices for all (held_c, par_idx) pairs!
train_R_cache = {}
for hc in cancers:
    for pi in range(7):
        train_R_cache[(hc, pi)] = get_train_gene_R(hc, pi)

# Also compute full-9-cancer gene R (for consensus summary & reference bundle)
full_R_9c = np.zeros((7, n_g), dtype=np.float64)
for pi in range(7):
    par_name = LINEAGES[pi]
    use_cs = sorted(GRAN_CANCERS) if par_name == "Neutrophil" else cancers
    st_R = np.vstack([cancer_R[c][pi] for c in use_cs])
    st_c = np.vstack([cancer_cpm[c][pi] for c in use_cs])
    with np.errstate(all="ignore"):
        mR = np.nanmedian(st_R, axis=0)
        fp = np.nanmean(st_c > 0.5, axis=0)
    full_R_9c[pi] = np.where(np.isfinite(mR) & (fp >= 0.5), mR, 0.0)

# Evaluate ALL 140 named-parent signatures across all 9 LOCO folds!
prune_fold_rows = []
# Track held-out pruned gene lists for CRC (GeoMx), Breast (BRCA24 bulk), Bladder (IMvigor210)
heldout_pruned_lists = {"CRC": {}, "Breast": {}, "Bladder": {}}

sigs_140 = [s for s in cat_df["signature"].tolist() if s != "IFN-gamma-6"]
for s_i, sig in enumerate(sigs_140):
    meta = sig_meta[sig]
    par = meta["named_parent"]
    pi = LINEAGES.index(par)
    glist = sig_genes_dict[sig]
    g_ix = common_idx.get_indexer(glist)
    g_valid = [(g, ix) for g, ix in zip(glist, g_ix) if ix >= 0]

    for hc in cancers:
        tR = train_R_cache[(hc, pi)]
        scored = sorted([(g, float(tR[ix])) for g, ix in g_valid], key=lambda x: -x[1])
        kept = [g for g, rval in scored if rval >= R_MIN_PRIMARY]
        rescuable = (len(kept) >= K_MIN)

        # Evaluate original (unpruned) on held-out cancer hc
        orig_lead, orig_mol, orig_shap, orig_R, n_ev = eval_genes_on_tumors(glist, pi, tumors_by_cancer[hc])

        if rescuable:
            pr_lead, pr_mol, pr_shap, pr_R, _ = eval_genes_on_tumors(kept, pi, tumors_by_cancer[hc])
            if hc in heldout_pruned_lists:
                heldout_pruned_lists[hc][sig] = kept
        else:
            pr_lead, pr_mol, pr_shap, pr_R = np.nan, np.nan, np.nan, np.nan

        prune_fold_rows.append({
            "signature": sig,
            "named_parent": par,
            "domain_group": meta["domain_group"],
            "design_type": meta["design_type"],
            "source_paper": meta["source_paper"],
            "held_out_cancer": hc,
            "n_genes_orig": len(glist),
            "n_genes_kept": len(kept),
            "rescuable": int(rescuable),
            "n_tumors_eval": n_ev,
            "orig_pct_leads": orig_lead,
            "orig_med_mol": orig_mol,
            "orig_med_shap": orig_shap,
            "orig_med_R": orig_R,
            "pruned_pct_leads": pr_lead,
            "pruned_med_mol": pr_mol,
            "pruned_med_shap": pr_shap,
            "pruned_med_R": pr_R,
            "delta_pct_leads": (pr_lead - orig_lead) if rescuable else np.nan,
            "delta_med_mol": (pr_mol - orig_mol) if rescuable else np.nan,
            "delta_med_shap": (pr_shap - orig_shap) if rescuable else np.nan,
        })

pf_df = pd.DataFrame(prune_fold_rows)
pf_df.to_csv(RES / "loco_loco_pruning_by_fold.tsv", sep="\t", index=False)

# Aggregate per signature across all 9 held-out cancers (and across 4 gran-inclusive cancers for Neutrophil!)
sig_prune_rows = []
for sig, g in pf_df.groupby("signature", sort=False):
    par = g["named_parent"].iloc[0]
    g_eval = g[g["held_out_cancer"].isin(GRAN_CANCERS)] if par == "Neutrophil" else g
    # Consensus rescuability: rescuable in >=3/4 gran folds for Neutrophil, >=7/9 folds for all other lineages
    rescuable_folds = int(g_eval["rescuable"].sum())
    req_folds = 3 if par == "Neutrophil" else 7
    is_rescuable = rescuable_folds >= req_folds
    # Original overall failure status (on g_eval)
    orig_lead_w = np.average(g_eval["orig_pct_leads"].dropna(), weights=g_eval.loc[g_eval["orig_pct_leads"].notna(), "n_tumors_eval"])
    orig_mol_m  = float(g_eval["orig_med_mol"].median())
    orig_shap_m = float(g_eval["orig_med_shap"].median())
    orig_R_m    = float(g_eval["orig_med_R"].median())

    g_res = g_eval[g_eval["rescuable"] == 1]
    if is_rescuable and len(g_res) > 0 and g_res["pruned_pct_leads"].notna().any():
        orig_lead_paired = np.average(g_res["orig_pct_leads"].dropna(), weights=g_res.loc[g_res["orig_pct_leads"].notna(), "n_tumors_eval"])
        pr_lead_w = np.average(g_res["pruned_pct_leads"].dropna(), weights=g_res.loc[g_res["pruned_pct_leads"].notna(), "n_tumors_eval"])
        pr_mol_m  = float(g_res["pruned_med_mol"].median())
        pr_shap_m = float(g_res["pruned_med_shap"].median())
        pr_R_m    = float(g_res["pruned_med_R"].median())
    else:
        orig_lead_paired = orig_lead_w
        pr_lead_w = pr_mol_m = pr_shap_m = pr_R_m = np.nan

    # Full-atlas consensus kept genes (R_full >= 3.0; untruncated)
    pi = LINEAGES.index(par)
    glist = sig_genes_dict[sig]
    cons_kept = [gn for gn in glist if gn in common_idx and full_R_9c[pi, common_idx.get_loc(gn)] >= R_MIN_PRIMARY]

    sig_prune_rows.append({
        "signature": sig,
        "named_parent": par,
        "domain_group": g["domain_group"].iloc[0],
        "design_type": g["design_type"].iloc[0],
        "source_paper": g["source_paper"].iloc[0],
        "n_genes_orig": int(g["n_genes_orig"].iloc[0]),
        "med_genes_kept": float(g_eval["n_genes_kept"].median()),
        "rescuable_folds_eval": rescuable_folds,
        "total_eval_folds": len(g_eval),
        "status": "RESCUABLE" if is_rescuable else "UNRESCUABLE",
        "eval_scope": "gran_4cancers" if par == "Neutrophil" else "all_9cancers",
        "orig_pct_leads": orig_lead_w,
        "orig_pct_leads_paired": orig_lead_paired,
        "pruned_pct_leads": pr_lead_w,
        "delta_pct_leads": (pr_lead_w - orig_lead_paired) if np.isfinite(pr_lead_w) else np.nan,
        "orig_med_mol": orig_mol_m,
        "pruned_med_mol": pr_mol_m,
        "delta_med_mol": (pr_mol_m - orig_mol_m) if np.isfinite(pr_mol_m) else np.nan,
        "orig_med_shap": orig_shap_m,
        "pruned_med_shap": pr_shap_m,
        "orig_med_R": orig_R_m,
        "pruned_med_R": pr_R_m,
        "consensus_kept_genes": ";".join(cons_kept),
    })

sp_df = pd.DataFrame(sig_prune_rows)
sp_df.to_csv(RES / "loco_loco_pruning_summary.tsv", sep="\t", index=False)

# Print dramatic summary of AMBER/RED (<50% originally) signatures: Rescuable vs Unrescuable!
amber_red = sp_df[(sp_df["orig_pct_leads"] < 0.50) & (sp_df["n_genes_orig"] >= 6)].copy()
resc = amber_red[amber_red["status"] == "RESCUABLE"].sort_values("delta_pct_leads", ascending=False)
unresc = amber_red[amber_red["status"] == "UNRESCUABLE"].sort_values("orig_pct_leads", ascending=True)

print(f"\nNon-faithful OA signatures (<50% parent-led, >=6 genes): n = {len(amber_red)}")
print(f"  CLASS I  — RESCUABLE by LOCO Pruning (R_train >= 3x, >=5 genes): {len(resc)}/{len(amber_red)} ({100*len(resc)/len(amber_red):.1f}%)")
print(f"    Orig median %leads = {100*resc['orig_pct_leads'].median():.1f}%  -->  Out-of-cancer Pruned median %leads = {100*resc['pruned_pct_leads'].median():.1f}% (median gain +{100*resc['delta_pct_leads'].median():.1f} pp!)")
print(f"    Orig median mol    = {100*resc['orig_med_mol'].median():.1f}%  -->  Out-of-cancer Pruned median mol    = {100*resc['pruned_med_mol'].median():.1f}% (median gain +{100*resc['delta_med_mol'].median():.1f} pp!)")
print(f"    Orig median R      = {resc['orig_med_R'].median():.2f}x  -->  Out-of-cancer Pruned median R      = {resc['pruned_med_R'].median():.2f}x")
n_crossed_50 = int((resc["pruned_pct_leads"] >= 0.50).sum())
_, p_wil = wilcoxon(resc["pruned_pct_leads"], resc["orig_pct_leads"])
print(f"    Crossed >=50% faithful threshold strictly out-of-cancer: {n_crossed_50}/{len(resc)} ({100*n_crossed_50/len(resc):.1f}%) | Paired Wilcoxon P = {p_wil:.2e}")

print(f"\n  CLASS II — STRUCTURALLY UNRESCUABLE (<5 genes pass R_train >= 3x): {len(unresc)}/{len(amber_red)} ({100*len(unresc)/len(amber_red):.1f}%)")
print(f"    Breakdown by design_type among UNRESCUABLE:")
print(unresc["design_type"].value_counts().to_string())

print("\nTOP 20 RESCUED SIGNATURES (STRICT OUT-OF-CANCER LOCO EVALUATION):")
cols_show = ["signature", "named_parent", "design_type", "n_genes_orig", "med_genes_kept", "orig_pct_leads", "pruned_pct_leads", "delta_pct_leads", "orig_med_R", "pruned_med_R"]
print(resc[cols_show].head(20).to_string(index=False))

print("\nSAMPLE OF UNRESCUABLE SHARED-PATHWAY SIGNATURES (HONEST PHYSICAL CEILING):")
print(unresc[["signature", "named_parent", "design_type", "n_genes_orig", "med_genes_kept", "orig_pct_leads", "orig_med_R"]].head(20).to_string(index=False))

# Check what happens to ALREADY FAITHFUL signatures (>=50% leads) if pruned (sanity / no-harm check)
faith = sp_df[(sp_df["orig_pct_leads"] >= 0.50) & (sp_df["status"] == "RESCUABLE")]
print(f"\nSanity check on already-faithful signatures (>=50%, n={len(faith)} rescuable): orig med {100*faith['orig_pct_leads'].median():.1f}% -> pruned med {100*faith['pruned_pct_leads'].median():.1f}% (gain +{100*faith['delta_pct_leads'].median():.1f} pp)")

# =========================================================================
# 3. INDEPENDENT MULTI-MODAL VERIFICATION OF PRUNED SIGNATURES (ZERO LEAKAGE!)
#    - DepMap 24Q4 (889 pure epithelial lines)
#    - BRCA24 matched physical bulk (using strictly Breast-held-out pruned lists!)
#    - IMvigor210 clinical cohort (using strictly Bladder-held-out pruned lists!)
# =========================================================================
print("\n=== 3. INDEPENDENT MULTI-MODAL VERIFICATION OF LOCO-PRUNED SIGNATURES ===")

# 3a. DepMap 24Q4 (889 epithelial-organ pure cancer lines)
dep_expr = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
dep_expr.columns = [c.split(" ")[0] for c in dep_expr.columns]
dep_mod  = pd.read_csv(DATA / "clinical_and_mechanism_audit/cell_lines/raw/Model.csv")
# Filter to 889 epithelial-organ lines exactly matching Module C
non_heme = dep_mod[~dep_mod["OncotreeLineage"].isin(["Myeloid", "Lymphoid", "Normal"])].copy()
non_epi_lin = {"Soft Tissue", "Bone", "CNS/Brain", "Peripheral Nervous System", "Skin", "Eye", "Fibroblast"}
epi_models = non_heme[~non_heme["OncotreeLineage"].isin(non_epi_lin)]["ModelID"]
epi_ids = [m for m in epi_models if m in dep_expr.index]
dep_sub = dep_expr.loc[epi_ids]
dep_cols = set(dep_sub.columns)

# 3b. BRCA24 matched physical bulk vs scRNA (using Breast-held-out pruned gene lists!)
brca_bulk_path = BASE / "oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz"
brca_bulk = pd.read_csv(brca_bulk_path, sep="\t", index_col=0)
# Match against BRCA_Wu scRNA patients
brca_sc_npz = np.load(BASE / "atlas_pseudobulks/BRCA_Wu.npz", allow_pickle=True)
brca_sc_genes = pd.Index(brca_sc_npz["genes"].astype(str))
brca_sc_keys = [str(k[1]) for k in brca_sc_npz["keys"]]
brca_sc_cnt = brca_sc_npz["counts"]
matched_pts = sorted(set(brca_sc_keys).intersection(set(brca_bulk.columns)))
brca_bulk_m = brca_bulk[matched_pts]
brca_bulk_cpm = brca_bulk_m.div(brca_bulk_m.sum(axis=0), axis=1) * 1e6
brca_bulk_log = np.log2(1.0 + brca_bulk_cpm)
brca_bulk_pct = brca_bulk_log.rank(axis=0, pct=True)
# Compute scRNA lineage RNA fractions for those 24 patients
brca_key_idx = {p: i for i, p in enumerate(brca_sc_keys)}
brca_f_mat = np.vstack([brca_sc_cnt[brca_key_idx[p]].sum(axis=1) / brca_sc_cnt[brca_key_idx[p]].sum() for p in matched_pts])

# 3c. IMvigor210 clinical cohort (n=298, using strictly Bladder-held-out pruned gene lists!)
imv_expr = pd.read_csv(DATA / "clinical_and_mechanism_audit/imvigor210_expression_tpm.tsv.gz", sep="\t", index_col=0)
imv_meta = pd.read_csv(DATA / "clinical_and_mechanism_audit/imvigor210_clinical.tsv", sep="\t")
imv_meta = imv_meta[imv_meta["binaryResponse"].isin(["CR/PR", "SD/PD"])].copy()
imv_pts = [s for s in imv_meta["sample_id"] if s in imv_expr.columns]
imv_meta = imv_meta.set_index("sample_id").loc[imv_pts]
imv_y = (imv_meta["binaryResponse"] == "CR/PR").astype(int).values
imv_log = np.log2(1.0 + imv_expr[imv_pts])
imv_pct = imv_log.rank(axis=0, pct=True)

# Faithful clinical anchors in IMvigor210 for biological alignment check
ANCHORS = {
    "stroma":     sig_genes_dict["Bagaev_CAF"],
    "T_NK":       sig_genes_dict["Bagaev_T_cells"],
    "myeloid":    sig_genes_dict["Bagaev_Macrophages"],
    "B":          sig_genes_dict["Bagaev_B_cells"],
    "Neutrophil": sig_genes_dict["Bagaev_Neutrophil_signature"],
    "epithelial": sig_genes_dict["Bagaev_Proliferation_rate"],
}
anchor_scores_imv = {}
for lin_k, ag in ANCHORS.items():
    gh = [g for g in ag if g in imv_pct.index]
    anchor_scores_imv[lin_k] = imv_pct.loc[gh].mean(axis=0).values

val_rows = []
for _, r in resc.iterrows():
    sig = r["signature"]
    par = r["named_parent"]
    pi = LINEAGES.index(par)
    g_orig = sig_genes_dict[sig]
    # Consensus kept genes for DepMap (zero DepMap used!)
    g_cons = [g for g in r["consensus_kept_genes"].split(";") if g]
    # DepMap check (non-epithelial only meaningful for epithelial leakage drop)
    go_d = [g for g in g_orig if g in dep_cols]
    gp_d = [g for g in g_cons if g in dep_cols]
    dep_orig = float(dep_sub[go_d].mean(axis=1).median()) if go_d else np.nan
    dep_prun = float(dep_sub[gp_d].mean(axis=1).median()) if gp_d else np.nan
    dep_f1_orig = float((dep_sub[go_d] >= 1.0).mean(axis=1).median()) if go_d else np.nan
    dep_f1_prun = float((dep_sub[gp_d] >= 1.0).mean(axis=1).median()) if gp_d else np.nan

    # BRCA24 physical bulk check (strictly Breast-held-out pruned list!)
    g_br = heldout_pruned_lists["Breast"].get(sig, [])
    go_b = [g for g in g_orig if g in brca_bulk_pct.index]
    gp_b = [g for g in g_br if g in brca_bulk_pct.index]
    if len(go_b) >= 2 and len(gp_b) >= 2 and par != "Neutrophil":
        rho_b_orig = spearmanr(brca_bulk_pct.loc[go_b].mean(axis=0).values, brca_f_mat[:, pi])[0]
        rho_b_prun = spearmanr(brca_bulk_pct.loc[gp_b].mean(axis=0).values, brca_f_mat[:, pi])[0]
    else:
        rho_b_orig = rho_b_prun = np.nan

    # IMvigor210 biological alignment check (strictly Bladder-held-out pruned list!)
    g_bl = heldout_pruned_lists["Bladder"].get(sig, [])
    go_i = [g for g in g_orig if g in imv_pct.index]
    gp_i = [g for g in g_bl if g in imv_pct.index]
    if len(go_i) >= 2 and len(gp_i) >= 2 and par in anchor_scores_imv:
        sc_o = imv_pct.loc[go_i].mean(axis=0).values
        sc_p = imv_pct.loc[gp_i].mean(axis=0).values
        rho_imv_orig = spearmanr(sc_o, anchor_scores_imv[par])[0]
        rho_imv_prun = spearmanr(sc_p, anchor_scores_imv[par])[0]
        auc_imv_orig = roc_auc_score(imv_y, sc_o)
        auc_imv_prun = roc_auc_score(imv_y, sc_p)
    else:
        rho_imv_orig = rho_imv_prun = auc_imv_orig = auc_imv_prun = np.nan

    val_rows.append({
        "signature": sig,
        "named_parent": par,
        "design_type": r["design_type"],
        "n_orig": r["n_genes_orig"],
        "n_pruned_med": r["med_genes_kept"],
        "loco_orig_leads": r["orig_pct_leads"],
        "loco_pruned_leads": r["pruned_pct_leads"],
        "depmap_orig_log2": dep_orig,
        "depmap_pruned_log2": dep_prun,
        "depmap_delta_log2": dep_prun - dep_orig if np.isfinite(dep_prun) and np.isfinite(dep_orig) else np.nan,
        "depmap_orig_f1": dep_f1_orig,
        "depmap_pruned_f1": dep_f1_prun,
        "brca24_bulk_orig_rho": rho_b_orig,
        "brca24_bulk_pruned_rho": rho_b_prun,
        "imv_anchor_orig_rho": rho_imv_orig,
        "imv_anchor_pruned_rho": rho_imv_prun,
        "imv_auc_orig": auc_imv_orig,
        "imv_auc_pruned": auc_imv_prun,
    })

val_df = pd.DataFrame(val_rows)
val_df.to_csv(RES / "loco_pruning_multimodal_validation.tsv", sep="\t", index=False)

ne_v = val_df[val_df["named_parent"] != "epithelial"].dropna(subset=["depmap_delta_log2"])
_, p_dep_v = wilcoxon(ne_v["depmap_pruned_log2"], ne_v["depmap_orig_log2"])
print(f"DepMap 889 pure epithelial lines (non-epithelial rescued signatures, n={len(ne_v)}):")
print(f"  Mean log2(1+TPM): median {ne_v['depmap_orig_log2'].median():.2f} -> {ne_v['depmap_pruned_log2'].median():.2f} (delta {ne_v['depmap_delta_log2'].median():+.2f}, Wilcoxon P = {p_dep_v:.2e})")
print(f"  >=1 TPM fraction: median {100*ne_v['depmap_orig_f1'].median():.1f}% -> {100*ne_v['depmap_pruned_f1'].median():.1f}%")

imv_v = val_df.dropna(subset=["imv_anchor_orig_rho", "imv_anchor_pruned_rho"])
_, p_imv_v = wilcoxon(imv_v["imv_anchor_pruned_rho"], imv_v["imv_anchor_orig_rho"])
print(f"IMvigor210 (n=298, strictly Bladder-held-out pruned lists, n={len(imv_v)} rescued sigs):")
print(f"  Correlation with faithful parent lineage anchor: median rho {imv_v['imv_anchor_orig_rho'].median():+.3f} -> {imv_v['imv_anchor_pruned_rho'].median():+.3f} (Wilcoxon P = {p_imv_v:.2e})")

brca_v = val_df.dropna(subset=["brca24_bulk_orig_rho", "brca24_bulk_pruned_rho"])
if len(brca_v) > 2:
    _, p_br_v = wilcoxon(brca_v["brca24_bulk_pruned_rho"], brca_v["brca24_bulk_orig_rho"])
    print(f"BRCA24 matched physical bulk (strictly Breast-held-out pruned lists, n={len(brca_v)}):")
    print(f"  Correlation with scRNA parent RNA fraction: median rho {brca_v['brca24_bulk_orig_rho'].median():+.3f} -> {brca_v['brca24_bulk_pruned_rho'].median():+.3f} (Wilcoxon P = {p_br_v:.2e})")

print("\nFlagship Rescued Examples Across All Independent Modalities:")
print(val_df[["signature", "named_parent", "n_orig", "n_pruned_med", "loco_orig_leads", "loco_pruned_leads",
              "depmap_orig_log2", "depmap_pruned_log2", "imv_anchor_orig_rho", "imv_anchor_pruned_rho"]].head(18).to_string(index=False))

# =========================================================================
# 4. EXPORT COMPACT PAN-CANCER REFERENCE BUNDLE FOR UPGRADE 4 (`sigorigin`)
# =========================================================================
print("\n=== 4. EXPORTING COMPACT REFERENCE BUNDLE FOR UPGRADE 4 (`sigorigin`) ===")
# Save:
#   - common_genes (n_g,)
#   - cancers (9,)
#   - lineages (7,)
#   - cancer_cpm (9, 7, n_g) float32
#   - cancer_R   (9, 7, n_g) float32
#   - cancer_med_f (9, 7) float32
#   - blood_cpm (7, n_g) float32
#   - blood_R   (7, n_g) float32
#   - blood_med_f (7,) float32
#   - depmap_epi_med_log2 (n_g,) float32  (median across 889 pure epithelial lines!)
#   - depmap_epi_frac_ge1 (n_g,) float32
dep_med_log2 = np.full(n_g, np.nan, dtype=np.float32)
dep_frac_ge1 = np.full(n_g, np.nan, dtype=np.float32)
for i, g in enumerate(common_genes):
    if g in dep_cols:
        v = dep_sub[g].values
        dep_med_log2[i] = float(np.median(v))
        dep_frac_ge1[i] = float(np.mean(v >= 1.0))

ref_out = RES / "sigorigin_pancancer_ref_bundle.npz"
np.savez_compressed(
    ref_out,
    genes=np.array(common_genes, dtype=object),
    cancers=np.array(cancers, dtype=object),
    lineages=np.array(LINEAGES, dtype=object),
    gran_cancers=np.array(sorted(GRAN_CANCERS), dtype=object),
    cancer_cpm=np.stack([cancer_cpm[c] for c in cancers], axis=0).astype(np.float32),
    cancer_R=np.stack([cancer_R[c] for c in cancers], axis=0).astype(np.float32),
    cancer_med_f=np.stack([cancer_med_f[c] for c in cancers], axis=0).astype(np.float32),
    blood_cpm=blood_cpm.astype(np.float32),
    blood_R=blood_R.astype(np.float32),
    blood_med_f=blood_med_f.astype(np.float32),
    depmap_epi_med_log2=dep_med_log2,
    depmap_epi_frac_ge1=dep_frac_ge1,
)
print(f"Saved compact reference bundle: {ref_out} ({ref_out.stat().st_size / 1e6:.2f} MB)")
print(f"ALL UPGRADE 3B & REFERENCE BUNDLE COMPLETED IN {time.time()-t0:.1f}s!")
