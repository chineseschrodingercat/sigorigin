"""Step 2b + Step 3b:
1. Package SingleR-annotated Bladder (8) & PDAC (16) into standard 7-lineage .npz pseudobulks
   (preserving original 2-marker pseudobulks intact for Other-undetermined sensitivity bounds!).
2. Rebuild the 9-cancer (145 solid tumors + 16 paired blood = 161 specimens) x 141-signature
   patient-level Shapley + Eq. (1) audit table under SingleR PDAC/Bladder, and compare directly
   against original 2-marker gating + Other-undetermined bounds + primary-only (n=112) & external-only (n=139).
3. Evaluate all 20 controlled paired R1-M2 signatures (Within-only vs Cross-filtered, k=20) on the
   8 independent held-out cancers for BOTH bulk lineage provenance AND within-parent state preservation!
"""
import importlib.util
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, wilcoxon, mannwhitneyu

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
PAN  = DATA / "pan_literature_audit"
RES  = PAN / "results"
OUT  = ROOT / "temp" / "rev2_20261211"
SR_DIR = OUT / "singler_pseudobulks"
OUT.mkdir(parents=True, exist_ok=True)

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_oa = importlib.util.spec_from_file_location("oa_audit", ROOT / "source code/pan_literature_audit/03_build_oa_compendium_and_audit.py")
oa_mod = importlib.util.module_from_spec(spec_oa)
spec_oa.loader.exec_module(oa_mod)

LINEAGES = oa_mod.LINEAGES
GRAN_CANCERS = {"CRC", "NSCLC", "PDAC", "HNSCC"}

# ---------------------------------------------------------------------
# 1. Convert SingleR Bladder & PDAC TSV.gz -> standard .npz pseudobulks
# ---------------------------------------------------------------------
def tsv_to_npz(tsv_path, cohort_name, out_npz):
    df = pd.read_csv(tsv_path, sep="\t", index_col=0)
    genes = df.index.astype(str).to_numpy()
    pats = sorted(set(c.split("__")[0] for c in df.columns))
    keys, mats = [], []
    for p in pats:
        m7 = np.zeros((7, len(genes)), dtype=np.float64)
        for li, ln in enumerate(LINEAGES):
            col = f"{p}__{ln}"
            if col in df.columns:
                m7[li] = df[col].to_numpy(dtype=np.float64)
        keys.append((cohort_name, str(p), "tumor"))
        mats.append(m7)
    arr = np.stack(mats, axis=0)
    np.savez_compressed(out_npz, genes=genes, keys=np.array(keys, dtype=object), counts=arr, lineages=np.array(LINEAGES))
    tot = arr.sum(axis=2)
    frac = tot / np.maximum(tot.sum(axis=1, keepdims=True), 1.0)
    med = {LINEAGES[i]: round(float(np.median(frac[:, i])) * 100, 2) for i in range(7)}
    print(f"[SAVED NPZ] {out_npz.name}: n={len(pats)}, G={len(genes)} | median RNA%={med}", flush=True)
    return genes, keys, arr

tsv_to_npz(SR_DIR / "Bladder_Tran_SingleR_7lin.tsv.gz", "Bladder", SR_DIR / "Bladder_Tran_SingleR.npz")
tsv_to_npz(SR_DIR / "PDAC_Steele_SingleR_7lin.tsv.gz", "PDAC_Steele", SR_DIR / "PDAC_Steele_SingleR.npz")

# Load original 161 specimens and replace ONLY Bladder (8) & PDAC_Steele (16) with SingleR versions
all_samples_orig = oa_mod.load_all_cohorts()
all_samples_sr = dict(all_samples_orig)

for npz_p, canc in [(SR_DIR / "Bladder_Tran_SingleR.npz", "Bladder"),
                    (SR_DIR / "PDAC_Steele_SingleR.npz", "PDAC")]:
    d = np.load(npz_p, allow_pickle=True)
    gi = pd.Index(d["genes"].astype(str))
    ks = d["keys"]
    arr = d["counts"]
    for i in range(len(ks)):
        co, pat, tis = str(ks[i][0]), str(ks[i][1]), str(ks[i][2])
        mat = arr[i]
        all_samples_sr[(co, pat, tis)] = (gi, mat, mat.sum(axis=1), canc)

# Verify exact 7-lineage medians across all 10 cohorts under SingleR PDAC/Bladder
print("\n=== UPDATED 9-CANCER MEDIAN RNA% (SingleR PDAC & Bladder) ===", flush=True)
frac_rows = []
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples_sr.items()):
    if tis != "tumor":
        continue
    f = tot_umi / max(tot_umi.sum(), 1.0)
    frac_rows.append(dict(cancer=cancer, cohort=co, patient=pat, **{LINEAGES[i]: f[i] * 100 for i in range(7)}))
frac_df = pd.DataFrame(frac_rows)
print(frac_df.groupby(["cancer", "cohort"])[LINEAGES].median().round(2).to_string(), flush=True)
frac_df.to_csv(OUT / "rev2_9cancers_lineage_fractions_singler.tsv", sep="\t", index=False)

# ---------------------------------------------------------------------
# 2. Rebuild full 161 specimens x 141 signatures patient-level Shapley & Eq. (1) table
#    (Fast: only recompute Bladder & PDAC_Steele rows and splice into unchanged 7 cancers + blood!)
# ---------------------------------------------------------------------
print("\n=== REBUILDING 161-SPECIMEN x 141-SIGNATURE AUDIT TABLE (SingleR PDAC/Bladder) ===", flush=True)
orig_pat_df = pd.read_csv(RES / "pan_literature_9cancers_patients.tsv.gz", sep="\t")
cat_df = pd.read_csv(RES / "oa_compendium_catalog.tsv", sep="\t")
mem_df = pd.read_csv(RES / "oa_compendium_membership.tsv", sep="\t")
sig_genes_map = {s: g["gene"].astype(str).tolist() for s, g in mem_df.groupby("signature")}
cat_meta = cat_df.set_index("signature").to_dict("index")

keep_unchanged = orig_pat_df[~orig_pat_df["cancer"].isin(["PDAC", "Bladder"])].copy()
new_pb_rows = []
for (co, pat, tis), (gi, mat, tot_umi, cancer) in sorted(all_samples_sr.items()):
    if cancer not in ("PDAC", "Bladder") or tis != "tumor":
        continue
    tot_all = float(tot_umi.sum())
    if tot_all <= 0:
        continue
    for sig, glist in sig_genes_map.items():
        cm = cat_meta[sig]
        par = cm["named_parent"]
        pi = LINEAGES.index(par)
        ix = np.unique(gi.get_indexer(glist))
        ix = ix[ix >= 0]
        if len(ix) < 2:
            continue
        mol = mat[:, ix].sum(axis=1)
        tot_mol = float(mol.sum())
        if tot_mol <= 0:
            continue
        sh = oa_mod.shapley_fast(mat, ix)
        if not np.all(np.isfinite(sh)):
            continue
        f_p = float(tot_umi[pi] / tot_all)
        oth_f = 1.0 - f_p
        mol_sh = float(mol[pi] / tot_mol)
        if f_p > 0 and oth_f > 0:
            par_d = float(mol[pi] / tot_umi[pi])
            oth_d = float((tot_mol - mol[pi]) / (tot_all - tot_umi[pi]))
            R_p = (par_d / oth_d) if oth_d > 0 else np.inf
            om = (f_p * R_p) / oth_f if np.isfinite(R_p) else np.inf
        else:
            R_p, om = np.nan, np.nan
        lead_i = int(np.argmax(sh))
        row = dict(
            signature=sig, named_parent=par, domain_group=cm["domain_group"],
            design_type=cm["design_type"], source_paper=cm["source_paper"],
            cancer=cancer, cohort=co, patient=pat, tissue=tis,
            n_genes_avail=int(len(ix)),
            parent_rna_fraction=f_p, parent_rel_density=R_p,
            parent_omega=om, parent_mol_share=mol_sh,
            parent_score_share=float(sh[pi]),
            parent_leads=bool(lead_i == pi),
            leading_lineage=LINEAGES[lead_i],
            epi_leads=bool(lead_i == LINEAGES.index("epithelial")),
            epi_mol_share=float(mol[LINEAGES.index("epithelial")] / tot_mol),
            epi_score_share=float(sh[LINEAGES.index("epithelial")]),
        )
        for li, ln in enumerate(LINEAGES):
            row[f"sh_{ln}"] = float(sh[li])
            row[f"mol_{ln}"] = float(mol[li] / tot_mol)
        new_pb_rows.append(row)

new_pb_df = pd.DataFrame(new_pb_rows)
# Align columns strictly to orig_pat_df
for c in orig_pat_df.columns:
    if c not in new_pb_df.columns:
        new_pb_df[c] = np.nan
new_pb_df = new_pb_df[orig_pat_df.columns]
pat_df_sr = pd.concat([keep_unchanged, new_pb_df], ignore_index=True)
pat_df_sr.to_csv(OUT / "rev2_pan_literature_9cancers_patients_singler.tsv.gz", sep="\t", index=False, compression="gzip")

# Summary check: Identity vs Shared-pathway under SingleR PDAC/Bladder (all 145, primary-only 112, external 139)
tum_sr = pat_df_sr[(pat_df_sr["tissue"] == "tumor") & (pat_df_sr["signature"] != "IFN-gamma-6")].copy()
# Respect granulocyte-inclusive denominator for Neutrophil signatures (matching paper!)
elig = ~((tum_sr["named_parent"] == "Neutrophil") & (~tum_sr["cancer"].isin(GRAN_CANCERS)))
tum_el = tum_sr[elig].copy()

for lbl, sub in [
    ("All 145 tumors (140 sigs, SingleR PDAC/Bladder)", tum_el),
    ("Primary-only 112 tumors (excl Ovarian 11 & Melanoma 22)", tum_el[~tum_el["cancer"].isin(["Ovarian", "Melanoma"])]),
    ("External-only 138 single-lineage sigs (24 published studies)", tum_el[~tum_el["source_paper"].str.startswith("Curated")]),
]:
    by_s = sub.groupby(["signature", "design_type"]).agg(
        pct_leads=("parent_leads", "mean"),
        med_R=("parent_rel_density", "median"),
        med_mol=("parent_mol_share", "median"),
    ).reset_index()
    id_s = by_s[by_s["design_type"] == "Lineage_identity"]
    sh_s = by_s[by_s["design_type"] == "Within_lineage_shared_pathway"]
    p_mw = mannwhitneyu(id_s["pct_leads"], sh_s["pct_leads"]).pvalue
    print(f"  [{lbl}]:", flush=True)
    print(f"    Identity (n={len(id_s)}): med leads={id_s['pct_leads'].median()*100:.1f}%, med R={id_s['med_R'].median():.1f}x | Shared (n={len(sh_s)}): med leads={sh_s['pct_leads'].median()*100:.1f}%, med R={sh_s['med_R'].median():.2f}x | MW P={p_mw:.2e}", flush=True)

# Check Other-leading counts in PDAC & Bladder before vs after SingleR!
for tag, df_chk in [("Orig 2-marker", orig_pat_df), ("SingleR BP+HPCA", pat_df_sr)]:
    sub_pb = df_chk[(df_chk["tissue"] == "tumor") & (df_chk["signature"] != "IFN-gamma-6") & (df_chk["cancer"].isin(["PDAC", "Bladder"]))]
    for cc in ["PDAC", "Bladder"]:
        sc = sub_pb[sub_pb["cancer"] == cc]
        n_oth = int((sc["leading_lineage"] == "other").sum())
        n_faith = int((sc.groupby("signature")["parent_leads"].mean() >= 0.5).sum())
        print(f"  [{tag:15s} | {cc:7s}]: other leads={n_oth:4d}/{len(sc)} ({100*n_oth/len(sc):5.1f}%) | faithful sigs (>=50% leads)={n_faith}/140", flush=True)

# ---------------------------------------------------------------------
# 3. STEP 3b (R1-M2): Evaluate ALL 20 Controlled Paired Derivations on 8 HELD-OUT Cancers!
#    Checks BOTH (a) held-out bulk lineage provenance (% parent leads Shapley & Eq. 1 share)
#    AND (b) held-out within-parent target state preservation (raw & anchor-controlled Spearman rho
#    against DISJOINT independent reference state genes excluding ANY gene in either derived list!)
# ---------------------------------------------------------------------
print("\n=== STEP 3b (R1-M2): HELD-OUT 8-CANCER EVALUATION OF 20 CONTROLLED PAIRED DERIVATIONS ===", flush=True)
pairs_df = pd.read_csv(OUT / "r1m2_derived_paired_signatures.tsv", sep="\t")
ANCHOR_MAP = {
    "T_NK": sig_genes_map["Bagaev_T_cells"],
    "myeloid": sig_genes_map["Bagaev_Macrophages"],
    "stroma": sig_genes_map["Bagaev_CAF"],
    "B": sig_genes_map["Bagaev_B_cells"],
    "Neutrophil": sig_genes_map["Bagaev_Neutrophil_signature"],
}

# Precompute per-cancer tumors and per-tumor within-parent midrank percentile vectors on SingleR atlas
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

def partial_sp(x, y, z):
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

def eval_list_heldout(glist, ref_disjoint, par, disc_cancer):
    pi = LINEAGES.index(par)
    anch_g = ANCHOR_MAP[par]
    held_cancers = [c for c in sorted(tum_by_cancer) if c != disc_cancer and (par != "Neutrophil" or c in GRAN_CANCERS)]

    leads_all, mols_all, R_all = [], [], []
    per_c_leads, per_c_rho, per_c_prho = [], [], []
    for hc in held_cancers:
        c_leads = []
        for co, pat, gi, mat, tot_umi in tum_by_cancer[hc]:
            ix = np.unique(gi.get_indexer(glist)); ix = ix[ix >= 0]
            if len(ix) < 2:
                continue
            mol = mat[:, ix].sum(axis=1)
            tm = float(mol.sum()); tu = float(tot_umi.sum())
            if tm <= 0 or tu <= 0:
                continue
            sh = oa_mod.shapley_fast(mat, ix)
            if not np.all(np.isfinite(sh)):
                continue
            ld = 1.0 if int(np.argmax(sh)) == pi else 0.0
            leads_all.append(ld); c_leads.append(ld)
            mols_all.append(float(mol[pi] / tm))
            if tot_umi[pi] > 0 and (tu - tot_umi[pi]) > 0:
                od = (tm - mol[pi]) / (tu - tot_umi[pi])
                R_all.append((mol[pi] / tot_umi[pi]) / od if od > 0 else np.inf)
        if c_leads:
            per_c_leads.append(float(np.mean(c_leads)))

        # Within-parent state preservation against DISJOINT reference state score!
        s_sig, s_ref, s_anc = [], [], []
        for co, pat, gi, tot_umi, r_by_l in parent_ranks[hc]:
            if pi not in r_by_l:
                continue
            rp = r_by_l[pi]
            def sc_mean(gl):
                ix = np.unique(gi.get_indexer(gl)); ix = ix[ix >= 0]
                return float(rp[ix].mean()) if len(ix) >= 2 else np.nan
            s_sig.append(sc_mean(glist))
            s_ref.append(sc_mean(ref_disjoint))
            s_anc.append(sc_mean(anch_g))
        s_sig, s_ref, s_anc = map(np.array, (s_sig, s_ref, s_anc))
        m2 = np.isfinite(s_sig) & np.isfinite(s_ref)
        if m2.sum() >= 5 and np.std(s_sig[m2]) > 1e-12 and np.std(s_ref[m2]) > 1e-12:
            per_c_rho.append(float(spearmanr(s_sig[m2], s_ref[m2]).statistic))
            prv = partial_sp(s_sig, s_ref, s_anc)
            if np.isfinite(prv):
                per_c_prho.append(prv)

    return dict(
        n_held_cancers=len(held_cancers),
        n_held_tumors=len(leads_all),
        pct_leads=100.0 * float(np.mean(leads_all)) if leads_all else np.nan,
        med_cancer_leads=100.0 * float(np.median(per_c_leads)) if per_c_leads else np.nan,
        med_mol_share=100.0 * float(np.median(mols_all)) if mols_all else np.nan,
        med_R=float(np.nanmedian(R_all)) if R_all else np.nan,
        med_state_rho=float(np.nanmedian(per_c_rho)) if per_c_rho else np.nan,
        med_state_prho_ctrl_anchor=float(np.nanmedian(per_c_prho)) if per_c_prho else np.nan,
    )

eval_rows = []
for _, r in pairs_df.iterrows():
    w_g = [g for g in str(r["within_genes"]).split(";") if g]
    c_g = [g for g in str(r["cross_genes"]).split(";") if g]
    top100 = [g for g in str(r["ref_state_top100"]).split(";") if g]
    # Strictly DISJOINT reference target-state genes (exclude ALL genes in EITHER within or cross!)
    excl_set = set(w_g) | set(c_g)
    ref_disj = [g for g in top100 if g not in excl_set][:40]

    ew = eval_list_heldout(w_g, ref_disj, r["parent_lineage"], r["discovery_cancer"])
    ec = eval_list_heldout(c_g, ref_disj, r["parent_lineage"], r["discovery_cancer"])
    row = dict(
        discovery_cohort=r["discovery_cohort"], discovery_cancer=r["discovery_cancer"],
        parent_lineage=r["parent_lineage"], state_name=r["state_name"],
        state_class=r["state_class"], state_definition=r["state_definition"],
        k_within=r["k_within"], k_cross=r["k_cross"], n_ref_disjoint=len(ref_disj),
        jaccard_w_vs_c=r["jaccard_within_vs_cross"],
        held_leads_within=ew["pct_leads"], held_leads_cross=ec["pct_leads"],
        delta_leads_pp=ec["pct_leads"] - ew["pct_leads"],
        held_mol_within=ew["med_mol_share"], held_mol_cross=ec["med_mol_share"],
        delta_mol_pp=ec["med_mol_share"] - ew["med_mol_share"],
        held_R_within=ew["med_R"], held_R_cross=ec["med_R"],
        held_state_rho_within=ew["med_state_rho"], held_state_rho_cross=ec["med_state_rho"],
        delta_state_rho=ec["med_state_rho"] - ew["med_state_rho"],
        held_state_prho_within=ew["med_state_prho_ctrl_anchor"], held_state_prho_cross=ec["med_state_prho_ctrl_anchor"],
        delta_state_prho=ec["med_state_prho_ctrl_anchor"] - ew["med_state_prho_ctrl_anchor"],
    )
    eval_rows.append(row)

ev_df = pd.DataFrame(eval_rows)
ev_df.to_csv(OUT / "rev2_r1m2_controlled_derivation_heldout.tsv", sep="\t", index=False)
print(ev_df[["discovery_cancer", "parent_lineage", "state_name", "state_class",
             "held_leads_within", "held_leads_cross", "delta_leads_pp",
             "held_state_prho_within", "held_state_prho_cross", "delta_state_prho"]].round(3).to_string(index=False), flush=True)

print("\n=== R1-M2 SUMMARY BY STATE CLASS (n=20 paired derivations, k=20 fixed) ===", flush=True)
for sc, g in ev_df.groupby("state_class"):
    p_ld = wilcoxon(g["held_leads_cross"] - g["held_leads_within"]).pvalue if (g["delta_leads_pp"].abs() > 1e-9).any() else 1.0
    p_st = wilcoxon(g["held_state_prho_cross"] - g["held_state_prho_within"]).pvalue if (g["delta_state_prho"].abs() > 1e-9).any() else 1.0
    print(f"  [{sc} | n={len(g)}]:", flush=True)
    print(f"    Held-out parent leads: Within={g['held_leads_within'].median():.1f}% -> Cross={g['held_leads_cross'].median():.1f}% (med delta={g['delta_leads_pp'].median():+.1f} pp, Wilcoxon P={p_ld:.4f})", flush=True)
    print(f"    Held-out state prho:   Within={g['held_state_prho_within'].median():+.3f} -> Cross={g['held_state_prho_cross'].median():+.3f} (med delta={g['delta_state_prho'].median():+.3f}, Wilcoxon P={p_st:.4f})", flush=True)
    print(f"    Held-out raw state r:  Within={g['held_state_rho_within'].median():+.3f} -> Cross={g['held_state_rho_cross'].median():+.3f} (med delta={g['delta_state_rho'].median():+.3f})", flush=True)

# Direct paired test: Cross-filtered vs Within-only across ALL 20 pairs (proving protocol effect!)
# AND Lineage-distinct vs Shared-pathway under IDENTICAL Within-only protocol (proving biology/content effect!)
p_all_proto = wilcoxon(ev_df["delta_leads_pp"]).pvalue
ld_d = ev_df[ev_df["state_class"] == "Lineage_distinct_subtype"]
sh_d = ev_df[ev_df["state_class"] == "Shared_pathway_state"]
p_bio_within = mannwhitneyu(ld_d["held_leads_within"], sh_d["held_leads_within"]).pvalue
p_tradeoff = mannwhitneyu(ld_d["delta_state_prho"], sh_d["delta_state_prho"]).pvalue
print(f"\n  CAUSAL PROTOCOL EFFECT (Cross vs Within, all 20 pairs): med delta leads = {ev_df['delta_leads_pp'].median():+.1f} pp (Wilcoxon P={p_all_proto:.2e})", flush=True)
print(f"  BIOLOGICAL CONTENT EFFECT (Lineage-distinct vs Shared-pathway under IDENTICAL Within-only DE): {ld_d['held_leads_within'].median():.1f}% vs {sh_d['held_leads_within'].median():.1f}% (MW P={p_bio_within:.2e})", flush=True)
print(f"  PROVENANCE-STATE TRADE-OFF PENALTY (delta state prho, Lineage-distinct vs Shared-pathway): {ld_d['delta_state_prho'].median():+.3f} vs {sh_d['delta_state_prho'].median():+.3f} (MW P={p_tradeoff:.2e})", flush=True)
print("\nDONE Step 2b + Step 3b!", flush=True)
