"""Probe source attribution in donor-level, captured tumor UMI mixtures."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path(__file__).resolve().parent
PILOT = OUT.parents[1] / "pilot"
ISG = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
CONTROL = "FCGR3B CSF3R CEACAM8".split()


def score(profile, genes=ISG):
    return float(np.log2(1 + 1e6 * profile[genes]).mean())


def main():
    sources = pd.read_csv(PILOT/"patient_lineages.tsv", sep="\t")
    cols = ["Total counts", "cells", *ISG, *CONTROL]
    total = sources.groupby("Patient")[cols].sum()
    neut = sources.loc[sources["Major cell type"].eq("tNeutrophils")].set_index("Patient")[cols]
    mono = sources.loc[sources["Major cell type"].eq("tMoMacDC")].set_index("Patient")[cols]
    genes = ISG + CONTROL
    n_profiles = neut[genes].div(neut["Total counts"], axis=0)
    donor_rows, exchange_rows = [], []
    for patient in total.index:
        all_row, nrow, mrow = total.loc[patient], neut.loc[patient], mono.loc[patient]
        all_umi, n_umi, m_umi = [r["Total counts"] for r in [all_row, nrow, mrow]]
        assert 0 < n_umi <= m_umi < all_umi
        w = n_umi / all_umi
        bulk = all_row[genes] / all_umi
        n = nrow[genes] / n_umi
        other = (all_row[genes] - nrow[genes]) / (all_umi - n_umi)
        np.testing.assert_allclose(w*n+(1-w)*other,bulk,rtol=1e-12,atol=1e-15)
        # Expected composition after removing the same UMI mass uniformly from myeloid cells.
        myeloid_matched = (all_row[genes] - mrow[genes] * n_umi/m_umi) / (all_umi - n_umi)
        mean_other_patient_n = n_profiles.drop(patient).mean()
        bulk_fixed_neutrophil = w * mean_other_patient_n + (1-w) * other
        donor_rows.append({"patient":patient, "N_cells":int(nrow.cells),"N_UMI":int(n_umi),
                           "all_UMI":int(all_umi),"N_cell_fraction":nrow.cells/all_row.cells,
                           "N_UMI_fraction":w,"background_error_multiplier":(1-w)/w,
                           "bulk_score":score(bulk),"N_score":score(n),
                           "without_N":score(other),"matched_myeloid_removal":score(myeloid_matched),
                           "fixed_cross_donor_N":score(bulk_fixed_neutrophil),
                           "N_removal_delta":score(other)-score(bulk),
                           "matched_M_removal_delta":score(myeloid_matched)-score(bulk),
                           "N_state_swap_delta":score(bulk_fixed_neutrophil)-score(bulk),
                           "identity_N_removal_delta":score(other,CONTROL)-score(bulk,CONTROL),
                           "identity_matched_M_removal_delta":score(myeloid_matched,CONTROL)-score(bulk,CONTROL)})
        for reference, measured in n_profiles.drop(patient).iterrows():
            # Exchange only 15 ISG coordinates; retain this patient's identity controls.
            alternate_n=n.copy()
            alternate_n.loc[ISG]=measured[ISG]
            alternate_other=(bulk-w*alternate_n)/(1-w)
            feasible = bool((alternate_other>=0).all() and (alternate_n>=0).all()
                            and alternate_other.sum()<=1 and alternate_n.sum()<=1)
            err=(w*alternate_n+(1-w)*alternate_other-bulk).abs().max()
            exchange_rows.append({"target_patient":patient,"N_state_from_patient":reference,
                                  "N_score_change":score(alternate_n)-score(n),
                                  "feasible":feasible,
                                  "max_bulk_abs_error_in_CPM":float(err*1e6),
                                  "max_nonN_15_gene_abs_change_in_CPM":float((alternate_other[ISG]-other[ISG]).abs().max()*1e6)})
    results=pd.DataFrame(donor_rows).set_index("patient")
    prior = pd.read_csv(PILOT/"removal_diagnostic.tsv",sep="\t",index_col=0).reindex(results.index)
    np.testing.assert_allclose(results.bulk_score, prior["all_cells_IFN15"], rtol=1e-12)
    np.testing.assert_allclose(results.without_N, prior["without_neutrophils_IFN15"], rtol=1e-12)
    results.to_csv(OUT/"tumor_mixture_controls.tsv",sep="\t")
    examples=pd.DataFrame(exchange_rows)
    examples.to_csv(OUT/"source_nonidentification_examples.tsv",sep="\t",index=False)
    annotations = pd.read_csv(next((PILOT/"sources").glob("*cell_metadata*")),sep="\t")
    grouped=annotations[annotations["Major cell type"].isin(["bNeutrophils","tNeutrophils"])].groupby(["Patient","Tissue"])
    coverage=grouped.agg(cells=("Barcode","size"), libraries=("Library","nunique"),
                         emulsions=("Barcoding emulsion","nunique"), molecules=("Total counts","sum"))
    coverage.to_csv(OUT/"paired_N_coverage.tsv",sep="\t")
    library_rows = []
    for patient, group in annotations.loc[annotations.Tissue.eq("tumor")].groupby("Patient"):
        sizes = group.groupby("Library")["Major cell type"].apply(lambda x:int(x.eq("tNeutrophils").sum()))
        options = []
        for k in range(1,len(sizes)):
            for chosen in combinations(sizes.index,k):
                n_a = int(sizes.loc[list(chosen)].sum())
                n_b = int(sizes.sum() - n_a)
                options.append((min(n_a,n_b),tuple(chosen),n_a,n_b))
        best = max(options,key=lambda x:(x[0],-len(x[1])))
        library_rows.append({"patient":patient,"libraries":len(sizes),"emulsions":group["Barcoding emulsion"].nunique(),
                             "one_side":"+".join(best[1]),"N_first":best[2],"N_second":best[3],
                             "lower_side_max":best[0],"positive_N_genes_15":int(n_profiles.loc[patient,ISG].gt(0).sum())})
    library_splits = pd.DataFrame(library_rows)
    library_splits.to_csv(OUT/"lung_library_splits.tsv",index=False,sep="\t")
    # Secondary diagnostic motivated by sparse 15-gene coverage despite a 25-cell cutoff.
    rng = np.random.default_rng(20261121)
    thinning = []
    for patient, counts in neut.loc[neut["Total counts"].ge(100000)].iterrows():
        pool = np.r_[counts[ISG].to_numpy(dtype=int), int(counts["Total counts"]-counts[ISG].sum())]
        full_score=score(n_profiles.loc[patient])
        for depth in [14000, 30000, 100000]:
            draws = rng.multivariate_hypergeometric(pool,depth,size=1000,method="marginals")[:,:-1]
            scores = np.log2(1+1e6*draws/depth).mean(axis=1)
            shifts=np.quantile(scores-full_score,[0.05,0.5,0.95])
            thinning.append({"patient":patient,"subsampled_N_total_UMI":depth,
                             "full_depth":int(counts["Total counts"]),"full_score":full_score,
                             "median_genes_positive":float(np.median((draws>0).sum(axis=1))),
                             "score_shift_q05":shifts[0],"score_shift_median":shifts[1],"score_shift_q95":shifts[2]})
    pd.DataFrame(thinning).to_csv(OUT/"molecule_thinning.tsv",sep="\t",index=False)
    comp=examples[examples.feasible]
    good_ids=results.index[results.N_cells.ge(25)]
    comp25=comp.loc[comp.target_patient.isin(good_ids)&comp.N_state_from_patient.isin(good_ids)]
    print(results[["N_UMI_fraction","background_error_multiplier","bulk_score","without_N","N_removal_delta","matched_M_removal_delta","N_state_swap_delta"]].round(4).to_string())
    summary={"patient_n":len(results),
             "cell_fraction_median":float(results.N_cell_fraction.median()),
             "RNA_fraction_median":float(results.N_UMI_fraction.median()),
             "RNA_fraction_range":[float(results.N_UMI_fraction.min()),float(results.N_UMI_fraction.max())],
             "multiplier_median":float(results.background_error_multiplier.median()),
             "ranks_spearman_vs_observed":{c:float(spearmanr(results.bulk_score,results[c]).statistic)
                     for c in ["without_N","matched_myeloid_removal","fixed_cross_donor_N"]},
             "median_absolute_changes":{c:float(results[c].abs().median()) for c in
                  ["N_removal_delta","matched_M_removal_delta","N_state_swap_delta","identity_N_removal_delta","identity_matched_M_removal_delta"]},
             "theoretical_exchanges_feasible":len(comp),"theoretical_exchanges_all":len(examples),
             "feasible_alt_shift_range":[float(comp.N_score_change.min()),float(comp.N_score_change.max())],
             "max_numerical_gene_error_CPM":float(comp.max_bulk_abs_error_in_CPM.max()),
             "min_alternatives_per_target":int(comp.groupby("target_patient").size().reindex(results.index,fill_value=0).min()),
             "both_donors_N_at_least_25":{"feasible_exchanges":len(comp25),"possible_exchanges":len(good_ids)*(len(good_ids)-1),
                 "feasible_score_change_range":[float(comp25.N_score_change.min()),float(comp25.N_score_change.max())]},
             "library_partition_ge25_both_sides":library_splits.loc[library_splits.lower_side_max.ge(25),"patient"].to_list(),
             "software":{"numpy":np.__version__,"pandas":pd.__version__}}
    print(json.dumps(summary,indent=2))
    (OUT/"tumor_source_sensitivity.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
