# Pretreatment signatures and published comparator check

This analysis uses the nine pretreatment cohorts and the fixed outcome definitions in the adjacent `clinical_reanalysis` workflow. Higher scores predict response throughout.

## Replay

From the analysis code repository root, reproduce the inputs in `analysis/clinical_reanalysis/README.md`. The workspace equivalent of `analysis/` is `source code/`. Recover the 348-specimen symbol/length/count file using the released `legacy/phase7/analysis/fetch_clinical_release.py` and `imvigor_release.R`. Put the source-data table `IFN_source_gene_summary.tsv` in `data/figure_source/`. The named primary score tables go in `data/clinical_reanalysis/`. Place the two secondary Van Allen files described below in `data/clinical_reanalysis/raw/`.

```powershell
python analysis/clinical_and_mechanism_audit/clinical/score_crc9.py nine
python analysis/clinical_and_mechanism_audit/clinical/score_crc9.py settings
python analysis/clinical_and_mechanism_audit/clinical/paired_meta.py
```

The scripts write to `data/clinical_and_mechanism_audit/clinical/`. They verify that rescoring reproduces both original scores for every evaluable patient within 1e-7 and that the 5,000-draw bootstrap intervals reproduce the original tables. The nine-gene set must equal the list passing the pre-existing colorectal tumor source screen. None of the 216 candidate genes passed in NSCLC.

## Cohort comparisons

For each pretreatment cohort, we computed the signed AUC of each measured score and the paired contrast NeutIFN-15 minus IFN-γ-6. A tied patient pair counted as 0.5. Percentile intervals used 5,000 resamples of both response classes, with identical within-class resampling weights for all signatures. Variances for meta-analysis used case and control placement values and the paired DeLong covariance. The marginal AUC analyses used logit AUC and delta-method variances, with back-transformation. The paired difference used its original scale. For each analysis, restricted maximum likelihood estimated between-study variance. The modified Hartung–Knapp confidence interval used the larger of one and weighted residual mean square as its variance multiplier, with k−1 degrees of freedom. The approximate 95% prediction interval for the underlying effect in a comparable cohort used t(k−2) times the square root of between-study variance plus estimated variance of the mean. The prediction interval describes differences across cohorts and the confidence interval describes uncertainty in the mean. Subtracting the two separately pooled marginal AUCs gives a different quantity from the pooled paired contrast.

The analysis treats each pretreatment cohort once. AUC variances condition on the computed scores. Distinct study-specific identifiers lack a universal cross-study patient key. The ambiguous 152-profile post-treatment Van Allen set and the repeated on-treatment Riaz series are excluded. Possible unlinked patient sharing and heterogeneity in histology, treatment and endpoints limit the interpretation of random effects. The output includes every leave-one-cohort-out analysis. The nine separate intervals per contrast are descriptive and unadjusted for multiplicity. Published IFN-γ-6 point estimates were compared with each recomputed patient interval as a reconciliation check. The original sampling variance and roster were unavailable.

## CRC-selective screen and coverage

The nine genes were FPR1, IFI30, IFIT2, IFITM2, LCP2, NAMPT, PDE4B, SELL and TNFAIP6. The source screen required detection in at least 80% of the CRC tumors, a median neutrophil share of at least 50% and a median neutrophil-to-other normalized expression ratio of at least two. The clinical score used every gene and the cohort-wide GSVA background. Clinical outcomes did not choose the genes. Selection for source in CRC provides no direct estimate of state recovery in other tumor types.

In Van Allen, the primary cBioPortal RPKM matrix lacked IFI30. For CRC-selective9 only, we used the secondary [AIGPS release](https://github.com/ws6tg/AIGPS-main/tree/7c4d8ffb5f0721dd6a663d5bb6ac9ab0dfaca259/data/Pred/bulk). The archived TPM matrix and annotation files have SHA-256 digests 20e6fd6070737ad5655349303e3833da348d1979f51a4a9bdb91638a6245e6b7 and 32a8d559a9f85891a9ea279982ef3a95cacafd15a0c51b106148b9657c1161f9. Of 41 labeled pretreatment patients in AIGPS and 40 expression profiles in the primary release, 39 matched, exactly the 39 with evaluable primary outcomes. All binary outcomes matched. Across the 21 benchmark genes, each patient matched their own profile most closely after converting each gene to patient ranks and comparing profiles by Pearson correlation. We calculated GSVA on log2(1 + TPM) across these 39 matched patients. The primary 15-gene and 6-gene contrasts continue to use cBioPortal. The HGNC symbol-to-Entrez mapping comes from the nine approved-symbol records at [HGNC](https://rest.genenames.org/).

## IMvigor210 sensitivity

The original package comprised 348 profiles from 347 patient IDs. The 50 NE profiles represent 49 individuals and the 298 evaluable profiles represent distinct patients. In the NE-as-nonresponder sensitivity, we averaged the two scores for the single twice-profiled NE patient. The primary endpoint used CR/PR versus SD/PD. Alternative endpoints assigned NE to nonresponse, omitted SD or defined disease control (CR/PR/SD versus PD). The primary kernel used Gaussian log2(1 + TPM) on 348 profiles. Other inputs were restricted to 298 evaluable profiles before Gaussian scoring, used linear TPM in the 348-profile Gaussian kernel, or used integer symbol-summed raw counts with a Poisson kernel in all 348. Kernel and input-scale effects in the Poisson comparison cannot be separated. Alternative endpoints are separate estimands and are reported only as sensitivity checks.
