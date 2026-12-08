# Lineage fidelity and response-group simulation bias in bulk tumor immune signatures

This repository accompanies *Lineage fidelity and response-group simulation bias in bulk tumor immune signatures*. It contains the analysis software for comparing directly scored patient tumors with response-group estimates, diagnosing two-sided response-group simulation ROC inflation across cohorts, scoring algorithms and eight signatures, quantifying cellular provenance via exact seven-lineage Shapley decomposition and the exact specimen-level abundance–specificity phase diagram across 28 published and curated signatures and 46 tumors spanning four cancers, and verifying cross-lineage epithelial contributions across two mechanistically orthogonal paradigms (NeutIFN-15 and direct bulk scoring of EcoTyper Fibroblast S05 markers) in spatial, protein, cell-line and clinical bulk datasets.

## Analyses

The [installable Python audit tool](tools/neutifn_audit/README.md) attributes a within-sample rank score to measured lineages and compares fixed patient scores with a group workflow refitted under permuted outcomes. It includes a synthetic demo and a replay against the study source tables.

| Directory | Contents |
|---|---|
| [Original analyses](legacy/README.md) | Patient-level molecular shares, exact decomposition of the rank score, same-donor blood and tumor cohorts, tumor models, clinical comparators and the reference of 19 signatures. |
| [Extended analyses](analysis/review_20261204/REPLAY.md) | Paired cohort AUCs, gene dependence, melanoma response by lineage, cancer model expression and five additional marker lists (24 total). |
| [Open response-group simulation](analysis/open_group_simulation/README.md) | Open implementation of the outcome-group imputation and simulation workflow over 270 fixed label designs: observed labels, permutations, cohort-size subsamples and label sets with known patient-level AUC (Fig. 2, Supplementary Fig. 8). |
| [Clinical comparison](analysis/clinical_reanalysis) | Figure S10 extraction, study and specimen reconciliation, scoring measured tumor expression, signed response AUCs and patient bootstrap intervals. |
| [External tumor cohorts](analysis/tumor_attribution) | Recovery-aware molecular attribution and the held-out lung cohort score decomposition. |
| [Spatial and protein validation](analysis/spatial_validation) | Visium HD whole-section denominators, GeoMx pan-cytokeratin masks and multiplex tissue protein measurements. |
| [Cell annotations and deconvolution](analysis/deconvolution_audit) | Audit of circulating epithelial labels, generation of blinded HiRes input and evaluation against measured expression. |
| [CIBERSORTx workflow](cibersortx/README.md) | IMvigor210 input reconstruction, refitting after permuting patient response labels, and separate patient-level HiRes scoring. Stanford execution requires the corresponding software access. |
| [Current manuscript analyses and figures](analysis/nc_upgrade_20261205) | Pan-cohort clinical correlations, 835-patient OS Cox meta-analysis and incremental fit (`analysis_1_clinical_pancohort.py`), 9-cohort and 3-method (GSVA, ssGSEA, mean z-score) open group simulation (`analysis_2_multicohort_multimethod_sim.py`), GeoMx quantitative comparisons (`analysis_3_source_fidelity_and_geomx.py`), 4-cancer (46 tumors) × 28-signature exact specimen-level source-fidelity phase diagram and 5-gene non-overlapping TLS sensitivity (`analysis_4_pancancer_icb_phase_diagram.py`), and main figures 1–7 + supplementary figures 1–11 (`make_main_figures.py`, `make_supp_figures.py`). |
| [Second paradigm & multi-signature generalization](analysis/second_paradigm_20261207) | Non-interferon EcoTyper Fibroblast S05 vs Fibroblast S03 validation across 1,329 DepMap cancer cell lines and 52 breast PDXs (`run_module1_depmap_pdx.py`), intact CRC GeoMx WTA and Visium HD 8 µm tissue (`extract_geomx_fibro.R`, `run_module2_spatial.py`), nine clinical bulk cohorts (`run_module3_clinical_bulk.py`), two-sided equation (1) simulation across eight IMvigor210 signatures (`run_module4_multisig_sim.py`, `run_extra_diagnostics.py`), clean-directory source-table verification (`verify_source_tables.py`), and publication figure rendering for Fig. 8, Supplementary Fig. 5e–f and Supplementary Fig. 12 (`make_fig8_and_sfigs.py`). |
| [Panel index and legacy figures](analysis/nc_format_20261204/README.md) | Updated `Figure_panel_index.tsv` mapping Figs. 1–8 and Supplementary Figs. 1–12 to source tables. |

## Quick verification from the unzipped archives

After extracting `Analysis code.zip` and `Source data.zip` into any clean directory (with no workspace environment variables set):

```bash
# 1. Verify module resolution and core numerical outputs from Source data.zip
python analysis/second_paradigm_20261207/verify_source_tables.py --data /path/to/unzipped_source_data

# 2. Reproduce Fig. 8, Supplementary Fig. 5 and Supplementary Fig. 12 from source tables
NEUTIFN_DATA=/path/to/unzipped_source_data NEUTIFN_FIG_OUT=/tmp/fig_out \
  python analysis/second_paradigm_20261207/make_fig8_and_sfigs.py

# 3. Standalone audit CLI demo (no external data required)
python -m pip install ./tools/neutifn_audit
neutifn-audit demo
```

Expected verification outputs from command 1:
- `Clinical pretreatment cohorts: n = 819 patients across 9 cohorts; IMvigor210 AUC = 0.577`
- `Fig. 7 phase diagram: 1182 defined pairs, max eq.(2) error < 1e-14, Spearman rho = 0.940, parent >50% leads = 290/291 (99.7%)`
- `Fig. 8a DepMap epithelial-organ lines (n=889): mean log2 S05>S03 = 87.3% (P=5.25e-104); >=1 TPM = 91.1% (P=7.12e-128)`
- `Fig. 8b GeoMx Fibroblast S05 midrank pct: 10/10 PanCK+ (P=0.0020); T1 subset 9/9 (P=0.0039)`
- `SFig. 5e IMvigor210 8-sig simulation: NeutIFN-15 est_ind=0.989, Pan-F-TBRS=0.005, Fibroblast S03=0.000, T-eff 1x=0.585`

## Reproduction

Use Python 3.13 and R for the study-specific scripts. The original software environment and individual stages are documented in [legacy/METHODS.md](legacy/METHODS.md). The [current analysis guide](ANALYSES.md) maps new results to entry points, source files and accessions. Individual-level third-party data are retrieved from the original repositories or their designated public releases. File names, specimen eligibility rules and score definitions are recorded in the source code.

The open response-group simulation reproduces the label-dependent steps of the published workflow with open tools; it is not CIBERSORTx. The reported AUC of 0.9681 is a value transcribed from the original supplementary figure. This repository includes no licensed Group or HiRes outputs. [Original study](https://doi.org/10.1016/j.ccell.2023.12.005) · [Supplementary Fig. S10](https://pmc-oa-opendata.s3.amazonaws.com/PMC10864002.1/mmc1.pdf#page=21)

The MIT license applies to the original software and documentation in this repository. Upstream study data, reference signatures, external packages and Stanford software retain their respective terms.
