# Reproducing the current analyses

### Current primary analyses and figures (Figs. 1–8, Supplementary Figs. 1–12)

To reproduce the current manuscript's primary tables and figures from the accompanying `Source data.zip` (available from the GitHub Releases page of this repository):

1. **Quick clean-directory check**: extract `Source data.zip` to a local folder and run `python analysis/second_paradigm_20261207/verify_source_tables.py --data /path/to/unzipped_source_data` (verifies internal module resolution, nine-cohort clinical counts and IMvigor210 AUC, Fig. 7 exact equation (2) identity and 290/291 Shapley concordance, Fig. 8 DepMap/GeoMx Fibroblast S05 polarity, and Supplementary Fig. 5e eight-signature simulation metrics).
2. **Pan-cohort clinical, multi-method simulation, GeoMx and 28-signature phase diagram** (`analysis/nc_upgrade_20261205/`):
   - `analysis_1_clinical_pancohort.py`: nine-cohort Spearman correlations, 835-patient OS Cox meta-analysis, incremental logistic response fit and microenvironment stratification (Fig. 1, Supplementary Fig. 1, Supplementary Tables 3–4).
   - `analysis_2_multicohort_multimethod_sim.py`: nine-cohort and three-method (GSVA, ssGSEA, mean z-score) open response-group simulations (Fig. 2, Supplementary Fig. 5a–d, Supplementary Table 7).
   - `analysis_3_source_fidelity_and_geomx.py` and `analysis_4_pancancer_icb_phase_diagram.py`: GeoMx quantitative analysis and four-cancer (46 tumors) × 28-signature exact specimen-level source-fidelity phase diagram plus five-gene non-gating TLS sensitivity (Figs. 5f, 7, Supplementary Table 11).
   - `make_main_figures.py` and `make_supp_figures.py`: render Figs. 1–7 and Supplementary Figs. 1–11 directly from source tables.
3. **Second non-interferon paradigm (EcoTyper Fibroblast S05) & eight-signature group simulation** (`analysis/second_paradigm_20261207/`):
   - `run_module1_depmap_pdx.py`: DepMap 24Q4 (n = 1,329; 889 epithelial-organ lines) and 52 breast PDXs (Fig. 8a, Supplementary Fig. 12a, Supplementary Table 12).
   - `extract_geomx_fibro.R` and `run_module2_spatial.py`: GeoMx WTA (10 CRC patients: 9 T1 + 1 T3) and Visium HD 8 µm (3 CRC sections) (Fig. 8b–c, Supplementary Table 12).
   - `run_module3_clinical_bulk.py`: nine bulk clinical cohorts, IMvigor210 phenotypes/Lund2 subtypes and Braun WES purity (Fig. 8d–e, Supplementary Fig. 12b–d).
   - `run_module4_multisig_sim.py` and `run_extra_diagnostics.py`: 32-seed IMvigor210 eight-signature 1× TPM NB simulation plus 16-seed 100× count-scale NB and 32-seed continuous log-Gaussian sensitivities (Supplementary Fig. 5e–f, Supplementary Table 7).
   - `make_fig8_and_sfigs.py`: renders Fig. 8, Supplementary Fig. 5 and Supplementary Fig. 12 directly from `Source data.zip` (`NEUTIFN_DATA=/path/to/unzipped_source_data NEUTIFN_FIG_OUT=/tmp/fig_out`).

### Upstream & extended stage guides

The [extended analyses and extraction guide](analysis/review_20261204/REPLAY.md) cover the paired clinical meta-analysis, covariance controls, melanoma compartment scores, DepMap and xenograft data, and the expanded source atlas. Follow that guide for the additional analyses.

The source data distributed with the article can be extracted under `data/figure_source/`. The [original analysis pipeline](legacy/README.md) rebuilds these intermediate tables from their inputs. Run the original figure scripts before rendering the revised figures when working entirely from source data. Where donor-level inputs are required, follow the upstream study's access and redistribution terms.

### Open response-group simulation

Extract `open_group_designs/` from the article's CIBERSORTx inputs archive into `data/open_group_simulation/inputs/` and follow [analysis/open_group_simulation/README.md](analysis/open_group_simulation/README.md). These scripts generate the underlying simulation results and Supplementary Fig. 8. For the current published-layout figures, extract Source data.zip directly under data/ in the repository root and run the [figure scripts](analysis/nc_format_20261204/README.md) for Figs. 1, 2, 6 and Supplementary Fig. 11. The figure-to-table map is data/Figure_panel_index.tsv.

### Clinical scores

1. Reconstruct the IMvigor210 release as described in the [legacy guide](legacy/README.md). The release-level score file is `legacy/phase7/results/IMvigor_348_observed_GSVA.tsv`.
2. Follow the commands in [clinical_reanalysis/README.md](analysis/clinical_reanalysis/README.md). The downloader checks digests of the public source files. Baseline and follow-up observations remain separate. The analysis writes the measured AUC, ascertainment and selection tables under `data/clinical_reanalysis/`.
3. The OAK and POPLAR complete expression datasets are distributed through [EGA](https://ega-archive.org/studies/EGAS00001005013). The published values can be included in a figure without claiming a measured score for those patients.

### Spatial data and tissue protein

From the repository root, run the spatial download and analysis stages in this order:

```text
python analysis/spatial_validation/fetch.py
python analysis/spatial_validation/fetch_range.py
python analysis/spatial_validation/analyze.py
Rscript analysis/spatial_validation/geomx.R
python analysis/spatial_validation/codex_crc.py
python analysis/spatial_validation/cosmx_wtx.py
python analysis/spatial_validation/verify.py
```

Verify the section-wide denominator, barcode match and exclusion of non-CRC cores before interpreting the output. The three principal spatial inputs are [Visium HD GSE280318](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280318), [GeoMx WTA](https://zenodo.org/records/17671259) and the [CODEX tumor microarrays](https://doi.org/10.1158/2159-8290.CD-23-1300).

### External tumor cohorts

Run `python analysis/tumor_attribution/replay.py --data-dir data/tumor_attribution` for the four-disease tumor-only validation. The [tumor-attribution scripts](analysis/tumor_attribution/) include a fixed gene background, pinned atlas assets and study-specific tissue and patient rules. The NSCLC rank decomposition uses the intersection between the original paired-cohort gene universe and the genes in the external atlas. Tumor-only cohorts contribute to verification of tumor sources independently of the matched blood–tumor pairs.

### Independent renal cohort

The independent GSE242299 renal series has a separate raw-count check. From the repository root, run the following with the default tumor-attribution directory populated by the preceding step. The deposited object covers eight patients. One raw file is truncated and a second library has a discordant sample key. The verification command writes the audit and exits with status 2 for partial agreement. Use the six-patient verified output for the main analysis and retain the eight-patient object as a sensitivity analysis.

```text
python analysis/tumor_attribution/fetch_vilnius.py
python analysis/tumor_attribution/vilnius.py
python analysis/tumor_attribution/verify_vilnius.py
```

### Blinded expression recovery and circulating epithelial labels

```text
python analysis/deconvolution_audit/blood_epithelial.py --legacy-root legacy
python analysis/deconvolution_audit/paired_hires.py prepare --legacy-root legacy
```

Prepare the earlier lineage inputs with the legacy pipeline first. Separate blinded mixtures and held-out patient keys are generated. The clinical simulations and the paired tissue HiRes evaluation are separate jobs with separate units. See [cibersortx](cibersortx/README.md) for the licensed analysis branch.

### Revised figures

Copy the figure source tables generated by the legacy scripts (including `Figure_1.xlsx`, `Figure_2.xlsx`, the 348-profile scores and the IMvigor correlation table) to `data/figure_source/`. Keep the new study output paths under `data/`. For the spatial layout (Fig. 5), the earlier spatial panels must first be rendered under `legacy/phase7/figures/`; the renderer appends the whole-transcriptome spatial panels.

```text
python analysis/figures/figures.py
python analysis/figures/spatial_figure.py
```

`figures.py` writes the matched-specimen figure as `manuscript/figures/Figure_3` and `spatial_figure.py` writes the spatial figure as `Figure_5`; `figures.py` also renders an earlier clinical layout (`Earlier_clinical_layout`), which Fig. 1 supersedes. The attribution figure (Fig. 4) and the signature reference (Supplementary Fig. 9) are rendered under `legacy/phase7/figures/` as `Figure_2` and `Figure_6`, the names of an earlier layout. See Supplementary Tables 4 and 5 for differences in lineage annotation, specimen timing and outcome definitions.
