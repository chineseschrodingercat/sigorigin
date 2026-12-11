# sigorigin — When single-cell gene signatures lose their cellular specificity in bulk tumors

This repository accompanies *When single-cell gene signatures lose their cellular specificity in bulk tumors*. It provides:

1. **`sigorigin` (installable Python toolkit & 16.1 MB normalized `SingleR` pan-cancer reference bundle)** — pre-deployment cellular-provenance auditing (exact seven-lineage Shapley decomposition, equation (1) leave-one-cancer-out traffic-light rules with 1,260/1,260 software–manuscript parity, zero-single-cell bulk composition estimation `bulk-audit` supporting `--estimator median_ratio` [default, calibrated with strictly cancer-excluded references across 8,620 TCGA solid tumors] and `--estimator nnls`, DepMap 889-line epithelial screening, automatic fidelity-guided pruning with exact patient-level within-parent correlation screening [22/22 CLI–manuscript parity] and manual canonical-marker inspection guidance) and equation (2) cohort evaluation-unit / simulation-bias auditing (`gate-sim`), generating self-contained HTML pre-deployment audit cards in <1 s and verified by **18 automated unit and CLI integration tests**.
2. **Pan-literature 141-signature × 9-cancer + Pan-TCGA 8,620-tumor multi-modal audit (`analysis/pan_literature_audit/`)** — 141 open-access signatures (139 external published across 24 primary studies + 2 study-curated canonical controls) audited across 145 solid tumors (112 primary + 33 metastatic) spanning nine cancer types (+ 16 paired blood = 161 specimens; 72 granulocyte-inclusive primary tumors; PDAC and bladder independently annotated via `SingleR 2.16.0` / `celldex 1.24.0` while archiving original two-marker sensitivity bounds), a 20-pair controlled signature derivation experiment (`BRCA_Wu` & `NSCLC_Salcher`, fixed *k* = 20, evaluated across 8 held-out cancers against disjoint 40-gene state modules), cross-patient variance attribution (n = 134 tumors across 8 cohorts; verified across 9 cancers n = 145 and target-only ablation), DepMap 24Q4 (889 epithelial-organ lines), intact CRC GeoMx WTA (10 patients), 24 matched physical bulk–scRNA breast tumors (GSE176078), 8,620 TCGA PanCanAtlas primary solid tumors across 30 cancers evaluated with strictly cancer-excluded references against RNA-independent DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction (10 seen carcinomas n = 4,070, 12 unseen carcinomas n = 3,109, 1 seen non-epithelial SKCM n = 103, and 7 unseen non-epithelial solid cancers n = 1,338; benchmarked against official `quantiseqr 1.22.0` and `EPIC 1.1.7` on both RSEM-CPM and GENCODE v22 length-normalized TPM), 32-signature IMvigor210 two-sided group simulation, 1,260-pair LOCO calibration (including 6-train-1-test 7-cancer retrained LOCO, strict training-only prospective switchers, zero-artifact L2CO 36-pair and 21-pair ranking, overall and per-cancer matched Top-367 quotas, and 400× nested patient block bootstrap), 65-signature strict fold-specific pruning screen (with same-cancer melanoma clinical decoupling), and unified official `BayesPrism 2.2.3` / `RefPost` / `SubHiRes` bulk deconvolution recovery + signed/absolute conditional bleed-through benchmarking (264 CRC/NSCLC LOCO pairs, 114 BRCA24 matched physical bulk pairs, plus a 132-signature NSCLC semi-synthetic orthogonal epithelial-perturbation control).
3. **End-to-end NeutIFN-15 clinical/multi-modal & non-interferon EcoTyper Fibroblast S05 pipelines** — nine pretreatment immunotherapy cohorts (819 patients; 835 for OS), 270-design open response-group simulation, paired blood–tumor scRNA-seq, FACS, Xenium, CITE-seq, CODEX, Visium HD, GeoMx, organoids, *JAK1*/*JAK2* knockouts, DepMap/PDX and Fibroblast S05 vs S03 orthogonal validation.

## Quickstart: `sigorigin` pre-deployment audit (<1 s, zero raw data downloads)

```bash
# Install lightweight sigorigin package (numpy, scipy, pandas only; includes 16.1 MB 9-cancer + blood + DepMap + patient-level rank bundle)
python -m pip install ./tools/sigorigin

# 1. Audit any candidate signature and emit a self-contained HTML pre-deployment audit card
sigorigin audit --name NeutIFN-15 --parent Neutrophil \
  --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 \
  --out-html neutifn15_audit_card.html

# 2. Zero-scRNA bulk mode: estimate target f_hat directly from your bulk matrix (--estimator median_ratio [default] or nnls) and audit Eq. (1)
sigorigin bulk-audit --bulk-expr my_cohort_tpm.tsv --estimator median_ratio --parent T_NK \
  --genes-file my_signature.txt --out-html bulk_audit_card.html

# 3. Standalone Axis 2 evaluation-unit & Eq. (2) simulation-bias gate
sigorigin gate-sim --expr my_cohort_tpm.tsv --labels my_outcomes.tsv \
  --genes-file my_signature.txt --log-transform --out-json gate_sim.json

# Run all 18 automated unit and CLI integration tests
python -m unittest discover -s tools/sigorigin/tests -v
```

## Repository structure

| Directory | Contents |
|---|---|
| [`tools/sigorigin/`](tools/sigorigin/README.md) | Installable Python toolkit with precomputed 16.1 MB 9-cancer (145 solid tumors, including `SingleR 2.16.0` PDAC/bladder and `uint8` patient-level within-parent ranks) + 16 blood + DepMap 889-line reference bundle, CLI (`sigorigin audit`, `sigorigin bulk-audit`, `sigorigin gate-sim`), HTML audit-card renderer and **18 automated unit tests**. |
| [`analysis/pan_literature_audit/`](analysis/pan_literature_audit/) | Complete pan-literature compendium assembly (141 OA signatures: 139 external from 24 studies + 2 curated controls; SHA-256 digests), 9-cancer scRNA harmonization + `SingleR 2.16.0` PDAC/bladder annotation (`singler_01_*.R`), 20-pair controlled derivation benchmark (`derivation_02_*.py`), 1,260-pair LOCO / 7-cancer retrained / L2CO / 400× nested bootstrap calibration (`loco_04_*.py`), 65-signature strict fold-specific pruning & same-cancer melanoma decoupling (`pruning_04b_*.py`), non-overlapping Pan-TCGA 8,620-tumor calibration (`tcga_deconv_01..04*.py`, `sota_03_tcga_*.py/.R`, `sync_06b_tcga_sfig16_sync.py`), unified official `BayesPrism 2.2.3` / `RefPost` / `SubHiRes` & semi-synthetic orthogonal control (`deconv_05_unified_deconv_and_semisynth.py`), 32-signature IMvigor210 group simulation, and rendering scripts for Figs. 1–6 & SFigs. 16–20 (`make_final_6figures.py`, `make_sfigs_16_17.py`, `make_sfig20_mechanistic_controls.py`, `render_manuscript.py`). |
| [`analysis/fibroblast_s05_validation/`](analysis/fibroblast_s05_validation/) | Non-interferon EcoTyper Fibroblast S05 vs Fibroblast S03 validation across 1,329 DepMap cancer cell lines, 52 breast PDXs, intact CRC GeoMx WTA and Visium HD 8 µm tissue, and nine clinical bulk cohorts (Fig. 5, Supplementary Fig. 12, Supplementary Table 12), plus clean-directory source-table verification (`verify_source_tables.py`). |
| [`analysis/clinical_pancohort_benchmark/`](analysis/clinical_pancohort_benchmark/) | Nine-cohort clinical benchmark (n = 819; 835 OS), nine-cohort and three-method (GSVA, ssGSEA, mean z-score) open group simulation, GeoMx quantitative comparisons and pilot 4-cancer × 28-signature phase diagram (Fig. 6, Supplementary Figs. 1, 5, 13–15, 18–19). |
| [`analysis/open_group_simulation/`](analysis/open_group_simulation/README.md) | Open implementation of the response-group imputation and simulation workflow over 270 fixed IMvigor210 label designs (Fig. 6f, Supplementary Figs. 4, 15, 18). |
| [`analysis/clinical_reanalysis/`](analysis/clinical_reanalysis/) | Figure S10 extraction, cohort reconciliation, patient-level scoring, signed response AUCs and bootstrap intervals (Fig. 6c, Supplementary Fig. 19a–b). |
| [`analysis/spatial_validation/`](analysis/spatial_validation/) | Xenium, Visium HD, GeoMx PanCK masks, HNSCC CITE-seq and CRC CODEX tissue protein validation (Fig. 6b, Supplementary Figs. 10, 19e–f). |
| [`analysis/tumor_attribution/`](analysis/tumor_attribution/) | External tumor-only single-cell cohorts (Salcher NSCLC, Tran bladder, Zhang/Vilnius ccRCC, Pozniak melanoma). |
| [`analysis/deconvolution_audit/`](analysis/deconvolution_audit/) | Circulating epithelial label audit and blinded HiRes recovery controls. |
| [`cibersortx/`](cibersortx/README.md) | Vendor-ready IMvigor210 inputs for all 270 fixed label designs (requires independent Stanford CIBERSORTx license). |
| [`tools/neutifn_audit/`](tools/neutifn_audit/README.md) | Earlier standalone NeutIFN-15 replay CLI (superseded for general use by `tools/sigorigin/`). |
| [`analysis/figure_index/`](analysis/figure_index/README.md) | Updated `Figure_panel_index.tsv` mapping Figs. 1–6, Supplementary Figs. 1–20 and Supplementary Tables 10–18 to source tables. |
| [`legacy/`](legacy/README.md) | Original paired blood–tumor cohort analyses, organoid/knockout scripts and clinical comparators. |

## Quick verification from unzipped archives

After extracting `Analysis code.zip` and `Source data.zip` into any clean directory:

```bash
# 1. Install sigorigin locally and run all 18 unit tests (no external data required)
python -m pip install --no-deps ./tools/sigorigin
python -m unittest discover -s tools/sigorigin/tests -v

# 2. Verify clinical, pilot phase-diagram, Fibroblast S05, pan-literature LOCO/pruning/TCGA/deconv and simulation source tables
python analysis/fibroblast_s05_validation/verify_source_tables.py --data /path/to/unzipped_source_data

# 3. Inspect canonical pan-literature 141-sig, controlled derivation, Pan-TCGA, deconvolution and LOCO tables
ls analysis/pan_literature_audit/reference_tables/
```

## License & provenance

The MIT license applies to all original software (`sigorigin` and analysis scripts) and documentation in this repository. Upstream study datasets, primary-source reference signatures (checksums recorded in `analysis/pan_literature_audit/reference_tables/oa_sources_sha256.tsv`), external packages and licensed Stanford CIBERSORTx software retain their respective terms. The open response-group simulation isolates analytical mechanisms with open tools and includes no licensed CIBERSORTx Group or HiRes outputs.
