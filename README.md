# Cellular provenance and simulation bias govern the translation of bulk tumor microenvironment signatures

This repository accompanies *Cellular provenance and simulation bias govern the translation of bulk tumor microenvironment signatures*. It provides:

1. **`sigorigin` (installable Python toolkit & 6.8 MB pan-cancer reference bundle)** — pre-deployment cellular-provenance auditing (exact seven-lineage Shapley decomposition, parameter-free equation (1) leave-one-cancer-out traffic-light rules, DepMap 889-line Tier-1 screening, automatic fidelity-guided signature pruning with still-RED / no-core safeguards) and equation (2) cohort simulation-bias auditing, generating self-contained HTML pre-deployment audit cards in <1 s.
2. **Pan-literature 141-signature × 9-cancer multi-modal audit (`analysis/pan_literature_20261209/`)** — 141 primary-source open-access signatures from 26 landmark studies audited across 145 primary solid tumors spanning nine cancer types (+ 16 paired blood = 161 specimens; 72 granulocyte-inclusive tumors), DepMap 24Q4 (889 epithelial-organ lines), intact CRC GeoMx WTA (10 patients), 24 matched physical bulk–scRNA breast tumors (GSE176078), 32-signature IMvigor210 two-sided group simulation, 1,260 strictly out-of-cancer LOCO traffic-light tests and 68-signature LOCO pruning.
3. **End-to-end NeutIFN-15 clinical/multi-modal & non-interferon EcoTyper Fibroblast S05 pipelines** — nine pretreatment immunotherapy cohorts (819 patients; 835 for OS), 270-design open response-group simulation, paired blood–tumor scRNA-seq, FACS, Xenium, CITE-seq, CODEX, Visium HD, GeoMx, organoids, *JAK1*/*JAK2* knockouts, DepMap/PDX and Fibroblast S05 vs S03 orthogonal validation.

## Quickstart: `sigorigin` pre-deployment audit (<1 s, zero raw data downloads)

```bash
# Install lightweight sigorigin package (numpy, scipy, pandas only; includes 6.8 MB 9-cancer + blood + DepMap bundle)
python -m pip install ./tools/sigorigin

# Audit any candidate signature and emit a self-contained HTML pre-deployment audit card
sigorigin audit --name NeutIFN-15 --parent Neutrophil \
  --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 \
  --html neutifn15_audit_card.html

# Audit and automatically test fidelity-guided pruning on an impure signature
sigorigin audit --name "EcoTyper MonoMac S05" --parent myeloid \
  --genes-file my_signature.txt --prune --html monomac_s05_card.html

# Run automated unit tests (7 tests verifying exact Shapley additivity, Eq. (1) identity, LOCO rules & Eq. (2) gate)
python -m unittest discover -s tools/sigorigin/tests -v
```

## Repository structure

| Directory | Contents |
|---|---|
| [`tools/sigorigin/`](tools/sigorigin/README.md) | Installable Python toolkit with precomputed 6.8 MB 9-cancer (145 tumors) + 16 blood + DepMap 889-line reference bundle, CLI (`sigorigin audit`, `sigorigin gate-sim`), HTML audit-card renderer and unit tests. |
| [`analysis/pan_literature_20261209/`](analysis/pan_literature_20261209/) | Complete Route B pan-literature compendium assembly (141 OA signatures, 26 studies, SHA-256 digests), 9-cancer scRNA harmonization (161 specimens), DepMap/GeoMx/BRCA24 multi-modal audit, 32-signature IMvigor210 group simulation, 1,260-pair LOCO traffic-light calibration, 68-signature LOCO pruning + 4-modality zero-leakage validation, and rendering scripts for Figs. 1–7 (`make_routeB_main_figures.py`, `render_routeB_all.py`). |
| [`analysis/second_paradigm_20261207/`](analysis/second_paradigm_20261207/) | Non-interferon EcoTyper Fibroblast S05 vs Fibroblast S03 validation across 1,329 DepMap cancer cell lines, 52 breast PDXs, intact CRC GeoMx WTA and Visium HD 8 µm tissue, and nine clinical bulk cohorts (Fig. 6, Supplementary Fig. 12, Supplementary Table 12), plus clean-directory source-table verification (`verify_source_tables.py`). |
| [`analysis/nc_upgrade_20261205/`](analysis/nc_upgrade_20261205/) | Nine-cohort clinical benchmark (n = 819; 835 OS), nine-cohort and three-method (GSVA, ssGSEA, mean z-score) open group simulation, GeoMx quantitative comparisons and initial 4-cancer × 28-signature phase diagram (Figs. 4–5, Supplementary Figs. 1, 5, 13–15). |
| [`analysis/open_group_simulation/`](analysis/open_group_simulation/README.md) | Open implementation of the response-group imputation and simulation workflow over 270 fixed IMvigor210 label designs (Fig. 3, Supplementary Figs. 4, 15). |
| [`analysis/clinical_reanalysis/`](analysis/clinical_reanalysis/) | Figure S10 extraction, cohort reconciliation, patient-level scoring, signed response AUCs and bootstrap intervals. |
| [`analysis/spatial_validation/`](analysis/spatial_validation/) | Xenium, Visium HD, GeoMx PanCK masks, HNSCC CITE-seq and CRC CODEX tissue protein validation. |
| [`analysis/tumor_attribution/`](analysis/tumor_attribution/) | External tumor-only single-cell cohorts (Salcher NSCLC, Tran bladder, Zhang/Vilnius ccRCC, Pozniak melanoma). |
| [`analysis/deconvolution_audit/`](analysis/deconvolution_audit/) | Circulating epithelial label audit and blinded HiRes recovery controls. |
| [`cibersortx/`](cibersortx/README.md) | Vendor-ready IMvigor210 inputs for all 270 fixed label designs (requires independent Stanford CIBERSORTx license). |
| [`tools/neutifn_audit/`](tools/neutifn_audit/README.md) | Earlier standalone NeutIFN-15 replay CLI (superseded for general use by `tools/sigorigin/`). |
| [`analysis/nc_format_20261204/`](analysis/nc_format_20261204/README.md) | Updated `Figure_panel_index.tsv` mapping Figs. 1–7, Supplementary Figs. 1–15 and Supplementary Tables 10–15 to source tables. |
| [`legacy/`](legacy/README.md) | Original paired blood–tumor cohort analyses, organoid/knockout scripts and clinical comparators. |

## Quick verification from unzipped archives

After extracting `Analysis code.zip` and `Source data.zip` into any clean directory:

```bash
# 1. Run sigorigin unit tests (no external data required)
python -m unittest discover -s tools/sigorigin/tests -v

# 2. Verify clinical, phase-diagram, Fibroblast S05 and simulation source tables
python analysis/second_paradigm_20261207/verify_source_tables.py --data /path/to/unzipped_source_data

# 3. Inspect pan-literature 141-sig, 32-sig sim and LOCO traffic-light/pruning summary tables
ls analysis/pan_literature_20261209/reference_tables/
```

## License & provenance

The MIT license applies to all original software (`sigorigin` and analysis scripts) and documentation in this repository. Upstream study datasets, primary-source reference signatures (checksums recorded in `analysis/pan_literature_20261209/reference_tables/oa_sources_sha256.tsv`), external packages and licensed Stanford CIBERSORTx software retain their respective terms. The open response-group simulation isolates analytical mechanisms with open tools and includes no licensed CIBERSORTx Group or HiRes outputs.
