# Reproducing the current analyses

### Primary manuscript analyses and figures (Figs. 1–6, Supplementary Figs. 1–15)

To reproduce the manuscript's primary tables, figures and `sigorigin` pre-deployment checks from `Analysis code.zip` and `Source data.zip`:

1. **`sigorigin` pre-deployment audit toolkit (`tools/sigorigin/`)**:
   - Ships a precomputed 6.8 MB compressed reference bundle (`tools/sigorigin/sigorigin/data/sigorigin_pancancer_ref_bundle.npz`) covering 161 specimens (145 primary solid tumors across 9 cancer types + 16 paired blood specimens) and 889 DepMap 24Q4 epithelial-organ cancer cell lines.
   - Verify installation and all 10 automated unit invariants with `python -m unittest discover -s tools/sigorigin/tests -v`.
   - Audit any candidate gene signature with `sigorigin audit`, run zero-single-cell bulk-NNLS abundance estimation with `sigorigin bulk-audit`, and check cohort simulation bias with `sigorigin gate-sim`.
2. **Pan-literature 141-signature compendium, nine-cancer atlas, 32-signature simulation, cross-patient variance, LOCO calibration and pruning (`analysis/pan_literature_audit/`)**:
   - `01_fetch_oa_sources.py` through `01f_extract_primary_oa_sigs.py` & `01g_dump_rds_rda.R`: fetch and verify primary-source open-access signature tables from 26 studies with SHA-256 checksums (`reference_tables/oa_compendium_catalog.tsv`, `oa_sources_sha256.tsv`).
   - `02_build_remaining_pseudobulks.py` & `02b_extract_hnscc_rds.R`: harmonize 145 primary solid tumors (10 cohorts, 9 cancers; 72 granulocyte-inclusive) plus 16 matched blood specimens into seven-lineage pseudobulks.
   - `03_build_oa_compendium_and_audit.py`, `04_expanded_multisig_sim_and_orthogonal_val.py`, `04b_geomx_141sigs_spatial.R` & `04c_verify_and_cross_correlate.py`: compute 19,022 tumor–signature equation (1) molecular shares and exact seven-lineage Shapley attributions alongside DepMap 24Q4 (889 epithelial lines), intact CRC GeoMx WTA (10 patients), 24 matched physical bulk–scRNA breast tumors (GSE176078) and 32-seed IMvigor210 two-sided equation (2) simulation across 32 flagship signatures (Figs. 1–3, Supplementary Table 13).
   - `06_loco_loco_traffic_light.py`, `07_loco_loco_pruning_and_validation.py`, `07b_finish_multimodal_pruning_and_bundle.py`, `07c_geomx_pruned_val.R` & `10_crosspatient_variance_and_nnls_loco.py`: strict nine-cancer leave-one-cancer-out traffic-light calibration (1,260 tests: exact scRNA ROC-AUC 0.938, zero-scRNA bulk-NNLS ROC-AUC 0.894, physical bulk BRCA24 0.897), cross-patient variance attribution bridge (n = 134 tumors, ρ = 0.785), training-only pruning with within-parent state-preservation audit (14 state-preserving rescues vs 6 lineage-abundance collapses vs 4 pure rare anchors), epithelial-aware six-lineage NNLS control and 4-modality validation (Figs. 1 and 6, Supplementary Tables 14–15).
   - `make_final_6figures.py`, `render_manuscript.py` & `sync_deliverables.py`: render all 6 unified Main Figures, build Main/SI/Cover Letter DOCX/PDF deliverables and synchronize submission archives.
3. **NeutIFN-15 clinical benchmark, open 270-design simulation and multi-modal spatial/perturbation analyses (`analysis/clinical_pancohort_benchmark/`, `analysis/open_group_simulation/`, `analysis/spatial_validation/`)**:
   - `analysis_1_clinical_pancohort.py`: nine-cohort clinical benchmark (n = 819; 835 OS), paired IFN-γ-6 comparison, pan-cohort correlations and stratification (Fig. 4a–d, Supplementary Fig. 1, Supplementary Tables 2–4).
   - `analysis_2_multicohort_multimethod_sim.py` and `analysis/open_group_simulation/`: 270-design IMvigor210 benchmark, three scoring methods (GSVA, ssGSEA, mean z-score) and nine-cohort simulation (Fig. 3b–e, Supplementary Figs. 4, 5, 15, Supplementary Tables 5–7).
   - `analysis/spatial_validation/` and `analysis_3_source_fidelity_and_geomx.py`: matched CRC Xenium/BD Rhapsody, HNSCC CITE-seq, CRC CODEX, Visium HD and GeoMx WTA quantitative checks (Fig. 4e–l, Supplementary Figs. 6–11, 13–14, Supplementary Tables 8–10).
4. **Non-interferon EcoTyper Fibroblast S05 orthogonal validation (`analysis/fibroblast_s05_validation/`)**:
   - `run_module1_depmap_pdx.py`, `extract_geomx_fibro.R`, `run_module2_spatial.py`, `run_module3_clinical_bulk.py` and `verify_source_tables.py`: DepMap (889 epithelial vs 293 sarcoma/CNS), 52 breast PDXs, GeoMx WTA, Visium HD and nine clinical bulk cohorts (Fig. 5, Supplementary Fig. 12, Supplementary Table 12).

### Panel-to-source mapping

See [`analysis/figure_index/Figure_panel_index.tsv`](analysis/figure_index/Figure_panel_index.tsv) (also included at the root of `Source data.zip`) for the complete mapping from Figs. 1–6, Supplementary Figs. 1–15 and Supplementary Tables 10–16 to exact source tables. Individual-level third-party datasets are retrieved from their primary public accessions documented in the manuscript Data Availability section and Supplementary Table 13.
