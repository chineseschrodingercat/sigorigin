# Reproduce the manuscript figures and reference checks

Extract Analysis code.zip. From its sigorigin directory, point the following commands at the accompanying Source data.zip. The figure wrapper checks all input SHA-256 values and reconstructs their relative paths in a temporary directory. Its output directory receives six main and twenty supplementary PNG/SVG pairs. Python requires NumPy, pandas, SciPy, scikit-learn, openpyxl, pyarrow and Matplotlib. The archived figures were drawn with Matplotlib 3.11.2, Liberation Sans and Arial. The optional --font-dir flag locates the font files. Font and rendering-library versions can change pixel-level output.

    python analysis/nc_revision/replay_figures.py "Source data.zip" figures
    python analysis/nc_revision/replay_loco.py "Source data.zip"

The default sigorigin CLI uses the full reference atlas. The leave-out replay uses the same Python API with exclude_cancers set explicitly. Its 1,260 predicted shares match the table to absolute tolerance 1e-11. The 22/22 pruning comparison concerns classification; correlations can differ by 0.13.

For the full-reference bootstrap, extract pan_literature_audit/bootstrap_inputs.npz from Source data.zip. The archive contains the normalized patient-lineage CPM profiles (missing genes or absent lineages are NaN), raw RNA fractions, outcome labels, gene membership and specimen identifiers. It includes all 145 tumors, no expression reference fitted with held-out cancer, and no patient identifiers beyond the published study keys. The bootstrap reconstructs median cancer CPM profiles, normalizes each positive lineage to one million, rebuilds fold-specific enrichment densities and recalculates target fractions and labels for the exact-composition comparison. It uses numba as well as the dependencies above. Row zero is the original sample. Bulk-only bootstrap intervals in the manuscript retain the fixed-reference fraction / clipped density-ratio approach.

    python analysis/nc_revision/full_ref_boot.py bootstrap_inputs.npz full_reference_bootstrap.tsv

The patient-level scores for melanoma core pruning are in pan_literature_audit/melanoma_pruning_patient_scores.tsv. The matching table r3m4_same_cancer_pruning_clinical.tsv provides the AUCs and 3,000-resample stratified paired bootstrap intervals. The script replay_melanoma.py also accepts the full local project data directory (study matrices, reference membership and held-out folds) to reconstruct both. Van Allen's secondary expression score used for the broader panel correlations is explicitly identified in clinical_pancohort_benchmark/pancohort_patient_scores.tsv. Primary scores are used for discrimination/survival. The build-specific GENCODE v22 union-exon lengths are supplied in pan_literature_audit/gencode_v22_union_exon_lengths.tsv. The gene-length table can be rebuilt with gencode_union_lengths.py gencode.v22.annotation.gtf.gz lengths.tsv (GENCODE human release 22, https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_22/gencode.v22.annotation.gtf.gz; input SHA-256 c302e7815598fb39f93cbf233bd78aedfc8e2c1fc61eda31c79b43d419bb8259). In a full project checkout, prepare_boot_inputs.py PROJECT_ROOT bootstrap_inputs.npz reconstructs the bootstrap input archive. Older phase scripts and their data conventions are retained for reconstructing earlier steps; the nc_revision directory and accompanying Source data.zip define the current manuscript results.

## Additional checks

Run the following command from the same sigorigin root, using a new work directory. This step also verifies the source archive checksums. See the [validation guide](validation/README.md) for a list of recomputed quantities, input requirements and optional R fitting.

    python analysis/nc_revision/validation/replay.py "Source data.zip" work --extended

For selective rendering append `--select 3 S17 S20` to the figure command. Font availability and hinting differ by panel to preserve the archived typography. The supplied scripts use Arial where present in Figures 1, 3 and 4 and Supplementary Figure 20. Liberation Sans is used in the other figures.
