# Original NeutIFN-15 analyses

This directory contains the project's Python and R analyses, including the original blood–tumour comparison and the scripts that generated the six main and six supplementary figures in the previous manuscript release. Directory names preserve the input paths used across successive analyses. Start commands in this directory. Use a writable copy for analysis outputs.

Use Python 3.13 and a separate environment for the archived Python package versions. The R entry points use Matrix and survival. Some exploratory scripts use additional study-specific software indicated in their imports or in [METHODS.md](METHODS.md).

    python -m pip install -r requirements.txt

## Recalculate from existing analytical inputs

If you have the study's earlier reviewer code archive, restore its analytical inputs with the command below. The staging command extracts only the 103 files named in the checksum manifest, verifies their contents and uses the public code in this directory. It will report any existing file with different contents.

    python stage_replay_inputs.py /path/to/reviewer_code_archive.zip
    python phase7/analysis/source_genes.py
    python phase7/analysis/lineage_resource.py
    python phase7/analysis/capture_consequences.py
    python phase7/analysis/nuclear_spatial.py
    python phase7/analysis/group_simulation_control.py
    python phase7/analysis/resource_workbook.py

The original clinical modeling branches require the extra downloads in the following section. To regenerate the original figures after restoring the inputs and producing the required phase6 and phase7 result tables, run the scripts in order.

    python phase7/figures/fig12.py
    python phase7/figures/fig3.py
    python phase7/figures/fig4.py
    python phase7/figures/fig5.py
    python phase7/figures/fig6.py

## Reconstruct inputs from upstream studies

The original releases supply clinical expression, counts and cell annotations. Each user obtains these locally under the source study's access and reuse terms. The following commands reconstruct the IMvigor210 study counts and verify the clinical response crosswalk without a local replay archive.

    python phase7/analysis/fetch_clinical_release.py
    Rscript phase7/analysis/imvigor_release.R

The following command then computes the full measured-sample IMvigor210 AUCs and the separate reduced-background, bulk-only simulation. The full estimates are written to phase7/results/group_NB_design.json under package_full_AUC.

    python phase7/analysis/group_simulation_control.py

For the earlier portal and trial analyses, gather the public study inputs and gene lists before running the scores. The phase6 downloader verifies the listed file hashes. Additional original-study input requirements and ordering for specific branches are listed in [METHODS.md](METHODS.md). Source identifiers and checksummed URLs are stored in the corresponding acquisition scripts and manifests.

    python phase0/clinical/acquire.py
    python phase6/analysis/fetch_review_inputs.py

The repository contains analysis code and acquisition metadata. Users who start from original source releases must rebuild the study-specific derivatives before running the figures. Archived results use the original public data and gene annotations, including the public versions identified by checksum.
