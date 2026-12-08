# Reproduce the four tumor cohort analyses

Use Python 3.11 or later with numpy, pandas, scipy, h5py and requests, plus R and its Matrix package. The two RDS files can be read using Matrix and native R attribute access. The original Seurat package is unnecessary. Save at least 45 GB for the input data, downloads and temporary files.

From this directory, run the following command with a data directory of your choice.

```sh
python replay.py --data-dir "/path/to/tumor-attribution-data"
```

The fetch stage downloads the precisely versioned LuCA H5AD in pinned_czi_assets.json, the GSE267718 tumor molecule matrices, GSE159115 sample metadata and counts and the two KU Leuven RDR expression objects. It checks the melanoma files against the repository MD5 checksums. The frozen 15,530-symbol universe in paired_background_genes.txt derives from the original manuscript's phase3/score_bridge/lineage_profiles.npz, array genes. All analyses work outside the historical project layout.

Partial replay with already downloaded inputs uses `--stage analyze`. To regenerate and verify only the cross-study compendium from the patient-level tables, use `--stage combine`. The combined primary table and coverage table are four_cancer_patient_sources.tsv and four_cancer_coverage.tsv. The NSCLC rank-score contributions are in lung_extended_UKIM_rank_attribution.tsv.

Data release sources include [LuCA](https://luca.icbi.at/), [Tran bladder GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE267718), [Zhang ccRCC GEO](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE159115) and [Pozniak melanoma RDR](https://doi.org/10.48804/GSAXBN). Individual licensing terms apply to the source datasets.

The additional score tables for the three gate-defined cohorts are bladder_marker_rank.tsv, renal_GSE159115_marker_rank.tsv and melanoma_BT_marker_rank.tsv. The frozen background is intersected with measured symbols per platform. Both unassigned and conflicting groups enter all reconstructions.
## Optional independent renal atlas

The six-patient complete-library sensitivity analysis in GSE242299 uses the following additional commands, with the same NEUTIFN_ATTRIBUTION_DATA environment variable pointing to your chosen data directory. It requires an additional 15 GB of disk.

```sh
python fetch_vilnius.py
python vilnius.py
python verify_vilnius.py
```

The verifier writes a full cross-library fingerprint matrix, renal_Vilnius_concordance.json and strict donor results in renal_Vilnius_verified_patient_sources.tsv and renal_Vilnius_verified_rank_sources.tsv. The current public files produce PARTIAL and return exit code 2, reflecting an incomplete T2_1 file and a T3_1 discordance. The whole-donor inclusion rule excludes P2 and P3 from the independently corroborated result. Author-annotation sensitivity tables retain all eight donors.
