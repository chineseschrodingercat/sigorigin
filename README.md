# sigorigin

*When single-cell gene signatures lose their cellular specificity in bulk tumors*

sigorigin estimates how much of a gene list's bulk RNA comes from its named lineage. Its reference covers 145 solid tumors from nine cancers and 16 blood specimens. A high estimated share predicts which lineage leads more often than it predicts a majority of the rank score. The software also reports the contribution of each lineage to that score and evaluates how the unit of analysis affects simulated response contrasts.

[Reproduce the figures](analysis/nc_revision/README.md) · [Check the analyses](analysis/nc_revision/validation/README.md) · [Use the toolkit](tools/sigorigin/README.md) · [Trace a figure to its inputs](analysis/figure_index/Figure_panel_index.tsv)

The catalogue contains 139 published lists from 24 sources and two controls. The leave-one-cancer-out analysis tests 140 single-parent lists in nine cancers. It uses cancer-excluded references, whereas the default CLI uses the entire reference atlas. The accompanying data archive is required for manuscript replay. This repository supplies code, the toolkit reference and selected aggregate tables. Clinical records and the submission documents are excluded.

## Quick start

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

# Run automated unit and CLI integration tests
python -m unittest discover -s tools/sigorigin/tests -v
```

## Repository guide

| Location | Purpose |
|---|---|
| [Analysis guide](ANALYSES.md) | Test scope and data requirements |
| [Current analysis](analysis/nc_revision/) | Frozen input manifest, LOCO checks and figure scripts |
| [Validation](analysis/nc_revision/validation/) | Tissue contrasts, controlled filtering, donor pairs, nested pruning, reconstruction and clinical metrics |
| [Pan-cancer audit](analysis/pan_literature_audit/) | Catalogue, reference construction, composition benchmarks and earlier analysis stages |
| [Fibroblast S05](analysis/fibroblast_s05_validation/) | Cell lines, spatial assays and cohort summaries |
| [Clinical benchmark](analysis/clinical_pancohort_benchmark/) | Patient scores and paired comparisons |
| [Group simulations](analysis/open_group_simulation/) | Open response-group analysis |
| [Vendor workflow](cibersortx/) | Separate CIBERSORTx input instructions |
| [Legacy work](legacy/) | Earlier cohort and assay scripts |

## License & provenance

The MIT license applies to all original software (`sigorigin` and analysis scripts) and documentation in this repository. Upstream study datasets, primary-source reference signatures (checksums recorded in `analysis/pan_literature_audit/reference_tables/oa_sources_sha256.tsv`), external packages and licensed Stanford CIBERSORTx software retain their respective terms. The open response-group simulation isolates analytical mechanisms with open tools and includes no licensed CIBERSORTx Group or HiRes outputs.
