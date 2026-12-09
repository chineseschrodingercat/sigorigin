# Nature Communications format revision (2026-12-04)

Scripts that draw the revised display items and render the two manuscript files.
Run them from any directory; `paths.py` finds the project root (the first parent
folder that contains `data/`). Set `NEUTIFN_ROOT`, `NEUTIFN_DATA`, `NEUTIFN_FIGURES`
or `NEUTIFN_MANUSCRIPT` to use other locations.

| Script | Output | Inputs under `data/` |
|---|---|---|
| `fig1.py` | `Figure_1` (a–f) | `figure_source/clinical_reanalysis/published_vs_measured.tsv`, `patient_scores.tsv`, `figure_source/IMvigor_correlations.tsv`, `clinical_and_mechanism_audit/clinical/pretreatment_auc_and_paired_differences.tsv`, `pretreatment_random_effects.tsv` |
| `fig2.py` | `Figure_2` (a–i) | `open_group_simulation/open_group_runs.tsv`, `open_group_size_summary.tsv`, `open_patient_neutrophil.json`, the design `contrasts.tsv`, `clinical_and_mechanism_audit/mechanism/dependence_observed.tsv`, `dependence_permutation.tsv` |
| `fig6.py` | `Figure_6` (a–f) | `figure_source/Figure_4a_b_organoid_RNA.tsv`, `Figure_4c_organoid_proteins.tsv`, `clinical_and_mechanism_audit/cell_lines/depmap_model_scores.tsv`, `pdx_model_scores.tsv` |
| `sfig11.py` | `Supplementary_Figure_11` (a–c) | `clinical_and_mechanism_audit/melanoma/response_by_compartment.tsv`, `equal_cell_sensitivity.tsv`, `patient_compartment_scores.tsv` |
| `render.py` | DOCX and PDF of the main text and the Supplementary Information | the two markdown files and `figures/` in `manuscript/`, `reference.docx` |

The [figure panel index](Figure_panel_index.tsv) maps the submission displays to paths inside Source data.zip. The [IMvigor210 sample-unit notes](figure_sample_units.tsv) distinguish the published group estimate from the 298 evaluable patients in the reanalysis.

These scripts supersede `fig1.py`, `fig2.py` and `fig6.py` in `analysis/open_group_simulation/` for Figs. 1, 2 and 6.

Each figure script writes PNG (600 dpi), SVG and PDF at 180 mm width into `manuscript/figures/`.
The scripts also accept the layout obtained by extracting `Source data.zip` under `data/`
(for example `data/clinical_reanalysis/...` in place of `data/figure_source/clinical_reanalysis/...`).

`render.py` needs pandoc, python-docx and, for the PDF, LibreOffice (`soffice`) on the PATH.
The main text is rendered in the Nature Communications Word layout (double-spaced, single
column, continuous line numbers, page numbers); the Supplementary Information is single-spaced.
Placeholder passages are highlighted in yellow.

Requirements: Python 3.10+, numpy, pandas, scipy, matplotlib, python-docx.

`editing_record/` keeps the one-off scripts and text fragments that converted the 2026-12-04
manuscript sources into the present markdown files. They are a record of the edit and are not
needed to reproduce any result; the markdown files in `manuscript/` are now the sources.
