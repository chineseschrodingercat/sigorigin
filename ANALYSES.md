# Reproducing the analyses

Start in the repository root. Extract the code archive if working offline. Keep the matching Source data.zip available as a separate file. Choose a new empty working directory for each independent run.

```bash
python -m pip install ./tools/sigorigin
python -m unittest discover -s tools/sigorigin/tests -v
python analysis/nc_revision/replay_loco.py "Source data.zip"
python analysis/nc_revision/replay_figures.py "Source data.zip" figures
python analysis/nc_revision/validation/replay.py "Source data.zip" work --extended
python analysis/fibroblast_s05_validation/verify_source_tables.py --data work/source
```

See [dependencies and figure rendering](analysis/nc_revision/README.md) and [what the replay recomputes](analysis/nc_revision/validation/README.md). The [display index](analysis/figure_index/Figure_panel_index.tsv) uses paths relative to the extracted data archive except for the identified toolkit documentation.

## Interpreting the checks

1. The toolkit tests exercise software behavior. The LOCO replay separately verifies 1,260 reference predictions. Its exact-composition branch takes the composition in the target cancer as an input. The prior and disjoint-patient comparisons assess the cost of estimating composition on different samples.
2. The catalogue, controls, study clusters and symbol resolution are recorded in the source archive. Of 20 controlled pairs, 19 used eight other cancer types and the lung neutrophil interferon pair used three. The 12 shared programs in the atlas and the 11 transferable programs in four additional series have different denominators.
3. The two tissue comparisons use 131 non-epithelial-parent lists. The pancreatic contrast has 123 paired patients. Sorted lung samples provide a separate comparison. Agreement across lists does not identify cell of origin for every specimen.
4. In nested pruning, the training data nominate 127 of 1,098 eligible list–cancer pairs. A list can recur. The earlier CLI agreement test compares classifications for 22 examples. Test-set performance and agreement between implementations are separate checks.
5. The primary reconstruction comparisons use 262 colorectal or lung pairs and 113 breast pairs after reference controls are set aside. Use the native BayesPrism estimate for this analysis. The patient bootstrap holds the fitted profiles fixed.
6. Study-level response discrimination uses 819 patients across nine studies. Open response-group simulations score group means and cannot estimate patient-level performance. The correlation analysis uses the secondary Van Allen score where indicated.

## Earlier processing stages

The directories under analysis contain original download, annotation and processing programs, often with study-specific paths and dependencies. Full regeneration from raw data requires the corresponding public study files, annotation releases and original directory layout. The current replay programs work from the derived source archive. Earlier drawing scripts, phase-specific numbers and provisional display names are retained only to trace prior processing.
