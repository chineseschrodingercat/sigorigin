# Validation from the source archive

Run from the sigorigin root. Use Python with NumPy, pandas, SciPy, scikit-learn, openpyxl, pyarrow and threadpoolctl. Figure replay also requires Matplotlib. The analysis was checked with Python 3.13.5. The base check and the extended check each take the path to Source data.zip or an already extracted source directory and a new work directory.

```bash
python analysis/nc_revision/validation/replay.py "Source data.zip" work --extended
```

The runner makes a local copy under `work/source` and verifies the SHA-256 manifest. It seeds `work/results` with the derived tables and aggregated count arrays. Scripts replace their own outputs there. The checks compare specified fields against the untouched source copy. Read `work/verification.json` and the individual logs under `work/qa`. Use `--resume` only for a partial run in the same working directory.

## What is recomputed

* The default run pools the clinical metrics, recalculates the three endpoints, reconstructs the noise series and repeats the patient-split summary. It also checks paired tissue ranks and correlations from derived contrasts, donor response scores, the nested and external counts, simulation branches and partial rank correlations from the fitted patient scores.
* `--extended` also runs the outer pruning and matched control analyses, the controlled-state and four-cohort comparisons, transfer endpoints, the source-cluster bootstrap and the joint patient bootstrap at fixed fitted profiles. The latter resamples patient rows together across lists. A fit seed is not an independent cohort.
* The three endpoints are leadership of the rank contribution, majority of that contribution and majority of the RNA. Compare `LOCO_tier_summary.tsv` with `four_endpoints.tsv`. For the 20 controlled pairs, use the atlas rows of `controlled_state_byset.tsv`. For results across all four additional series, use `pair_variants.tsv`. The four-series comparison and the paired stimulation contrast answer different questions.
* Reconstruction uses `bp_gibbs` for the native BayesPrism output. `bp_upd` is an updated-reference approximation. Use `aligned_tier` and exclude reference controls from the primary analysis. Observed tiers describe these samples and differ from prospective estimates of composition.

## Optional model refitting

The standard replay starts from patient scores and does not refit BayesPrism. For new fits use R with BayesPrism 2.2.3 and data.table. After preparing a fresh work directory, set the environment variable `SIGORIGIN_WORK` to its absolute path. From inside that directory run the worker once per cohort and seed. For example, if the work directory is immediately under sigorigin, the commands for seed 123 are

```bash
Rscript ../analysis/nc_revision/validation/bp_worker.R CRC 123
Rscript ../analysis/nc_revision/validation/bp_worker.R NSCLC_Salcher 123
Rscript ../analysis/nc_revision/validation/bp_worker.R BRCA24 123
python ../analysis/nc_revision/validation/bp_score.py 123
```

Repeat for 42531 and 20261211. The nine cohort and seed combinations are listed in `BP_fit_parameters.tsv`. The output markers prevent overwriting complete fits. The hashes in `BP_fit_checksums.tsv` record the primary and repeat fits used in the analysis. Compressed bytes may vary by platform.

## Scope

The source archive contains the derived inputs for the command above. Other modules record upstream processing from original studies. They depend on the appropriate public data, original assay annotations, optional third-party packages and project-specific paths. For those modules `SIGORIGIN_PROJECT` points to the directory containing the source data tree, and `SIGORIGIN_WORK` separates intermediate results. The runner does not download study material, train a clinical classifier, execute a licensed vendor service or recreate the entire raw-data acquisition workflow.
