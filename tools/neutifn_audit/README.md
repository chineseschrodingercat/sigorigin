# Audit a biopsy signature

Install with `python -m pip install .` from this directory or pass the wheel filename to pip. Python 3.10 or later, NumPy, SciPy and pandas are required. Run `neutifn-audit demo` to see both analyses on synthetic data. All commands run locally.

## Which lineages contribute to an individual score?

```bash
neutifn-audit attribute profiles.tsv markers.tsv -o contributions.tsv
```

The tab-separated profiles table has one row per sample and lineage. Its first two identifiers are `sample` and `lineage`. Every remaining column is a gene. Supply **summed linear expression** from cells of each lineage, including the background gene universe used to rank the targets. Raw UMI sums are suitable. Cell-type averages, log-normalized values and a bulk matrix without lineage resolution do not specify this decomposition. Keep the same universe when comparing samples. A missing lineage can be added as a zero row if its measured contribution was zero. Capture bias and annotation error carry through to the results.

The marker table contains `signature` and `gene`, one row per unique gene per signature. The tool supports equally weighted, unsigned panels. With `--allow-partial` it uses the markers present in the matrix and returns the listed, available and expressed counts. A measured zero has a different meaning from a gene absent from the assay. Without the flag, missing markers raise an error.

For each specimen the target baseline sets all panel genes to zero and retains the observed nonpanel counts. Each subset of lineages restores its observed target expression. The outcome of this operation is the mean target midrank divided by the number of genes. The exact Shapley contribution averages each lineage's marginal increment across all orderings. Contributions sum to the observed rank-score increment. The output also provides the fraction of observed panel molecules, which weights genes by their RNA abundance. An undefined share is left empty. Native EcoTyper, xCell and GSVA outputs have distinct scoring rules. Runtime grows exponentially with the number of lineage groups. The exact implementation supports up to 12.

The `equal_gene_share` comparator gives each expressed marker equal weight, then averages the lineage's fraction of that marker's molecules across markers. This complements pooling all target molecules before calculating shares.

## Does separation among simulated outcome groups also appear in patients?

1. Prepare `patients.tsv` with one row per independent patient and columns `sample`, `score` and `label`. Supply a fixed outcome-blind score, or predictions obtained with honest out-of-sample evaluation. Label 1 denotes response and larger scores predict response. Use an optional `block` column to restrict exchanges to comparable patients.
2. Generate the observed and permuted designs. For **every** design, rerun all label-dependent steps of the chosen group workflow, including grouping, imputation and simulation wherever applicable. Retain the simulated profile AUC for each draw, using the same direction throughout.
3. Provide one results row per draw with headers `draw` and `group_auc`. Leave the AUC field empty for an unestimable design. The tool checks cohort membership, labels and block sizes, then reports paired AUCs and the number of permuted AUCs below 0.1 or above 0.9. Its summary on standard error gives the denominator of successful group fits. Large values in either direction after shuffling indicate sensitivity to the supplied grouping. The table cannot verify how an external fit was performed or establish clinical accuracy from simulated profiles.

```bash
neutifn-audit designs patients.tsv --permutations 199 --seed 1 -o designs.tsv
neutifn-audit compare patients.tsv designs.tsv refits.tsv -o paired_auc.tsv
```

For an automated Python workflow, call `paired, summary = audit_workflow(patients, fit_group_auc, seed=1)`. Import `audit_workflow` from `neutifn_audit`. Your `fit_group_auc(draw, labels)` function receives the draw identifier and a Series of labels indexed by sample. It refits the workflow using those labels and returns a signed group AUC, or `None` for an unestimable fit.

The executable demo uses a scalar Gaussian group-mean model with a known AUC. The manuscript's implementation using expression, group fitting and GSVA is in the [study workflow](../../analysis/open_group_simulation/README.md). The audit accepts results from any external workflow, including a licensed run when available.

The attribution kernel comes from the study's frozen `analysis/tumor_attribution/fixed_rank.py`. The [study replay](examples/replay_study.py) checks the installed package against the figure source tables and compares three source rankings with a GSVA removal experiment in the same specimens. Study data for the replay are supplied separately.
