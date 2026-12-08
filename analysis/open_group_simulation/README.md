# Open response-group simulation

An open implementation of the label-dependent steps of the published NeutIFN-15 response-group workflow (Benguigui et al., *Cancer Cell* 2024): immune fractions, per-group expression by nonnegative least squares, per-gene coefficients of variation, negative-binomial simulation and GSVA scoring. It is not CIBERSORTx. The results appear in Fig. 2, Supplementary Fig. 8 and Supplementary Table 6.

## Inputs

Extract the folder `open_group_designs/` from the article's *CIBERSORTx inputs* archive into `data/open_group_simulation/inputs/`. It contains the blinded linear TPM matrix of the 298 evaluable IMvigor210 patients, the 270 fixed label designs (`contrasts.tsv`, `design_membership.tsv`) and the fixed patient-level GSVA scores. LM22 is downloaded automatically on first use. Set `NEUTIFN15_ROOT` if the repository is not the project root.

## Run

```text
python validate_gsva.py      # numpy GSVA against the frozen GSEApy 1.3.2 scores
python prep.py               # LM22 fractions and fixed background genes
python run_all.py            # all 270 designs; resumable, about 40 min on two cores
python patient_neut.py       # outcome-blind patient-level neutrophil estimate
python summarize.py          # summary tables and the numbers quoted in the text
python fig1.py; python fig2.py; python fig6.py; python sfig8.py
```

Figure 1 and Figure 6 read the clinical and organoid source tables under `data/figure_source/`. Outputs are written to `data/open_group_simulation/` and `manuscript/figures/`.

| Script | Purpose |
|---|---|
| paths.py | File locations |
| gsva_np.py | Gaussian-kernel GSVA (tau 1, maximum-difference scores) |
| open_group.py | Fractions, group estimates, dispersion choices, simulation and scoring |
| prep.py, run_all.py | Fractions, background genes and the 270 designs |
| patient_neut.py | Outcome-blind patient-level neutrophil estimate |
| summarize.py | Summaries by design type, cohort size and calibration target |
| fig1.py, fig2.py, fig6.py, sfig8.py, style.py | Figures |
