# `sigorigin` — Pre-Deployment Provenance, Zero-scRNA Bulk Audit, Pruning & Simulation-Bias Gate

`sigorigin` is a lightweight, MIT-licensed Python toolkit implementing the two-axis pre-deployment validation standard for translating single-cell-derived gene signatures into bulk tumor RNA-seq biomarkers:

- **Axis 1 — Cellular Provenance & Equation (1) Traffic-Light Standard (`sigorigin audit`)**:
  Uses a compact **16.1 MB** pre-computed pan-cancer reference bundle (20,856 genes × 7 lineages summarized across **145 solid tumors [112 primary + 33 metastatic] spanning 9 cancer types + 16 paired blood specimens**—with `SingleR 2.16.0` PDAC/bladder annotation—compact `uint8` patient-level within-parent midrank tables for state-correlation screening, plus **889 DepMap 24Q4 pure epithelial cancer cell lines**) to compute Eq. (1) molecular shares (with proper normalized denominator when $\sum_k f_k < 1$ and exact `compute_reference_R` training parity), relative expression density $R_c$, required 50% threshold $R_{50} = (1 - f_c)/f_c$, and exact 7-lineage Shapley attribution in **< 1 second**.
  - **GREEN** ($\widehat{\mathrm{Share}}_c \ge 50\%$, $\Omega_c \ge 1.0$): Named-lineage provenance supported for bulk interpretation (exact $f_c$ PPV 95.0%, 19 FP / 1.1% severe across 1,260 out-of-cancer LOCO evaluations; 1,260/1,260 exact parity between software and manuscript; distinct from within-lineage state preservation and clinical predictive validity).
  - **AMBER** ($20\% \le \widehat{\mathrm{Share}}_c < 50\%$): Mixed provenance; verify target-cancer lineage abundance or apply fidelity-guided pruning with within-parent correlation screening.
  - **RED** ($\widehat{\mathrm{Share}}_c < 20\%$): Named-lineage bulk attribution unsupported (87.4% non-faithful, 69.2% severe); check pruning eligibility or route to whole-blood RNA profiling (when blood RNA verdict is GREEN), lineage-gated flow cytometry, spatial profiling, or validated compartment-level deconvolution (mixed-origin scores may still act as empirical correlates without supporting lineage-specific mechanistic claims).
- **Zero-scRNA Bulk Calibration (`sigorigin bulk-audit`)**:
  When target-cancer single-cell data are unavailable, estimates median target lineage RNA fractions $\hat{f}_c$ directly from a user's bulk expression matrix via cross-platform `median_ratio` (default; calibrated on 8,620 TCGA solid tumors with cancer-excluded references: 22-carcinoma leukocyte $\rho = +0.597$ on length-normalized TPM / $+0.620$ on RSEM-CPM vs `quanTIseq 1.22.0` $+0.555/+0.491$ and `EPIC 1.1.7` $+0.370/+0.180$, while explicitly bounded to epithelial carcinomas since `quanTIseq` $+0.655$ and `EPIC` $+0.461$ outperform on 7 unseen non-epithelial cancers; LOCO AUC 0.904; zero-artifact L2CO cross-cancer ranking 0.885 across 36 pairs and 0.912 across 21 non-PDAC/bladder pairs vs 0.500 universal chance) or row-scaled `nnls` (LOCO AUC 0.909; prospective switchers 0.845; matched physical bulk BRCA24 feasibility AUC 0.930 NNLS / 0.897 median-ratio vs 0.942 exact scRNA and 0.971 universal). Target scRNA $f_c$ (exact LOCO AUC 0.937) remains preferred whenever available.
- **Fidelity-Guided Pruning & Within-Parent Correlation Screen**:
  Identifies cross-lineage contaminant genes ($R \ge 3\times$, $\ge 5$ genes), runs the exact within-cancer patient-level midrank correlation screen matching the paper ($\rho_{\text{drop}} \ge 0.30$ and anchor-controlled $\rho_{\text{part}} \ge 0.50$, 22/22 exact CLI-to-paper parity reporting `PASS`, `WARN_COLLAPSE`, or `NOT_EVALUABLE`), and flags panels lacking a viable core (`UNRESCUABLE_STILL_RED` / `UNRESCUABLE_NO_CORE`). Passing the correlation screen is a necessary heuristic check—always verify retention of canonical target-pathway genes.
- **Axis 2 — Evaluation-Unit & Simulation-Bias Gate (`sigorigin gate-sim`)**:
  Evaluates outcome-blind patient-level ROC AUC with stratified bootstrap 95% CI, Welch $z$, theoretical Eq. (2) group-simulation distortion $\Phi(z)$, and inter-gene covariance variance shrinkage $\sqrt{1 + (m-1)\bar{r}}$.

## Quick Start

```bash
# 1. Audit any signature in < 1 second and generate a self-contained HTML audit card:
sigorigin audit \
  --name "NeutIFN-15" \
  --parent Neutrophil \
  --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 \
  --out-html neutifn15_audit_card.html

# 2. Zero-scRNA bulk mode directly from a bulk expression matrix (--estimator median_ratio [default] or nnls):
sigorigin bulk-audit \
  --bulk-expr cohort_tpm.tsv \
  --estimator median_ratio \
  --parent T_NK \
  --genes-file my_genes.txt \
  --out-html bulk_audit.html

# 3. Standalone Axis 2 evaluation-unit & Eq. (2) simulation-bias audit:
sigorigin gate-sim \
  --expr cohort_tpm.tsv \
  --labels cohort_response.tsv \
  --genes-file my_genes.txt \
  --log-transform \
  --out-json gate_sim.json
```

## Python API

```python
from sigorigin import ReferenceAtlas, audit_statistical_gate, render_html_card

atlas = ReferenceAtlas()
res = atlas.audit_signature(genes=["CD3D", "CD3E", "CD3G", "CD2", "CD5"], parent_lineage="T_NK", signature_name="T_anchor")
print(res["overall_traffic_light"], res["recommendation"])
```
