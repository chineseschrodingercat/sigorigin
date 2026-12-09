# `sigorigin` — Pre-Deployment Provenance, Bulk-NNLS, Pruning & Simulation-Bias Audit

`sigorigin` is a lightweight, MIT-licensed Python toolkit implementing the two-axis pre-deployment validation standard for translating single-cell-derived gene signatures into bulk tumor RNA-seq biomarkers:

- **Axis 1 — Cellular Provenance & Equation (1) Traffic-Light Standard (`sigorigin audit`)**:
  Uses a compact **6.8 MB** pre-computed pan-cancer reference bundle (20,856 genes × 7 lineages across **145 primary solid tumors spanning 9 cancer types + 16 paired blood specimens**, plus **889 DepMap 24Q4 pure epithelial cancer cell lines**) to compute exact specimen-level Eq. (1) molecular shares, relative expression density $R_c$, required 50% threshold $R_{50} = (1 - f_c)/f_c$, and exact 7-lineage Shapley attribution in **< 1 second**.
  - **GREEN** ($\mathrm{Share}_c \ge 50\%$, $\Omega_c \ge 1.0$): Deployable in direct bulk scoring (PPV 95.6%, specificity 98.0%, sensitivity 53.9% across 1,260 out-of-cancer LOCO evaluations).
  - **AMBER** ($20\% \le \mathrm{Share}_c < 50\%$): Context-dependent; verify tumor purity/lineage abundance or apply fidelity-guided pruning.
  - **RED** ($\mathrm{Share}_c < 20\%$): Direct bulk scoring contraindicated (89.5% non-faithful); check pruning eligibility or use blood flow cytometry / spatial profiling / outcome-blind deconvolution.
- **Zero-scRNA Bulk-NNLS Mode (`sigorigin bulk-audit`)**:
  When target-cancer single-cell data are unavailable, estimates median target lineage RNA fractions $\hat{f}_c$ directly from a user's bulk expression matrix via row-scaled nonnegative least squares against the bundled pan-cancer six-lineage signature matrix (LOCO AUC 0.894 across 1,260 unseen-cancer tests; 0.897 on physical bulk BRCA24 RNA-seq).
- **State-Preserving Fidelity-Guided Pruning**:
  Identifies cross-lineage contaminant genes, flags potential lineage-abundance collapse via within-parent pruned-versus-dropped correlation ($\rho_{\text{drop}} < 0.30$), and transparently distinguishes rescuable cores from structurally unrescuable rare-lineage or shared-pathway ceilings (`UNRESCUABLE_STILL_RED` / `UNRESCUABLE_NO_CORE`).
- **Axis 2 — Evaluation-Unit & Simulation-Bias Gate (`sigorigin gate-sim`)**:
  Evaluates outcome-blind patient-level ROC AUC with stratified bootstrap 95% CI, Welch $z$, theoretical Eq. (2) group-simulation distortion $\Phi(z)$, and inter-gene covariance variance shrinkage $\sqrt{1 + (m-1)\bar{r}}$.

## Quick Start

```bash
# 1. Audit any signature in < 1 second and generate a self-contained HTML audit card:
sigorigin audit \
  --name "NeutIFN-15" \
  --parent Neutrophil \
  --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 \
  --out-html neutifn15_audit.html

# 2. Zero-scRNA bulk-NNLS mode directly from a bulk expression matrix:
sigorigin bulk-audit \
  --bulk-expr cohort_tpm.tsv \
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
