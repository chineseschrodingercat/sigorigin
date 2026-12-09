# `sigorigin` — Pre-Deployment Provenance, Pruning & Simulation-Bias Audit for Bulk Tumor Signatures

`sigorigin` is a lightweight, self-contained Python toolkit implementing the two-axis pre-deployment validation standard for translating single-cell-derived gene signatures into bulk tumor RNA-seq biomarkers:

- **Axis 1 — Cellular Provenance & Equation (2) Traffic-Light Standard**:
  Uses a compact **6.8 MB** pre-computed pan-cancer reference bundle (20,856 genes × 7 lineages across **145 primary solid tumors spanning 9 cancer types + 16 paired blood specimens**, plus **889 DepMap 24Q4 pure epithelial cancer cell lines**) to compute exact specimen-level Eq. (2) molecular shares, relative expression density $R_c$, required 50% threshold $R_{50} = (1 - f_c)/f_c$, and exact 7-lineage Shapley attribution in **< 1 second**.
  - **GREEN** ($\mathrm{Share}_c \ge 50\%$, $\Omega_c \ge 1.0$): Deployable in direct bulk scoring (95.6% faithful across 1,260 out-of-cancer LOCO evaluations).
  - **AMBER** ($20\% \le \mathrm{Share}_c < 50\%$): Context-dependent; verify tumor purity/lineage abundance or apply fidelity-guided pruning.
  - **RED** ($\mathrm{Share}_c < 20\%$): Direct bulk scoring contraindicated (89.5% non-faithful); check pruning eligibility or use blood flow cytometry / spatial profiling / validated deconvolution.
- **Automatic Fidelity-Guided Signature Pruning**:
  Identifies cross-lineage contaminant genes and honestly distinguishes **Rescuable Impure Signatures** (`RESCUED_TO_GREEN` / `IMPROVED_TO_AMBER`) from **Structurally Unrescuable Shared-Pathway or Rare-Lineage Ceilings** (`UNRESCUABLE_STILL_RED` / `UNRESCUABLE_NO_CORE`).
- **Axis 2 — Statistical Pre-Deployment Gate (Equation 1 & Gene Covariance)**:
  Evaluates outcome-blind patient-level ROC AUC with stratified bootstrap 95% CI, Welch $z$, theoretical Eq. (1) group-simulation distortion $\Phi(z)$, and inter-gene covariance variance shrinkage $\sqrt{1 + (m-1)\bar{r}}$.

## Quick Start

```bash
# Audit any signature in < 1 second and generate an editorial HTML audit card:
sigorigin audit \
  --name "NeutIFN-15" \
  --parent Neutrophil \
  --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 \
  --out-html neutifn15_audit.html

# Combine Axis 1 (provenance) + Axis 2 (patient-level & Eq. 1 simulation-bias check):
sigorigin audit \
  --name "MySignature" \
  --parent T_NK \
  --genes-file my_genes.txt \
  --expr cohort_tpm.tsv.gz \
  --labels cohort_response.tsv \
  --log-transform \
  --out-html full_audit.html
```

## Python API

```python
from sigorigin import ReferenceAtlas, audit_statistical_gate, render_html_card

atlas = ReferenceAtlas()
res = atlas.audit_signature(genes=["CD3D", "CD3E", "CD3G", "CD2", "CD5"], parent_lineage="T_NK", signature_name="T_anchor")
print(res["overall_traffic_light"], res["recommendation"])
```
