# sigorigin

Use `sigorigin audit` to assess a gene list against a seven-lineage reference, or `sigorigin bulk-audit` to estimate composition from a bulk expression matrix. The default estimator is `median_ratio`. The alternative is `nnls`. The reference includes nine cancers and blood specimens. For cancer-excluded predictions see [the held-out replay](../../analysis/nc_revision/README.md).

## Reading a result

The color reflects the estimated molecular share of the named lineage. The default thresholds are descriptive.

| Tier | Estimated share |
|---|---|
| GREEN | At least 50% |
| AMBER | At least 20% and below 50% |
| RED | Below 20% |
| UNKNOWN | Missing or nonfinite |

The leading lineage has the largest contribution to the rank score. Several other lineages can together contribute more, even when the named lineage leads. A proposed core list requires an independent check of the intended state or perturbation. Use `gate-sim` to examine changes in the evaluation unit when comparing group contrasts with response in individual patients.

The toolkit evaluates a specified list. Composition estimates can be supplied separately. It does not assign purified expression profiles to individual samples or infer treatment benefit.

## Quick Start

```bash
# 1. Audit any signature and generate a self-contained HTML audit card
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
