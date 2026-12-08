"""Exact attribution for unsigned, equally weighted gene lists."""
import numpy as np
import pandas as pd

from ._fixed_rank import attribute


def attribute_sample(profile, signatures, *, allow_partial=False):
    """Use one lineage-by-gene DataFrame of observed, additive RNA expression."""
    if not isinstance(profile, pd.DataFrame) or not 1 <= len(profile) <= 12:
        raise ValueError("Supply a lineage-by-gene DataFrame with 1 to 12 lineages")
    if not profile.columns.is_unique or not profile.index.is_unique:
        raise ValueError("Gene and lineage identifiers must be unique")
    if any(pd.isna(x) or not str(x).strip() for x in [*profile.columns, *profile.index]):
        raise ValueError("Gene and lineage identifiers must be nonempty")
    values = profile.to_numpy(dtype=float)
    if not values.shape[1] or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Supply finite, nonnegative linear expression values")
    if not signatures:
        raise ValueError("Supply at least one signature")

    rows = []
    for name, genes in signatures.items():
        if isinstance(genes, str):
            raise ValueError("Supply a list of target genes for each signature")
        genes = list(genes)
        if not genes or any(not isinstance(g, str) or not g.strip() for g in genes) or len(set(genes)) != len(genes):
            raise ValueError(f"{name}: empty panel, invalid identifier or duplicate marker")
        indices = profile.columns.get_indexer(genes)
        present = indices[indices >= 0]
        missing = [g for g, i in zip(genes, indices) if i < 0]
        if missing and not allow_partial:
            raise ValueError(f"{name}: missing {len(missing)} target(s), including {missing[0]}")
        if len(present) == values.shape[1]:
            raise ValueError(f"{name}: supply the background genes as well as the targets")
        target_counts = values[:, present]
        gene_totals = target_counts.sum(axis=0)
        detected = gene_totals > 0
        molecular = target_counts.sum(axis=1)
        total = molecular.sum()
        equal_gene = np.full(len(values), np.nan)
        if detected.any():
            equal_gene = (target_counts[:, detected] / gene_totals[detected]).mean(axis=1)
        base = whole = gain = np.nan
        parts = np.full(len(values), np.nan)
        status = "no_coverage"
        if present.size:
            base, whole, parts, _ = attribute(values, present)
            gain = whole - base
            status = "no_increment" if gain == 0 else ("partial" if missing else "complete")
        for lineage, count, part, equal_share in zip(profile.index, molecular, parts, equal_gene):
            rows.append(dict(signature=name, lineage=lineage, listed=len(genes),
                             available=len(present), expressed=int(detected.sum()),
                             universe=values.shape[1], baseline=base, score=whole, increment=gain,
                             contribution=part, score_share=part/gain if gain > 0 else np.nan,
                             molecule_share=count/total if total else np.nan, equal_gene_share=equal_share,
                             status=status))
    return pd.DataFrame(rows)
