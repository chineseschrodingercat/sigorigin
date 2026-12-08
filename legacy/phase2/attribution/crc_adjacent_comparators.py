"""Test the three-tissue gradient with the phase-1 comparator panels and denominators."""
import h5py
import pandas as pd

from estimate_sources import HERE, PROJECT, SOURCE_SC, as_column, crc
from compare_panels import LABELS, source_panels

PAIRED = PROJECT / "phase1/paired"
phase1 = pd.read_csv(PAIRED / "comparator_panel_sources.tsv", sep="\t").query("cohort == 'CRC'")
eligible = sorted(set(phase1.patient))
mapping = pd.read_csv(PAIRED / "lineage_counts.tsv", sep="\t").query("cohort == 'CRC'")
labels = mapping[["original_lineage", "lineage"]].drop_duplicates()
labels = labels.set_index("original_lineage").lineage.to_dict()
labels_to_mmd = {"Monocyte": "Other myeloid", "Macrophage": "Other myeloid", "Dendritic cell": "Other myeloid"}

with h5py.File(SOURCE_SC, "r") as h5:
    available = set(as_column(h5["var/GeneSymbol"]))
    panels = {label: [g for g in genes if g in available] for label, genes in source_panels().items()}
    columns = sorted({g for genes in panels.values() for g in genes})
    cells = crc(h5["obs"], h5, columns, eligible, tissues=("blood", "normal", "tumor"))

cells["coarsened"] = cells.author_lineage.map({**labels, **labels_to_mmd})
assert cells.coarsened.notna().all()
metrics = []
for denominator, selected in {"all": cells, "shared_immune": cells.loc[cells.coarsened.isin(LABELS)]}.items():
    total = selected.groupby(["patient", "tissue"], observed=True)[columns].sum()
    neut = selected.loc[selected.coarsened.eq("Neutrophil")].groupby(["patient", "tissue"], observed=True)[columns].sum()
    assert total.index.equals(neut.index)
    for panel, genes in panels.items():
        share = (neut[genes].sum(axis=1) / total[genes].sum(axis=1)).unstack("tissue")
        assert share.notna().all().all() and len(share) == len(eligible)
        if panel == "NeutIFN15":
            expected = phase1.loc[(phase1.panel == panel)&(phase1.denominator == denominator)]
            verified = share.stack().rename("replicated_fraction").reset_index()
            audit = expected.merge(verified, on=["patient", "tissue"], validate="one_to_one")
            assert (audit.replicated_fraction-audit.neut_fraction).abs().max()<1e-12
        metrics.append(share.reset_index().assign(panel=panel, denominator=denominator, panel_genes=len(genes)))

data = pd.concat(metrics, ignore_index=True)
data["normal_below_blood"] = data.normal < data.blood
data["normal_below_tumor"] = data.normal < data.tumor
data.to_csv(HERE / "crc_adjacent_comparators.tsv", sep="\t", index=False)
group = data.groupby(["denominator", "panel"])
print(group[["blood", "normal", "tumor"]].median().round(4).join(group[["normal_below_blood", "normal_below_tumor"]].sum()))
