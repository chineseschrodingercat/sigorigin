"""Aggregate normalized IFN readouts from primary synovial sarcoma cultures."""
import pandas as pd

from score_tumor_sources import P, score


def main():
    prefix = "GSM3770933_SyS.drugExp_"
    meta = pd.read_csv(P / f"{prefix}cell.annotations.csv.gz")
    meta = meta.loc[meta.treatment.isin(["IFN", "CTL"])].copy()
    keys = ["cell.culture", "experiment"]
    has_both = meta.groupby(keys).treatment.transform("nunique").eq(2)
    meta = meta.loc[has_both].copy()
    assert set(meta.experiment) == {"SSexp2", "SSexp4"}
    meta["source"] = meta["cell.culture"] + "/" + meta.experiment
    meta["sample"] = meta["cell.ID"]
    meta["stim"] = meta.treatment.map({"IFN": "IFNg", "CTL": "control"})
    # SSexp2 library identifiers omit time. Published treatment description is
    # reported separately without assigning a time point from another experiment.
    meta["hours"] = meta.experiment.map({"SSexp2": "not in cell annotation", "SSexp4": "72 (IFN library label)"})
    counts = pd.read_csv(P / f"{prefix}counts.csv.gz", index_col=0, keep_default_na=False)
    assert set(meta["sample"]).issubset(counts.columns)
    _, paired, genes, audit = score("GSE131309", counts[meta["sample"]], meta)
    n_cells = meta.groupby(["source", "stim"]).size().unstack().add_prefix("n_cells_")
    paired = paired.join(n_cells, on="source")
    paired.to_csv(P / "sarcoma_primary_paired.tsv", sep="\t", index=False)
    pd.DataFrame(genes).to_csv(P / "sarcoma_primary_per_gene.tsv", sep="\t", index=False)
    print(paired[["source", "hours", "n_cells_control", "n_cells_IFNg", "NeutIFN15_control", "NeutIFN15", "NeutIFN15_delta", "Alpha88_delta"]].round(3).to_string(index=False))
    print(audit["target_gene_coverage"])


if __name__ == "__main__":
    main()
