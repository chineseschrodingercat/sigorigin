"""Within-line differences in the response to IFN-gamma in GSE154996."""
import pandas as pd

from score_tumor_sources import P, score, series_metadata


def main():
    meta = series_metadata("GSE154996")
    perturbed = meta.loc[meta.genotypes.isin(["JAK1 KO", "JAK2 KO", "B2M KO"]), "cell line"].unique()
    meta = meta.loc[meta["cell line"].isin(perturbed) & ~meta.description.str.contains(r"\.AR\.")].copy()
    meta["line"] = meta["cell line"]
    meta["source"] = meta.line + "|" + meta.genotypes
    meta["sample"] = meta.description
    meta["hours"] = 6
    meta["stim"] = meta.treatment.map({"IFNG Control": "control", "IFNG 6hr": "IFNg"})
    assert meta.shape[0] == 28 and not meta.duplicated(["source", "stim"]).any()

    counts = pd.read_csv(P / "GSE154996_Raw_Gene_Counts_Matrix.txt.gz", sep="\t", keep_default_na=False)
    counts = counts.set_index("GeneId").filter(regex=r"\.Counts$")
    counts.columns = counts.columns.str.replace(r"\.Counts$", "", regex=True)
    _, pairs, _, _ = score("GSE154996", counts[meta["sample"]], meta)
    pairs[["line", "genotype"]] = pairs.source.str.split("|", regex=False, expand=True)
    panels = ["NeutIFN15", "Alpha88"]
    fields = [field for panel in panels for field in [panel + "_control", panel, panel + "_delta"]]
    baseline = pairs.loc[pairs.genotype.eq("wild type"), ["line", *fields]]
    comparison = pairs.loc[pairs.genotype.ne("wild type"), ["line", "genotype", *fields]].merge(
        baseline, on="line", suffixes=("_derivative", "_parent"), validate="many_to_one"
    )
    for panel in panels:
        comparison[panel + "_DiD"] = comparison[panel + "_delta_derivative"] - comparison[panel + "_delta_parent"]
    comparison = comparison.sort_values(["genotype", "line"])
    comparison.to_csv(P / "melanoma_pathway_paired.tsv", sep="\t", index=False)
    summary = comparison.groupby("genotype").agg(
        parental_lines=("line", "nunique"), median_parent_delta=("NeutIFN15_delta_parent", "median"),
        median_derivative_delta=("NeutIFN15_delta_derivative", "median"), median_did=("NeutIFN15_DiD", "median"),
        min_did=("NeutIFN15_DiD", "min"), max_did=("NeutIFN15_DiD", "max"),
        did_below_zero=("NeutIFN15_DiD", lambda x: (x < 0).sum()),
        alpha88_median_did=("Alpha88_DiD", "median"),
    )
    summary.to_csv(P / "melanoma_pathway_summary.tsv", sep="\t")
    print(comparison[["line", "genotype", "NeutIFN15_delta_parent", "NeutIFN15_delta_derivative", "NeutIFN15_DiD", "Alpha88_DiD"]].round(3).to_string(index=False))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
