"""Measure the two fixed signatures in non-haematological cell lines and human PDX RNA.

Run with an output directory, e.g. python analyze_models.py --output data/model_results.
Raw publisher files are cached in OUTPUT/raw. Source URLs and digests are recorded.
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import gseapy
import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr

SETS = json.loads(Path(__file__).with_name("signatures.json").read_text())
PANEL = SETS["Neut_IFN15"]
SETS["ISG_RS_disjoint"] = [gene for gene in SETS["ISG_RS"] if gene not in PANEL]
assert [len(SETS[k]) for k in ("Neut_IFN15", "ISG_RS", "ISG_RS_disjoint")] == [15, 38, 32]
FIGSHARE = "https://api.figshare.com/v2/articles/27993248/versions/1"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE183nnn/GSE183187/"
COUNT_NAME = "GSE183187_BCM_PDX_RNAseq_RSEM_ExpectedCounts.txt.gz"


def digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def download(url, path, md5=None):
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".partial")
        with requests.get(url, stream=True, timeout=(20, 180)) as r, temp.open("wb") as handle:
            r.raise_for_status()
            for block in r.iter_content(2**20):
                handle.write(block)
        if md5 and digest(temp, "md5") != md5:
            raise ValueError(f"Checksum failure for {path.name}")
        temp.replace(path)
    if md5 and digest(path, "md5") != md5:
        raise ValueError(f"Checksum failure for {path.name}")
    return {"name": path.name, "url": url, "sha256": digest(path), "bytes": path.stat().st_size}


def depmap_files(raw):
    release_file = raw / "figshare.json"
    if release_file.exists():
        article = json.loads(release_file.read_text())
    else:
        pub = requests.get(FIGSHARE, timeout=30)
        pub.raise_for_status()
        article = pub.json()
        release_file.write_text(json.dumps(article, indent=2))
    assert article["doi"] == "10.25452/figshare.plus.27993248.v1"
    wanted = {"Model.csv", "OmicsExpressionProteinCodingGenesTPMLogp1.csv"}
    files = [f for f in article["files"] if f["name"] in wanted]
    assert len(files) == 2
    return [download(f["download_url"], raw / f["name"], f["computed_md5"]) for f in files]


def analyze(data, meta, name, unit, out):
    """Input contains log2(1 + TPM or CPM) and one column per verified model."""
    assert data.columns.equals(meta.index) and data.columns.is_unique
    assert np.isfinite(data.values).all() and data.min().min() >= 0
    assert data.index.is_unique and set().union(*SETS.values()) <= set(data.index)
    data = data.loc[data.max(axis=1) > data.min(axis=1)]
    assert set().union(*SETS.values()) <= set(data.index)
    calc = gseapy.gsva(data=data, gene_sets=SETS, kcdf="Gaussian", weight=1, mx_diff=True,
                       abs_rnk=False, min_size=1, max_size=500, threads=4, outdir=None)
    score = calc.res2d.pivot(index="Name", columns="Term", values="ES").astype(float)
    score = score.loc[meta.index]
    target = data.loc[PANEL].T
    detection = target.ge(1)
    result = meta.join(score)
    result["mean_panel_log2p1"] = target.mean(axis=1)
    result["panel_genes_ge_1"] = detection.sum(axis=1)
    result["panel_genes_gt_0"] = target.gt(0).sum(axis=1)
    result.to_csv(out / f"{name}_model_scores.tsv", sep="\t", index_label="model")
    by_gene = pd.DataFrame({"models": len(target), "n_ge_1": detection.sum(),
                            "fraction_ge_1": detection.mean(), "n_gt_0": target.gt(0).sum(),
                            "median_log2p1": target.median()})
    by_gene.to_csv(out / f"{name}_detection.tsv", sep="\t", index_label="gene")
    q = [0, 0.25, 0.5, 0.75, 1]
    summary = {
        "models": len(result), "variable_background_genes": len(data), "expression_unit": unit,
        "panel_genes_ge_1_min_q1_median_q3_max": result.panel_genes_ge_1.quantile(q).tolist(),
        "all_15_ge_1": int(detection.all(axis=1).sum()),
        "all_15_gt_0": int(target.gt(0).all(axis=1).sum()),
        "GSVA_min_q1_median_q3_max": result.Neut_IFN15.quantile(q).tolist(),
        "mean_panel_log2p1_min_q1_median_q3_max": result.mean_panel_log2p1.quantile(q).tolist(),
        "rho_ISG_RS": float(spearmanr(score.Neut_IFN15, score.ISG_RS).statistic),
        "rho_ISG_RS_disjoint": float(spearmanr(score.Neut_IFN15, score.ISG_RS_disjoint).statistic),
        "gene_detection_fraction_ge_1_min_max": [by_gene.fraction_ge_1.min(), by_gene.fraction_ge_1.max()],
        "GSEApy": gseapy.__version__,
    }
    if "OncotreeLineage" in meta:
        summary["lineages"] = int(meta.OncotreeLineage.nunique())
        group = result.groupby("OncotreeLineage", sort=True)
        within = []
        for lineage, rows in group:
            n = len(rows)
            within.append({"lineage": lineage, "models": n, "median_Neut_IFN15": rows.Neut_IFN15.median(),
                           "rho_disjoint_n_ge_5": spearmanr(rows.Neut_IFN15, rows.ISG_RS_disjoint).statistic
                           if n >= 5 else np.nan})
        pd.DataFrame(within).to_csv(out / "depmap_by_lineage.tsv", sep="\t", index=False)
        donor = result.groupby("PatientID")[["Neut_IFN15", "ISG_RS_disjoint"]].median()
        summary["known_donors"] = len(donor)
        summary["models_with_unknown_donor"] = int(meta.PatientID.isna().sum())
        summary["rho_donor_medians_disjoint"] = float(donor.corr(method="spearman").iloc[0, 1])
    return summary


def depmap(raw, out):
    files = depmap_files(raw)
    models = pd.read_csv(raw / "Model.csv", index_col="ModelID")
    expr = pd.read_csv(raw / "OmicsExpressionProteinCodingGenesTPMLogp1.csv", index_col=0)
    assert models.index.is_unique and expr.index.is_unique and expr.index.isin(models.index).all()
    info = models.loc[expr.index, ["CellLineName", "ModelType", "OncotreeLineage", "OncotreePrimaryDisease", "PatientID"]].copy()
    excluded = np.select(
        [info.ModelType.ne("Cell Line"), info.OncotreeLineage.isin(["Lymphoid", "Myeloid", "B lymphoblast"]),
         info.OncotreePrimaryDisease.eq("Non-Cancerous"), info.OncotreeLineage.isna() | info.OncotreePrimaryDisease.isna()],
        ["not a cell line", "haematological lineage", "non-cancerous", "missing lineage or disease"], default="included")
    info["status"] = excluded
    info.to_csv(out / "depmap_model_selection.tsv", sep="\t", index_label="ModelID")
    info = info[info.status.eq("included")].drop(columns="status")
    expr = expr.loc[info.index].T
    symbols = expr.index.str.extract(r"^(.*) \(\d+\)$", expand=False)
    assert symbols.notna().all()
    expr.index = symbols
    dup = set(expr.index[expr.index.duplicated()])
    assert dup.isdisjoint(set().union(*SETS.values()))
    expr = expr.groupby(level=0, sort=False).mean()
    stats = analyze(expr, info, "depmap", "log2(1+TPM)", out)
    stats["input_models"] = len(excluded)
    stats["selection_flow"] = pd.Series(excluded).value_counts().to_dict()
    stats["input_duplicate_symbols"] = sorted(dup)
    return files, stats


def pdx(raw, out):
    soft_name = "GSE183187_family.soft.gz"
    files = [download(GEO + "suppl/" + COUNT_NAME, raw / COUNT_NAME),
             download(GEO + "soft/" + soft_name, raw / soft_name)]
    raw_counts = pd.read_csv(raw / COUNT_NAME, sep="\t", index_col=0)
    with gzip.open(raw / soft_name, "rt") as handle:
        blocks = re.split(r"\^SAMPLE = ", handle.read())[1:]
    included = {}
    for block in blocks:
        title = re.search(r"^!Sample_title = (.+)$", block, re.MULTILINE)[1].strip()
        if not title.startswith("Patient Derived Xenograft model "):
            continue
        model = title.removeprefix("Patient Derived Xenograft model ")
        assert model not in included
        assert "Xenome v1.0.1" in block and "hg38 and mm10 reference genomes respectively" in block
        assert "!Sample_characteristics_ch1 = treatment: untreated" in block
        subtype = re.search(r"^!Sample_characteristics_ch1 = tumor subtype: (.+)$", block, re.MULTILINE)[1].strip()
        included[model] = {"GSM": block.splitlines()[0], "subtype": subtype}
    meta = pd.DataFrame.from_dict(included, orient="index")
    selection = pd.DataFrame(index=raw_counts.columns.union(meta.index))
    selection["present_in_count_matrix"] = selection.index.isin(raw_counts.columns)
    selection["verified_untreated_PDX_GSM"] = selection.index.isin(meta.index)
    selection.join(meta).to_csv(out / "pdx_model_selection.tsv", sep="\t", index_label="model")
    meta = meta.loc[meta.index.isin(raw_counts.columns)].sort_index()
    c = raw_counts.loc[:, meta.index].groupby(level=0, sort=False).sum()
    assert np.isfinite(c.values).all() and c.min().min() >= 0
    data = np.log2(1 + c.div(c.sum(), axis=1) * 1e6)
    stats = analyze(data, meta, "pdx", "log2(1+CPM), human RSEM expected counts", out)
    stats.update(input_columns=len(raw_counts.columns), verified_pdx_records=len(included),
                 unlinked_count_columns=int((~raw_counts.columns.isin(meta.index)).sum()))
    return files, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["both", "depmap", "pdx"], default="both")
    args = parser.parse_args()
    raw_path = args.output / "raw"
    raw_path.mkdir(parents=True, exist_ok=True)
    for key, method in [("pdx", pdx), ("depmap", depmap)]:
        if args.dataset in ("both", key):
            sources, summary = method(raw_path, args.output)
            for suffix, obj in [("sources", sources), ("summary", summary)]:
                (args.output / f"{key}_{suffix}.json").write_text(json.dumps(obj, indent=2) + "\n")
            print(key, json.dumps(summary, indent=2), flush=True)
