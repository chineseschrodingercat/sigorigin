"""Bridge clinical rank scoring to physical tumor and sorted aliquots."""
from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase1/paired"))
from compare_panels import source_panels

GENES = set(np.load(HERE / "lineage_profiles.npz")["genes"])
PANELS = source_panels()
STANFORD_GATES = {"Ep": "epithelial", "CD10": "fibroblast", "CD31": "endothelial", "CD45": "immune", "Bulk": "bulk"}
GEO_LABELS = {"Malignant": "epithelial", "Fibroblast": "fibroblast", "Endothelial": "endothelial", "Pan immune": "immune", "Bulk": "bulk"}
UCSF_GATES = {"tumor_epcam": "epithelial", "Myeloid": "myeloid", "Tcell": "Tconv", "Treg": "Treg", "Live": "bulk"}


def scores(matrix, genes):
    assert matrix.index.is_unique and matrix.columns.is_unique and np.isfinite(matrix.to_numpy()).all()
    assert set(PANELS["NeutIFN15"]) <= set(genes)
    rank = matrix.loc[genes].rank(axis=0, method="average", pct=True)
    return pd.DataFrame({p: rank.loc[[g for g in panel if g in rank.index]].mean()
                         for p, panel in PANELS.items()})


def stanford():
    matrix = pd.read_csv(HERE / "GSE111907_processed_data.txt.gz", sep="\t", index_col=0).filter(regex=r"^T\d+_", axis=1)
    rows = []
    for column in matrix.columns:
        label = re.fullmatch(r"(T\d+)_(Ep|CD10|CD31|CD45|Bulk)(?:_rerun(\d+))?", column)
        assert label, column
        rows.append([column, label[1], STANFORD_GATES[label[2]], int(label[3] or 0)])
    data = pd.DataFrame(rows, columns=["library", "patient", "gate", "rerun"]).set_index("library")
    soft = (HERE / "GSE111907_samples.soft").read_text(encoding="utf-8").split("^SAMPLE = ")[1:]
    geo = Counter()
    for section in soft:
        patient = re.search(r"!Sample_characteristics_ch1 = patient id: ([^\n]+)", section)[1]
        population = re.search(r"!Sample_characteristics_ch1 = population: ([^\n]+)", section)[1]
        if population in GEO_LABELS:
            geo[(patient, GEO_LABELS[population])] += 1
    assert Counter(zip(data.patient, data.gate)) == geo
    out = {}
    for name, genes in {"assay": sorted(matrix.index), "common_with_single_cell": sorted(GENES & set(matrix.index))}.items():
        daily = data.join(scores(matrix, genes), validate="one_to_one")
        out[(name, "all_technical_repeats_averaged")] = daily.groupby(["patient", "gate"])[list(PANELS)].mean().unstack()
        first = daily.sort_values("rerun").drop_duplicates(["patient", "gate"])
        out[(name, "original_library_preferred")] = first.set_index(["patient", "gate"])[list(PANELS)].unstack()
    return out


def ucsf():
    data_path = ROOT / "phase2/external/tumor_bulk_sources"
    matrices = {name: pd.read_csv(next(data_path.glob(f"GSE184398_pancan_all_pc_genes_{code}_TPM_*")), sep="\t", index_col=0)
                for code, name in UCSF_GATES.items()}
    matrices = {name: matrix.loc[matrix.index.notna() & ~matrix.index.duplicated(keep=False)]
                for name, matrix in matrices.items()}
    available = set.intersection(*(set(x.index) for x in matrices.values()))
    out = {}
    for name, genes in {"assay": sorted(available), "common_with_single_cell": sorted(GENES & available)}.items():
        sample_scores = pd.concat({gate: scores(matrix, genes) for gate, matrix in matrices.items()}, axis=1).swaplevel(axis=1)
        id_table = sample_scores.index.to_series().str.extract(r"^(IPI[A-Z]+\d+)\.T(\d+)$")
        assert id_table.notna().all().all()
        for panel in PANELS:
            table = sample_scores[panel].assign(patient=id_table[0], lesion=id_table[1].astype(int))
            for label, present in {"three_gates": ["bulk", "epithelial", "myeloid"], "five_gates": list(UCSF_GATES.values())}.items():
                sample = table.dropna(subset=present).sort_values(["patient", "lesion"]).drop_duplicates("patient")
                sample = sample.reset_index(names="sample").set_index("patient").loc[:, present]
                assert len(sample) == (133 if label == "three_gates" else 92)
                out[(name, label, panel)] = sample
    return out


def relationships(table, cohort, universe, set_name, panel, complete):
    records = []
    generator = np.random.default_rng(20261122)
    if complete:
        table = table.dropna()
    for gate in table.columns.drop("bulk"):
        paired = table[["bulk", gate]].dropna()
        a, b = paired.to_numpy().T
        n = len(paired)
        if n < 5:
            continue
        indices = generator.integers(n, size=(4000, n))
        rank_a = rankdata(a[indices], axis=1) - (n+1)/2
        rank_b = rankdata(b[indices], axis=1) - (n+1)/2
        denominator = np.linalg.norm(rank_a, axis=1) * np.linalg.norm(rank_b, axis=1)
        estimates = np.einsum("ij,ij->i", rank_a, rank_b)[denominator>0] / denominator[denominator>0]
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        records.append([cohort, universe, set_name, panel, complete, gate, n, float(spearmanr(a,b).statistic), lo, hi,
                        float(np.median(a)), float(np.median(b))])
    return records


if __name__ == "__main__":
    study_results = []
    for (universe, sample_rule), grouped in stanford().items():
        if universe == "assay" and sample_rule == "all_technical_repeats_averaged":
            grouped["NeutIFN15"].to_csv(HERE / "GSE111907_matched_rank_scores.tsv", sep="\t")
        for panel in PANELS:
            for complete in (True, False):
                study_results.extend(relationships(grouped[panel], "GSE111907", universe, sample_rule, panel, complete))
    for (universe, set_name, panel), grouped in ucsf().items():
        study_results.extend(relationships(grouped, "GSE184398", universe, set_name, panel, True))
    columns = ["dataset", "universe", "sample_rule", "panel", "common_patients", "gate", "patients", "rho",
               "rho_bootstrap_025", "rho_bootstrap_975", "median_rank_bulk", "median_rank_sorted"]
    result = pd.DataFrame(study_results, columns=columns)
    result.to_csv(HERE / "real_tissue_rank_associations.tsv", sep="\t", index=False)
    main = result.query("panel == 'NeutIFN15' and universe == 'assay' and common_patients and sample_rule != 'original_library_preferred'")
    print(main.round(4).to_string(index=False))
