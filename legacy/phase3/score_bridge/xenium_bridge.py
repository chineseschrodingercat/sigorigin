"""Trace four shared molecules in the same CRC participants in two assays."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase0/spatial"))
import analyze_spatial as spatial

PANEL = spatial.PANEL["CRC"]
PHASE1 = ROOT / "phase1/spatial/results"
EPITHELIUM = ["Cancer cell", "Epithelial cell", "Tuft"]


def eligible_regions():
    cross = spatial.CROSS.loc[spatial.CROSS.tumor_blood_min25 & spatial.CROSS.sc_patient_id.notna()]
    cross = cross.assign(bd_patient=cross.sc_patient_id.str.removeprefix("MUI_Innsbruck."))
    patients = cross.set_index("spatial_patient_id", verify_integrity=True).bd_patient
    assert patients.nunique() == len(patients) == 10
    slides = spatial.RUNS.query("tissue == 'c'").sort_values("run").drop_duplicates("patient")
    return slides[slides.patient.isin(patients.index)].assign(bd_patient=lambda rows: rows.patient.map(patients))


def record(x, n, e, patient, assay, reading, called=None):
    assert not (n & e).any() and x.sum() > 0
    total = x.sum()
    return {"patient": patient, "assay": assay, "label_rule": reading,
            "cells_in_denominator": len(x), "neutrophil_cells": int(n.sum()), "epithelial_cells": int(e.sum()),
            "panel_molecules": int(total), "neutrophil_molecules":int(x[n].sum()), "epithelial_molecules":int(x[e].sum()),
            "fraction_from_neutrophil": float(x[n].sum()/total), "fraction_from_epithelium": float(x[e].sum()/total),
            "fraction_not_given_supported_lineage": float(x[~called].sum()/total) if called is not None else np.nan}


def spatial_records(slides):
    author = spatial.crc_annotations()
    assert not author.index.duplicated().any()
    pred = pd.read_parquet(PHASE1 / "spatial_reference_calls.parquet").query("cohort == 'CRC'")
    result = []
    raw_paths = [*spatial.RAW.joinpath("CRC").rglob("*cell_feature_matrix.h5"),
                 *spatial.RAW.joinpath("CRC").rglob("matrix.mtx.gz")]
    for reg, selection in slides.groupby("region"):
        target = selection.set_index("sample_id", verify_integrity=True).bd_patient
        path, = [p for p in raw_paths if (p.parent if p.suffix == ".h5" else p.parent.parent).name == reg]
        cell, genes = spatial.read_small(path)
        assert set(PANEL) <= set(genes)
        for sample, _, _, _, frame in spatial.tissue_splits(path, cell, "CRC"):
            if sample not in target.index:
                continue
            data = pred.loc[pred["sample"].eq(sample)].set_index("cell_id", verify_integrity=True)
            assert frame.index.difference(data.index).empty and len(frame) == len(data)
            frame = frame.loc[frame.depth.ge(5) & np.isfinite(frame.x_centroid) & np.isfinite(frame.y_centroid)]
            data = data.reindex(frame.index)
            counts = frame[PANEL].sum(axis=1).to_numpy()
            author_calls = author.reindex(frame.index).astype("string").fillna("Unlinked")
            n_author = author_calls.eq("Neutrophil").to_numpy()
            e_author = author_calls.isin(EPITHELIUM).to_numpy()
            high = data.model_score.ge(.8).to_numpy()
            n_model = high & data.highest_class.eq("N").to_numpy()
            e_model = high & data.highest_class.eq("E").to_numpy()
            result.extend([record(counts, n_author, e_author, target.at[sample], "Xenium", "author", author_calls.ne("Unlinked").to_numpy()),
                           record(counts, n_model, e_model, target.at[sample], "Xenium", "IFN_blinded_model", high),
                           record(counts, n_author & n_model, e_author & e_model, target.at[sample], "Xenium", "dual_identity")])
    return result


def sequencing_records(patients):
    seq = pd.read_csv(ROOT / "phase1/paired/lineage_counts.tsv", sep="\t").query("cohort == 'CRC' and tissue == 'tumor'")
    result = []
    for patient, group in seq[seq.patient.isin(patients)].groupby("patient"):
        n = group.lineage.eq("Neutrophil").to_numpy()
        e = group.original_lineage.isin(EPITHELIUM).to_numpy()
        rec = record(group[PANEL].sum(axis=1).to_numpy(), n, e, patient, "BD_Rhapsody", "author")
        rec.update(cells_in_denominator=int(group.cells.sum()), neutrophil_cells=int(group.cells[n].sum()),
                   epithelial_cells=int(group.cells[e].sum()))
        result.append(rec)
    return result


if __name__ == "__main__":
    slides = eligible_regions()
    result = pd.DataFrame(spatial_records(slides) + sequencing_records(slides.bd_patient))
    assert len(result) == 40 and result.groupby(["assay", "label_rule"]).patient.nunique().eq(10).all()
    result["neutrophil_cell_fraction"] = result.neutrophil_cells / result.cells_in_denominator
    result["epithelial_cell_fraction"] = result.epithelial_cells / result.cells_in_denominator
    result.to_csv(HERE / "crc_xenium_BD_same_patients.tsv", sep="\t", index=False)
    result["more_epithelial_than_neutrophil"] = result.fraction_from_epithelium > result.fraction_from_neutrophil
    grouped = result.groupby(["assay", "label_rule"])
    stats = grouped[["fraction_from_neutrophil", "fraction_from_epithelium", "fraction_not_given_supported_lineage",
                     "neutrophil_cells", "epithelial_cells"]].median().join(grouped.more_epithelial_than_neutrophil.sum())
    stats.to_csv(HERE / "crc_xenium_BD_summary.tsv", sep="\t")
    shared = result[result.label_rule.eq("author")]
    measurements = ["neutrophil_cell_fraction", "epithelial_cell_fraction", "fraction_from_neutrophil", "fraction_from_epithelium"]
    agreement = []
    for measure in measurements:
        paired = shared.pivot(index="patient", columns="assay", values=measure)
        agreement.append({"readout": measure, "patients": len(paired),
                          "median_BD_Rhapsody": paired.BD_Rhapsody.median(), "median_Xenium": paired.Xenium.median(),
                          "patient_spearman": spearmanr(paired.BD_Rhapsody, paired.Xenium).statistic})
    pd.DataFrame(agreement).to_csv(HERE / "crc_xenium_BD_assay_agreement.tsv", sep="\t", index=False)
    print(stats.round(4).to_string())
