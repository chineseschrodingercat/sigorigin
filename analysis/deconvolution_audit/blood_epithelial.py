"""Trace every CRC blood barcode mapped to the epithelial row of Figure 2d."""
import argparse
from pathlib import Path
import json
import sys

import anndata
import h5py
import numpy as np
import pandas as pd


def read_column(dataset):
    if isinstance(dataset, h5py.Group):
        codes = dataset["codes"][:]
        assert (codes >= 0).all()
        return dataset["categories"].asstr()[:][codes]
    return dataset.asstr()[:]


def main(legacy, output):
    sys.path.insert(0, str(legacy / "phase3/score_bridge"))
    from score_attribution import attribute

    output.mkdir(exist_ok=True, parents=True)
    archive = np.load(legacy / "phase3/score_bridge/lineage_profiles.npz")
    genes = pd.Index(archive["genes"])
    keys = pd.DataFrame(archive["keys"], columns=["cohort", "patient", "tissue", "lineage"])
    panel = json.loads((legacy / "phase6/inputs/gene_sets.json").read_text())["Neut_IFN15"]
    target = genes.get_indexer(panel)
    assert min(target) >= 0 and len(set(target)) == 15
    blood = keys.query("cohort == 'CRC' and tissue == 'blood'")
    epithelial_labels = ["Cancer cell", "Epithelial cell", "Tuft"]
    keratins = ["EPCAM", "KRT8", "KRT18", "KRT19"]
    marker_genes = keratins + ["PTPRC", "LST1", "CD3D"]
    with h5py.File(legacy / "phase0/single_cell/data/MUI_Innsbruck-adata.h5ad") as f:
        meta = pd.DataFrame({key: read_column(f["obs"][key]) for key in
                             ["patient_id", "sample_type", "cell_type", "cell_type_fine"]})
        selection = meta.patient_id.isin(blood.patient) & meta.sample_type.isin(["blood", "tumor"])
        var = read_column(f["var/GeneSymbol"])
        wanted = marker_genes + panel
        indices = [np.flatnonzero(var == gene).item() for gene in wanted]
        counts = anndata.io.sparse_dataset(f["layers/counts"])
        blocks = []
        for start in range(0, len(meta), 4096):
            keep = np.flatnonzero(selection.iloc[start:start + 4096].to_numpy())
            if len(keep):
                block = counts[start:start + 4096][keep][:, indices].toarray()
                assert (block >= 0).all() and np.array_equal(block, block.astype(int))
                blocks.append(pd.DataFrame(block.astype(int), index=start + keep, columns=wanted))
        cells = meta[selection].join(pd.concat(blocks), validate="1:1")
    cells["epithelial_label"] = cells.cell_type.isin(epithelial_labels)
    cells["panel_molecules"] = cells[panel].sum(axis=1)
    cells["epithelial_markers_detected"] = cells[keratins].gt(0).sum(axis=1)
    markers = []
    for (site, label), group in cells.groupby(["sample_type", "epithelial_label"]):
        for marker in marker_genes:
            markers.append([site, label, marker, len(group), (group[marker] > 0).sum(), group[marker].sum()])
        cells_positive = (group.epithelial_markers_detected >= 2).sum()
        markers.append([site, label, "at_least_two_of_four_epithelial_markers", len(group), cells_positive, None])
    pd.DataFrame(markers, columns=["tissue","epithelial_label","marker","cells","cells_positive","molecules"]
                 ).to_csv(output / "crc_marker_checks.tsv", sep="\t", index=False)
    fine = (cells[cells.epithelial_label].groupby(["patient_id", "sample_type", "cell_type", "cell_type_fine"])
            .agg(cells=("cell_type","size"), panel_molecules=("panel_molecules","sum")).reset_index())
    fine.to_csv(output / "crc_epithelial_author_labels.tsv", sep="\t", index=False)
    rows = []
    for patient, ids in blood.groupby("patient"):
        group = cells[cells.patient_id.eq(patient) & cells.sample_type.eq("blood")]
        epithelial = group[group.epithelial_label]
        assert set(epithelial.cell_type_fine) == {"Cancer cell circulating"}
        categories = ids.lineage.tolist()
        profile = archive["counts"][ids.index]
        ei = categories.index("epithelial")
        assert len(epithelial) == archive["cells"][ids.index[ei]]
        assert profile[ei, target].sum() == epithelial.panel_molecules.sum()
        assert profile[:, target].sum() == group.panel_molecules.sum()
        modified = profile.copy()
        modified[categories.index("other")] += modified[ei]
        modified[ei] = 0
        for scenario, matrix in [("as_annotated", profile), ("reassign_to_other", modified),
                                 ("exclude_blood_cancer_labels", np.where(np.arange(len(profile))[:, None] == ei, 0, profile))]:
            minimum, observed, increments, _ = attribute(matrix, target)
            share = increments / (observed - minimum)
            rows.append([patient, scenario, len(group), len(epithelial), group.panel_molecules.sum(),
                         epithelial.panel_molecules.sum(), share[ei], share[categories.index("Neutrophil")],
                         categories[np.argmax(share)], epithelial.panel_molecules.sum()/group.panel_molecules.sum()])
    out = pd.DataFrame(rows, columns=["patient","scenario","blood_cells","blood_cancer_labels","all_panel_umi",
                                      "cancer_label_panel_umi","epithelial_score_share","neutrophil_score_share",
                                      "leading_lineage","original_cancer_label_molecule_share"])
    assert len(out) == 33
    check = pd.read_table(legacy / "phase3/score_bridge/patient_lineage_score_decomposition.tsv").query(
        "cohort=='CRC' and tissue=='blood' and panel=='NeutIFN15' and universe=='common_assay_genes' and lineage=='epithelial'")
    recalculated = out[out.scenario.eq("as_annotated")].set_index("patient").loc[check.patient]
    np.testing.assert_allclose(recalculated.epithelial_score_share, check.lineage_share_of_score_above_zero)
    np.testing.assert_allclose(recalculated.original_cancer_label_molecule_share, check.lineage_share_of_panel_umi)
    out.to_csv(output / "crc_blood_epithelial_sensitivity.tsv", sep="\t", index=False)
    print(out.groupby("scenario").agg(donors=("patient","nunique"), neutrophil_median=("neutrophil_score_share","median"),
                                      blood_epithelial_median=("epithelial_score_share","median"),
                                      neutrophil_led=("leading_lineage",lambda x: x.eq("Neutrophil").sum())).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, required=True, help="Directory with original phase0 through phase7")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "data/deconvolution_audit")
    args = parser.parse_args()
    main(args.legacy_root.resolve(), args.output)
