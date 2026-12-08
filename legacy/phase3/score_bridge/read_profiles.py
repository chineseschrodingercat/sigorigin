"""Read the complete common transcriptome for author-annotated matched cells."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import re
import sys
import tarfile

import anndata
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase2/attribution"))
from estimate_sources import CRC_LABEL, IFN, LUNG_LABEL, SOURCE_SC, SRC, as_column, human_libraries

PAIRED = ROOT / "phase1/paired"
GROUPS = ["Neutrophil", "myeloid", "T_NK", "B", "epithelial", "stroma", "other"]
MANIFEST = PAIRED / "comparator_panel_sources.tsv"


def crc_profiles(genes, persons, h5):
    obs = h5["obs"]
    patients = as_column(obs["patient_id"])
    tissues = as_column(obs["sample_type"])
    celltype = as_column(obs["cell_type"])
    mapping = {**CRC_LABEL, "Neutrophil": "Neutrophil"}
    classes = np.array([mapping.get(label, "other") for label in celltype])
    include = np.isin(patients, sorted(persons)) & np.isin(tissues, ["blood", "normal", "tumor"])
    keys = sorted(set(zip(patients[include], tissues[include], classes[include])))
    lookup = {key: i for i, key in enumerate(keys)}
    index = np.full(len(patients), -1)
    index[include] = [lookup[k] for k in zip(patients[include], tissues[include], classes[include])]
    source = anndata.io.sparse_dataset(h5["layers/counts"])
    ref = {gene: i for i, gene in enumerate(as_column(h5["var/GeneSymbol"]))}
    columns = [ref[g] for g in genes]
    sums = np.zeros((len(keys), len(genes)), dtype=np.int64)
    sizes = np.bincount(index[include], minlength=len(keys))
    for start in range(0, len(patients), 4096):
        codes = index[start:start+4096]
        active = np.flatnonzero(codes >= 0)
        if len(active) == 0:
            continue
        block = source[start:start+4096][active][:, columns].astype(np.int64)
        indicator = csr_matrix((np.ones(len(active), dtype=np.int64), (codes[active], np.arange(len(active)))),
                               shape=(len(keys), len(active)))
        sums += (indicator @ block).toarray()
    return {("CRC", *key): (row, int(n)) for key, row, n in zip(keys, sums, sizes, strict=True)}


def lung_library(member, metadata, genes):
    lookup = {}
    for row in metadata.itertuples(index=False):
        coarse = "epithelial" if re.fullmatch(r"Patient\d+-specific", str(row.original_lineage)) else LUNG_LABEL.get(row.original_lineage, "other")
        lookup[row.Barcode.encode()] = ("NSCLC", row.patient, row.tissue, coarse)
    expected = len(lookup)
    assert expected == len(metadata)
    sums = defaultdict(lambda: np.zeros(len(genes), dtype=np.int64))
    sizes = Counter()
    with tarfile.open(SRC / "GSE127465_RAW.tar") as archive, gzip.GzipFile(fileobj=archive.extractfile(member)) as data:
        header = data.readline().decode().strip().split("\t")
        assert header[0] == "barcode" and len(set(header)) == len(header)
        position = {g: i for i, g in enumerate(header[1:])}
        columns = np.array([position[g] for g in genes])
        for line in data:
            barcode, _, counts = line.partition(b"\t")
            key = lookup.pop(barcode, None)
            if key is None:
                continue
            values = np.fromstring(counts, dtype=np.int64, sep="\t")
            assert len(values) == len(header) - 1
            sums[key] += values[columns]
            sizes[key] += 1
    assert len(lookup) == 0 and sum(sizes.values()) == expected
    return {key: (value, sizes[key]) for key, value in sums.items()}


def lung_profiles(genes, persons, metadata, members):
    selected = metadata[metadata.patient.isin(persons)]
    tasks = []
    for library, group in selected.groupby("Library"):
        member, = [name for name in members if re.search(f"_human_{library}_raw", name)]
        tasks.append((member, group, genes))
    out = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for part in pool.map(lambda args: lung_library(*args), tasks):
            for key, (profile, count) in part.items():
                before = out.get(key)
                out[key] = (before[0] + profile, before[1] + count) if before else (profile, count)
    return out


def validate(profiles, genes):
    original = pd.read_csv(PAIRED / "lineage_counts.tsv", sep="\t")
    columns = [genes.index(g) for g in IFN]
    for key in sorted(set(k[:3] for k in profiles)):
        cohort, person, tissue = key
        source = original[(original.cohort == cohort) & (original.patient == person) & (original.tissue == tissue)]
        parts = [(r, n) for k, (r, n) in profiles.items() if k[:3] == key]
        neut, neut_cells = profiles[(*key, "Neutrophil")]
        author_neut = source[source.lineage == "Neutrophil"]
        assert sum(n for _, n in parts) == source.cells.sum()
        assert neut_cells == author_neut.cells.sum()
        assert np.array_equal(np.sum([r[columns] for r, _ in parts], axis=0), source[IFN].sum().values), key
        assert np.array_equal(neut[columns], author_neut[IFN].sum().values), key


if __name__ == "__main__":
    manifest = pd.read_csv(MANIFEST, sep="\t")
    selected = {c: set(d.patient) for c, d in manifest.groupby("cohort")}
    assert {kind: len(ids) for kind, ids in selected.items()} == {"CRC": 11, "NSCLC": 5}
    metadata, members, lung_genes = human_libraries()
    with h5py.File(SOURCE_SC, "r") as handle:
        counts = Counter(as_column(handle["var/GeneSymbol"]))
        genes = sorted(g for g in lung_genes if counts[g] == 1 and re.fullmatch(r"[A-Za-z][A-Za-z0-9.\-]*", g))
        assert set(IFN) <= set(genes)
        profiles = crc_profiles(genes, selected["CRC"], handle)
    profiles.update(lung_profiles(genes, selected["NSCLC"], metadata, members))
    actual_samples = {key[:3] for key in profiles}
    expected_samples = {(cohort, person, tissue)
                        for cohort, people in selected.items() for person in people
                        for tissue in (["blood", "normal", "tumor"] if cohort == "CRC" else ["blood", "tumor"])}
    assert actual_samples == expected_samples
    validate(profiles, genes)
    keys = sorted(profiles)
    np.savez_compressed(HERE / "lineage_profiles.npz", keys=np.asarray(keys), genes=np.asarray(genes),
                        counts=np.vstack([profiles[k][0] for k in keys]), cells=np.array([profiles[k][1] for k in keys]))
    print(f"Validated {len(keys)} lineage profiles, {len(genes)} common genes, {sum(v[1] for v in profiles.values()):,} cells.")
