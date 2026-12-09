"""Rank fixed NeutIFN-15 in pretreatment patient pseudobulks, then attach Table S1 outcomes."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / "data/tumor_attribution"
OUT = ROOT / "data/clinical_and_mechanism_audit/melanoma"
GENES = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
COMPARTMENTS = ["All captured", "Malignant", "Myeloid", "T/NK"]
SEED = 21122026
N_BOOT = 5000
PRIMARY_MIN_CELLS = 10


def read_matrix(path):
    x = pd.read_csv(path, sep="\t", index_col=0)
    assert x.index.is_unique and x.columns.is_unique and set(GENES) <= set(x.index)
    assert np.issubdtype(x.values.dtype, np.integer) and x.values.min() >= 0
    x.columns = pd.MultiIndex.from_tuples([(int(c.split("__")[0]), c.split("__")[1]) for c in x])
    return x


def build_scores():
    raw = pd.read_csv(OLD / "melanoma_counts_metadata.tsv.gz", sep="\t", index_col=0)
    mal = pd.read_csv(OLD / "melanoma_malignant_metadata.tsv.gz", sep="\t", index_col=0)
    labels = pd.read_csv(OLD / "melanoma_BT_lineage_assignments.tsv.gz", sep="\t", index_col="barcode")
    immune = pd.read_csv(OUT / "author_immune_metadata.tsv.gz", sep="\t", index_col="barcode")
    assert all(t.index.is_unique for t in (raw, mal, labels, immune))
    assert set(labels.index) == set(raw.index[raw['BT/OT'].eq('BT')])
    assert labels.patient.equals(raw.loc[labels.index, 'GC number'].rename('patient'))
    assert set(labels.index[labels.lineage.eq("Malignant")]) == set(mal.index[mal.Timepoint.eq("BT")])
    for table in (mal, immune):
        matched = raw.loc[table.index]
        for a, b in [('orig.ident', 'sample_ID'), ('BT/OT', 'Timepoint'), ('GC number', 'patient_ID')]:
            assert np.array_equal(matched[a], table[b])
    assert np.array_equal(raw.loc[mal.index, GENES], mal[GENES])
    immune_bt = immune[immune.Timepoint.eq("BT") & immune.lineage.notna()]
    assert not set(immune_bt.index).intersection(labels.index[labels.lineage.eq("Malignant")])
    counts_author = immune_bt.groupby(["patient_ID", "lineage"]).size()
    counts_marker = labels.groupby(["patient", "lineage"]).size()
    marker = read_matrix(OLD / "melanoma_BT_lineage_pseudobulk.tsv.gz")
    author = read_matrix(OUT / "author_immune_pseudobulk.tsv.gz")
    assert marker.index.equals(author.index)
    assert set(author.columns) == set(counts_author.index)
    assert set(marker.columns) == set(counts_marker.index)
    author_cell_sums = raw.loc[immune_bt.index, GENES].groupby([immune_bt.patient_ID, immune_bt.lineage]).sum().T
    assert np.array_equal(author.loc[GENES, author_cell_sums.columns], author_cell_sums)
    marker_cell_sums = raw.loc[labels.index, GENES].groupby([labels.patient, labels.lineage]).sum().T
    assert np.array_equal(marker.loc[GENES, marker_cell_sums.columns], marker_cell_sums)
    idx = marker.index.get_indexer(GENES)
    scores = []
    profiles = {}
    whole = marker.T.groupby(level=0).sum().T
    old_whole = pd.read_csv(OLD / "melanoma_BT_marker_rank.tsv", sep="\t").groupby("patient")["observed"].first()
    for patient in whole.columns:
        for label_source in ("author", "marker"):
            for compartment in COMPARTMENTS:
                if compartment == "All captured":
                    arr = whole[patient].to_numpy()
                    n = int((labels.patient == patient).sum())
                else:
                    use_author = label_source == "author" and compartment in ["Myeloid", "T/NK"]
                    m = author if use_author else marker
                    counts = counts_author if use_author else counts_marker
                    key = (patient, compartment)
                    arr = m[key].to_numpy() if key in m.columns else None
                    n = counts.get(key, 0)
                score = np.nan if n == 0 else rankdata(arr)[idx].mean() / len(marker.index)
                if compartment == "All captured":
                    assert np.isclose(score, old_whole.loc[patient], atol=1e-12)
                if label_source == "author" and n:
                    profiles[(patient, compartment)] = arr
                scores.append(dict(patient=patient, assignment=label_source, compartment=compartment,
                                   n_cells=n, counts_in_universe=(0 if n == 0 else int(arr.sum())),
                                   targets_detected=(0 if n == 0 else int((arr[idx] > 0).sum())), score=score))
    return pd.DataFrame(scores), raw, mal, immune, profiles, idx


def read_clinical(raw, mal, immune):
    cols = {"Sample ID": "sample", "Patient ID": "patient", "Timepoint": "timepoint",
            "Responder?": "response", "Criterion": "criterion", "Treatment": "treatment",
            "Tissue": "anatomical_site", "Library type": "technology"}
    table = pd.read_excel(OUT / "Pozniak_Table_S1.xlsx", usecols=list(cols)).rename(columns=cols)
    assert table["sample"].is_unique and table[list(cols.values())].notna().all().all()
    assert set(table.response) == {0, 1}
    assert table.groupby("patient")[["response", "criterion", "treatment"]].nunique().eq(1).all().all()
    clinical_index = table.set_index("sample")
    keys = raw[["orig.ident", "GC number", "BT/OT"]].drop_duplicates().set_index("orig.ident")
    assert set(keys.index) == set(clinical_index.index)
    assert np.array_equal(keys["GC number"], clinical_index.loc[keys.index, "patient"])
    assert np.array_equal(keys["BT/OT"], clinical_index.loc[keys.index, "timepoint"])
    for records, mapping in [(mal, {"Responders": 1, "NonResponders": 0}), (immune, {"R": 1, "NR": 0})]:
        assert np.array_equal(records.Response.map(mapping), clinical_index.loc[records.sample_ID, "response"])
    table.to_csv(OUT / "sample_key_check.tsv", sep="\t", index=False)
    before = table[table.timepoint.eq("BT")]
    return before.groupby("patient").agg(response=("response", "first"), criterion=("criterion", "first"),
                                        treatment=("treatment", "first"), n_bt_samples=("sample", "size"),
                                        baseline_sample_ids=("sample", "|".join)).reset_index()


def comparisons(r, nr):
    return (r[:, None] > nr[None, :]).astype(float) + 0.5 * (r[:, None] == nr[None, :])


def summarize(scores):
    rows = []
    diffs = []
    for source, by_source in scores.groupby("assignment", sort=False):
        designs = [("matched", 10), ("available", 10), ("matched", 1), ("matched", 20), ("matched", 50)]
        if source == "author":
            designs += [("matched_BOR_only", 10), ("matched_anti_PD1_only", 10)]
        for design, minimum in designs:
            eligible = by_source[by_source.n_cells >= minimum]
            matched = eligible.groupby("patient").size()
            if design != "available":
                eligible = eligible[eligible.patient.isin(matched[matched == len(COMPARTMENTS)].index)]
            if design == "matched_BOR_only":
                eligible = eligible[eligible.criterion.str.startswith("BOR ")]
            if design == "matched_anti_PD1_only":
                eligible = eligible[~eligible.treatment.str.contains("Ipilimumab")]
            group_boot = {}
            group_est = {}
            for compartment in COMPARTMENTS:
                x = eligible[eligible.compartment.eq(compartment)].sort_values("patient")
                r = x[x.response.eq(1)]
                nr = x[x.response.eq(0)]
                if not len(r) or not len(nr):
                    continue
                pairs = comparisons(r.score.to_numpy(), nr.score.to_numpy())
                rng = np.random.default_rng(SEED)
                i = rng.integers(len(r), size=(N_BOOT, len(r), 1))
                j = rng.integers(len(nr), size=(N_BOOT, 1, len(nr)))
                boots = pairs[i, j].mean(axis=(1, 2))
                low, high = np.quantile(boots, [0.025, 0.975])
                if min(len(r), len(nr)) == 1:
                    low, high = np.nan, np.nan
                group_est[compartment] = pairs.mean()
                group_boot[compartment] = boots
                rows.append(dict(assignment=source, design=design, minimum_cells=minimum, compartment=compartment,
                                 n=len(x), n_R=len(r), n_NR=len(nr), auc=pairs.mean(), ci025=low, ci975=high,
                                 median_score_R=r.score.median(), median_score_NR=nr.score.median(),
                                 median_cells_R=r.n_cells.median(), median_cells_NR=nr.n_cells.median(),
                                 score_cells_spearman=spearmanr(x.score, x.n_cells).statistic,
                                 patient_ids="|".join(x.patient.astype(str))))
            if design == "matched" and minimum == PRIMARY_MIN_CELLS:
                for compartment in COMPARTMENTS[1:]:
                    delta = group_boot[compartment] - group_boot["All captured"]
                    low, high = np.quantile(delta, [0.025, 0.975])
                    diffs.append(dict(assignment=source, compartment=compartment,
                                      delta_auc_vs_all=group_est[compartment] - group_est["All captured"],
                                      ci025=low, ci975=high))
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def depth_matched(scores, profiles, idx):
    """Repeated equal-UMI sampling within each compartment, using outcome-independent depths."""
    x = scores[scores.assignment.eq("author") & scores.n_cells.ge(PRIMARY_MIN_CELLS)]
    sizes = x.groupby("patient").size()
    matched = x[x.patient.isin(sizes[sizes == len(COMPARTMENTS)].index)]
    rows = []
    rng = np.random.default_rng(SEED + 1)
    for compartment, patients in matched.groupby("compartment", sort=False):
        patients = patients.sort_values("patient")
        depth = int(patients.counts_in_universe.min())
        sims = np.empty((200, len(patients)), dtype=float)
        for j, patient in enumerate(patients.patient):
            arr = profiles[(patient, compartment)]
            for i in range(len(sims)):
                draw = rng.multivariate_hypergeometric(arr, depth)
                sims[i, j] = rankdata(draw)[idx].mean() / len(arr)
        y = patients.response.to_numpy()
        aucs = np.array([comparisons(s[y == 1], s[y == 0]).mean() for s in sims])
        rows.append(dict(compartment=compartment, depth_in_common_universe=depth, n=len(y),
                         rarefaction_replicates=len(sims), median_auc=np.median(aucs),
                         technical_q025=np.quantile(aucs, .025), technical_q975=np.quantile(aucs, .975)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    scores, raw, mal, immune, profiles, idx = build_scores()
    clinical = read_clinical(raw, mal, immune)
    scores = scores.merge(clinical, on="patient", validate="many_to_one")
    assert scores.patient.nunique() == len(clinical) and len(scores) == len(clinical) * 8
    scores.to_csv(OUT / "patient_compartment_scores.tsv", sep="\t", index=False)
    stats, paired = summarize(scores)
    stats.to_csv(OUT / "response_by_compartment.tsv", sep="\t", index=False)
    paired.to_csv(OUT / "paired_contrasts.tsv", sep="\t", index=False)
    depth_matched(scores, profiles, idx).to_csv(OUT / "equal_depth_sensitivity.tsv", sep="\t", index=False)
    inputs = [OLD / k for k in ("melanoma_BT_lineage_pseudobulk.tsv.gz", "melanoma_BT_lineage_assignments.tsv.gz",
                                "melanoma_counts_metadata.tsv.gz", "melanoma_malignant_metadata.tsv.gz")]
    inputs.extend(OUT / k for k in ("Pozniak_Table_S1.xlsx", "GC_all_immune_sharing.rds", "author_immune_pseudobulk.tsv.gz"))
    hashes = {}
    for path in inputs:
        with path.open("rb") as stream:
            hashes[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, "sha256").hexdigest()
    (OUT / "input_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(stats[stats.assignment.eq("author") & stats.design.eq("matched") &
                stats.minimum_cells.eq(PRIMARY_MIN_CELLS)].to_string(index=False))
