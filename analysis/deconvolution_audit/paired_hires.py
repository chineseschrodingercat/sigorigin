"""Prepare Figure 2g,h inputs, verify the measured profiles, and score genuine HiRes returns."""
import argparse
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "data/deconvolution_audit"
COHORTS = {"CRC":11, "NSCLC":5}


def frame(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream, delimiter="\t"))
    if not header[1:] or len(set(header[1:])) != len(header[1:]):
        raise ValueError(f"Duplicated or missing sample keys in {path}")
    d = pd.read_table(path, index_col=0)
    if not d.index.is_unique or d.index.hasnans or d.columns.hasnans:
        raise ValueError(f"Duplicated or missing keys in {path}")
    return d


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def prepare(legacy, dest):
    dest.mkdir(exist_ok=True,parents=True)
    package = legacy / "phase7/original_pipeline_inputs"
    panel = json.loads((legacy / "phase6/inputs/gene_sets.json").read_text())["Neut_IFN15"]
    (dest / "targets.txt").write_text("\n".join(panel) + "\n",encoding="utf8")
    a = np.load(legacy / "phase3/score_bridge/lineage_profiles.npz")
    profile_ids = pd.DataFrame(a["keys"],columns=["cohort","patient","tissue","lineage"])
    old_scores = pd.read_table(legacy / "phase7/results/reference_recovery_patients.tsv").query(
        "training == 'other_cancer'").set_index(["cohort","patient","tissue"])
    manifest = []
    for cohort, n in COHORTS.items():
        original_mixture = package / f"{cohort}_paired_linear_CPM.tsv.gz"
        original_truth = package / f"{cohort}_paired_neutrophil_truth_CPM.tsv.gz"
        mixture, truth = frame(original_mixture), frame(original_truth)
        key = pd.read_table(package / f"{cohort}_paired_key.tsv").set_index("sample",verify_integrity=True)
        assert len(key) == 2*n and key.patient.nunique() == n
        assert key.groupby(["patient","tissue"]).size().unstack().eq(1).all().all()
        assert set(key.tissue) == {"blood","tumor"} and set(mixture.columns) == set(truth.columns) == set(key.index)
        assert mixture.index.equals(truth.index) and np.array_equal(a["genes"],mixture.index)
        for m in (mixture,truth):
            assert np.isfinite(m).all().all() and (m >= 0).all().all() and np.allclose(m.sum(),1e6)
        for sample,row in key.iterrows():
            select = profile_ids.cohort.eq(cohort) & profile_ids.patient.eq(row.patient) & profile_ids.tissue.eq(row.tissue)
            count = a["counts"][select].sum(axis=0)
            np.testing.assert_allclose(mixture[sample],count / count.sum()*1e6,rtol=6e-8)
            i, = profile_ids.index[select & profile_ids.lineage.eq("Neutrophil")]
            assert a["cells"][i] == row.captured_neutrophils
            neut = a["counts"][i]
            np.testing.assert_allclose(truth[sample],neut / neut.sum()*1e6,rtol=6e-8)
        # Keep the clinical and anatomical identifiers outside vendor input files.
        ids = {sample: f"S{i:03d}" for i,sample in enumerate(sorted(key.index),1)}
        vendor = dest / f"{cohort}_mixtures.tsv"
        mixture.loc[:,list(ids)].rename(columns=ids).to_csv(vendor,sep="\t",float_format="%.9g",index_label="GeneSymbol")
        key["vendor_id"] = key.index.map(ids)
        key["measured_score"] = np.log2(1+truth.loc[panel]).mean()
        key["bulk_score"] = np.log2(1+mixture.loc[panel]).mean()
        for row in key.itertuples():
            old = old_scores.loc[(cohort,row.patient,row.tissue)]
            assert np.isclose(old.observed,row.measured_score,atol=1e-7) and np.isclose(old.bulk,row.bulk_score,atol=1e-7)
        key.to_csv(dest / f"{cohort}_held_out_truth.tsv",sep="\t")
        manifest.append({"cohort":cohort,"patients":n,"mixtures":2*n,"genes":len(mixture),
                         "panel_genes":len(panel),"min_neutrophils":int(key.captured_neutrophils.min()),
                         "max_neutrophils":int(key.captured_neutrophils.max()),"upload_sha256":sha(vendor),
                         "source_mixture_sha256":sha(original_mixture),"source_truth_sha256":sha(original_truth)})
    pd.DataFrame(manifest).to_csv(dest / "input_audit.tsv",sep="\t",index=False)


def evaluate(cohort, vendor, inputs, output):
    """Use calibrated positive linear expression units as returned for the CPM mixtures."""
    key = pd.read_table(inputs / f"{cohort}_held_out_truth.tsv").set_index("vendor_id",verify_integrity=True)
    panel = (inputs / "targets.txt").read_text().splitlines()
    estimate = frame(vendor)
    if set(estimate.columns) != set(key.index):
        raise ValueError("Expected the complete sample IDs for the specified cohort")
    target = estimate.reindex(panel).loc[:,key.index].apply(pd.to_numeric,errors="raise")
    if (target < 0).any().any() or np.isinf(target).any().any():
        raise ValueError("Expected nonnegative vendor linear-expression estimates or NA")
    per_gene = target.notna().sum(axis=1)
    complete = target.notna().all(axis=0)
    key["returned_targets"] = target.notna().sum()
    key["hires_score"] = np.log2(1+target).mean(skipna=False)
    output.mkdir(parents=True,exist_ok=False)
    key.to_csv(output / "patient_scores.tsv",sep="\t",na_rep="NA")
    per_gene.rename("samples_with_estimate").to_csv(output / "coverage.tsv",sep="\t")
    summary = []
    for tissue,part in key.groupby("tissue"):
        status = "estimated"
        rho = None
        if not complete.loc[part.index].all():
            status = "incomplete panel or samples"
        elif min(part.hires_score.nunique(),part.measured_score.nunique()) < 2:
            status = "constant scores"
        else:
            rho = float(spearmanr(part.measured_score, part.hires_score).statistic)
        summary.append({"cohort":cohort,"tissue":tissue,"patients":len(part),"status":status,"spearman":rho})
    record = {"vendor_file":vendor.name,"sha256":sha(vendor),"results":summary}
    (output / "comparison.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--legacy-root",type=Path,required=True)
    p.add_argument("--input-dir",type=Path,default=DEFAULT/"paired_hires")
    e = sub.add_parser("evaluate")
    e.add_argument("--input-dir",type=Path,default=DEFAULT/"paired_hires")
    e.add_argument("--cohort",choices=list(COHORTS),required=True)
    e.add_argument("--vendor-file",type=Path,required=True,help="Actual CIBERSORTx HiRes linear neutrophil matrix")
    e.add_argument("--output",type=Path,required=True,help="New result directory")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.legacy_root.resolve(),args.input_dir)
    else:
        evaluate(args.cohort,args.vendor_file,args.input_dir,args.output)
