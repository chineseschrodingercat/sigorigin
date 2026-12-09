"""Score the outcome-blind CRC source screen using the existing clinical cohort inputs."""
from pathlib import Path
import argparse
import importlib.util
import hashlib
import os

import gseapy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT = DATA / "clinical_and_mechanism_audit/clinical"
RAW = DATA / "clinical_reanalysis/raw"
ORIGINAL = HERE.parents[1] / "clinical_reanalysis/score_cohorts.py"
spec = importlib.util.spec_from_file_location("original_cohort_scorer", ORIGINAL)
cohorts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cohorts)
PANEL9 = pd.read_table(HERE / "CRC9_entrez.tsv").symbol.tolist()
SETS = {**cohorts.SETS, "CRC_selective9": PANEL9}


def gsva(matrix, kernel="Gaussian", sets=SETS):
    matrix = matrix.loc[matrix.max(axis=1) > matrix.min(axis=1)]
    for name, panel in sets.items():
        missing = set(panel) - set(matrix.index)
        if missing:
            raise ValueError(f"{name}: missing or invariant genes {sorted(missing)}")
    print(f"GSVA {kernel}: {matrix.shape}", flush=True)
    run = gseapy.gsva(data=matrix, gene_sets=sets, kcdf=kernel, weight=1, mx_diff=True,
                      abs_rnk=False, min_size=1, max_size=500, threads=4, outdir=None)
    return run.res2d.pivot(index="Name", columns="Term", values="ES").astype(float)


def full_imvigor():
    pheno = pd.read_table(RAW / "IMvigor_348_observed_GSVA.tsv", dtype={"patient": str}).set_index("sample")
    path = DATA / "original_inputs/phase7/inputs/IMvigor_package_counts.tsv.gz"
    if not path.is_file():
        path = ROOT / "legacy/phase7/inputs/IMvigor_package_counts.tsv.gz"
    raw = pd.read_table(path)
    counts = raw.loc[:, pheno.index]
    assert len(pheno) == 348 and pheno.patient.nunique() == 347 and raw.length.gt(0).all()
    read_rate = counts.div(raw.length, axis=0)
    tpm = read_rate.div(read_rate.sum(), axis=1).mul(1e6).groupby(raw.symbol, sort=False).sum()
    return pheno, tpm, counts.groupby(raw.symbol, sort=False).sum()


def study_scores(study):
    if study == "Mariathasan":
        pheno, tpm, _ = full_imvigor()
        score = gsva(np.log2(1 + tpm)).reindex(pheno.index)
        score["patient"] = pheno.patient
        return score[pheno.source_response.isin(["CR", "PR", "SD", "PD"])].set_index("patient")
    if study in cohorts.TIGER:
        expression, records = cohorts.tiger_input(study, "PRE")
    else:
        expression, records = cohorts.cbio_input(study)
    if study == "Van Allen":
        lookup = pd.read_table(HERE / "CRC9_entrez.tsv")
        expression.rename(index={f"Entrez{r.entrez}": r.symbol for r in lookup.itertuples()}, inplace=True)
    eligible = records.loc[records.reason.eq("eligible") & records["sample"].isin(expression.columns)]
    assert eligible.patient.notna().all() and eligible["sample"].is_unique
    expression = expression.loc[:, eligible["sample"]]
    expression.columns = eligible.patient.astype(str)
    expression = expression.T.groupby(level=0, sort=False).mean().T
    expression = expression.loc[expression.index.notna()].groupby(level=0, sort=False).mean().dropna()
    matrix = expression if study == "Braun" else np.log2(1 + expression)
    if study != "Van Allen":
        return gsva(matrix)
    assert "IFI30" not in expression.index
    primary = gsva(matrix, sets=cohorts.SETS)
    # The cBioPortal matrix omits IFI30. The secondary transcriptional release
    # covers all nine genes and all 39 evaluable primary patients.
    for name, digest in {
        "Van_TPM.csv": "20e6fd6070737ad5655349303e3833da348d1979f51a4a9bdb91638a6245e6b7",
        "Van_anno.csv": "32a8d559a9f85891a9ea279982ef3a95cacafd15a0c51b106148b9657c1161f9",
    }.items():
        assert hashlib.sha256((RAW / name).read_bytes()).hexdigest() == digest
    secondary = pd.read_csv(RAW / "Van_TPM.csv", index_col=0)
    clinical = pd.read_csv(RAW / "Van_anno.csv", index_col=0)
    shared = [p for p in secondary.index if p in matrix.columns]
    genes = sum(cohorts.SETS.values(), [])
    assert len(shared) == 39 and clinical.PrePost.eq("Pre").all()
    endpoint = clinical.Response.map({"CR": 1, "PR": 1, "SD": 0, "PD": 0})
    np.testing.assert_equal(endpoint.loc[shared].to_numpy(), eligible.set_index("patient").loc[shared, "response_class"].to_numpy())
    a = secondary.loc[shared, genes].rank()
    b = matrix.loc[genes, shared].T.rank()
    correlations = np.corrcoef(a, b)[:len(shared), len(shared):]
    best = correlations.argmax(axis=1)
    assert np.array_equal(best, np.arange(len(shared)))
    pd.DataFrame({"patient": shared, "best_matching_primary": np.array(shared)[best],
                  "matched_relative_profile_r": correlations.diagonal()}).to_csv(
        OUT / "Van_Allen_expression_crosswalk.tsv", sep="\t", index=False)
    full9 = gsva(np.log2(1 + secondary.loc[shared].T))
    primary["CRC_selective9"] = full9["CRC_selective9"]
    return primary


def nine():
    source_screen = pd.read_table(DATA / "figure_source/IFN_source_gene_summary.tsv")
    actual = source_screen.query("cohort == 'CRC' and pass_rule")
    assert sorted(actual.gene) == sorted(PANEL9) and len(PANEL9) == 9
    assert source_screen.query("cohort == 'NSCLC' and pass_rule").empty
    prev = pd.read_table(DATA / "clinical_reanalysis/patient_scores.tsv", dtype={"patient": str})
    result = []
    for study, patient in prev.query("timepoint == 'PRE'").groupby("study", sort=False):
        print(study, flush=True)
        patient = patient.set_index("patient")
        new = study_scores(study).loc[patient.index]
        for name in cohorts.SETS:
            np.testing.assert_allclose(new[name], patient[name], atol=1e-7, rtol=0)
        patient["CRC_selective9"] = new["CRC_selective9"]
        result.append(patient.reset_index())
    data = pd.concat(result, ignore_index=True)
    assert len(data) == 819 and not data.duplicated(["study", "patient"]).any()
    data.to_csv(OUT / "pretreatment_three_patient_scores.tsv", sep="\t", index=False, float_format="%.12g")


def im_sensitivity():
    pheno, tpm, counts = full_imvigor()
    evaluable = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
    settings = [
        ("Gaussian_logTPM_348", np.log2(1 + tpm), "Gaussian"),
        ("Gaussian_logTPM_298", np.log2(1 + tpm.loc[:, evaluable]), "Gaussian"),
        ("Gaussian_linearTPM_348", tpm, "Gaussian"),
        ("Poisson_raw_counts_348", counts, "Poisson")
    ]
    labels = {
        "CR_PR_vs_SD_PD": ({"CR", "PR"}, {"SD", "PD"}),
        "CR_PR_vs_SD_PD_NE": ({"CR", "PR"}, {"SD", "PD", "NE"}),
        "CR_PR_vs_PD": ({"CR", "PR"}, {"PD"}),
        "CR_PR_SD_vs_PD": ({"CR", "PR", "SD"}, {"PD"})
    }
    sensitivity = []
    for setting, matrix, kernel in settings:
        print(setting, flush=True)
        score = gsva(matrix, kernel)
        if setting == "Gaussian_logTPM_348":
            for name in cohorts.SETS:
                np.testing.assert_allclose(score.loc[pheno.index, name], pheno[name], atol=1e-7, rtol=0)
        # Average the two scores for the single duplicate, both originally NE.
        d = score.join(pheno[["source_response", "patient"]])
        assert d.groupby("patient").source_response.nunique().eq(1).all()
        d = d.groupby(["patient", "source_response"], as_index=False)[list(SETS)].mean()
        for endpoint, (positive, negative) in labels.items():
            subset = d.loc[d.source_response.isin(positive | negative)]
            if endpoint == "CR_PR_vs_SD_PD_NE" and "NE" not in set(subset.source_response):
                continue
            y = subset.source_response.isin(positive)
            sensitivity.append(dict(setting=setting, scoring_profiles=matrix.shape[1],
                                    endpoint=endpoint, evaluable_or_assigned=len(subset),
                                    positive=int(y.sum()), negative=int((~y).sum()),
                                    **{name: roc_auc_score(y, subset[name]) for name in SETS}))
        pd.DataFrame(sensitivity).to_csv(OUT / "IM210_settings.tsv", sep="\t", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["nine", "settings"])
    task = parser.parse_args().task
    OUT.mkdir(parents=True, exist_ok=True)
    if task == "nine":
        nine()
    else:
        im_sensitivity()
