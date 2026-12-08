"""Outcome-blind, one-profile-at-a-time scoring of an open metastatic urothelial cancer cohort."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import rankdata, spearmanr


DIR = Path(__file__).resolve().parent
STUDY = "blca_iatlas_imvigor210_2017"
BASE = f"https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/{STUDY}/"
IFN15 = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
IFNG6 = "IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG".split()
CR, PR, SD, PD = "Complete Response", "Partial Response", "Stable Disease", "Progressive Disease"
SEED = 20261121


def input_path(name):
    target = DIR / name
    if not target.exists():
        with requests.get(BASE + name, stream=True, timeout=(15, 120)) as response:
            response.raise_for_status()
            partial = target.with_suffix(".part")
            with partial.open("wb") as handle:
                for chunk in response.iter_content(1048576):
                    handle.write(chunk)
            partial.replace(target)
    return target


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def bootstrap_auc(scores, outcome, seed, repetitions=5000):
    # Stratified patient bootstrap. Both markers use the same resampled patients.
    pos = scores[outcome]
    neg = scores[~outcome]
    rng = np.random.default_rng(seed)
    a = rng.multinomial(len(pos), np.ones(len(pos)) / len(pos), size=repetitions)
    b = rng.multinomial(len(neg), np.ones(len(neg)) / len(neg), size=repetitions)
    estimates, intervals, boot = {}, {}, {}
    for name in scores.columns:
        p = pos[name].to_numpy()[:, None]
        n = neg[name].to_numpy()[None, :]
        matrix = (p > n).astype(float) + 0.5 * (p == n)
        draws = np.einsum("ij,ij->i", a @ matrix, b) / (len(p) * n.shape[1])
        estimates[name] = float(matrix.mean())
        intervals[name] = np.quantile(draws, [0.025, 0.975]).tolist()
        boot[name] = draws
    delta = boot["Neut_IFN15"] - boot["IFNg_6"]
    return {
        "n_positive": len(pos), "n_negative": len(neg), "auc": estimates, "95ci": intervals,
        "paired_delta_15_minus_6": estimates["Neut_IFN15"] - estimates["IFNg_6"],
        "paired_delta_95ci": np.quantile(delta, [0.025, 0.975]).tolist(),
    }


def main():
    expression_file = input_path("data_mrna_seq_tpm.txt")
    matrix = pd.read_csv(expression_file, sep="\t", index_col=0)
    original_rows = len(matrix)
    matrix = matrix.dropna(axis=0, how="all")
    matrix = matrix.loc[matrix.index.notna()]
    n_missing_symbol = original_rows - len(matrix)
    matrix = matrix.groupby(level=0, sort=False).mean()
    needed = IFN15 + IFNG6
    assert set(needed).issubset(matrix.index)
    # Ranking within every patient's measured transcriptome avoids scale assumptions.
    assert matrix.notna().all().all()
    indices = matrix.index.get_indexer(needed)
    ranks = np.column_stack([rankdata(matrix[c], method="average")[indices] / len(matrix) for c in matrix])
    ranks = pd.DataFrame(ranks, index=needed, columns=matrix.columns)
    score = pd.DataFrame({"Neut_IFN15": ranks.loc[IFN15].mean(), "IFNg_6": ranks.loc[IFNG6].mean()})
    score.index.name = "SAMPLE_ID"
    # Scores are independent of clinical data. No cross-sample scaling, fitting, or cutpoint.
    score.to_csv(DIR / "imvigor210_scores_before_outcome_join.csv")
    clinical_file = input_path("data_clinical_sample.txt")
    patient_file = input_path("data_clinical_patient.txt")
    samples = pd.read_csv(clinical_file, sep="\t", comment="#", dtype=str)
    patients = pd.read_csv(patient_file, sep="\t", comment="#", dtype=str)
    assert samples.SAMPLE_ID.is_unique and samples.PATIENT_ID.is_unique and patients.PATIENT_ID.is_unique
    assert set(samples.SAMPLE_ID) == set(score.index)
    joined = samples.merge(patients[["PATIENT_ID","ICI_RX"]], on="PATIENT_ID", validate="one_to_one").merge(score, on="SAMPLE_ID", validate="one_to_one")
    assert (joined.SAMPLE_TREATMENT == "Pre").all() and (joined.ICI_RX == "Atezolizumab").all()
    eligible = joined[joined.RESPONSE.isin([CR, PR, SD, PD])].copy()
    scores = eligible[["Neut_IFN15", "IFNg_6"]]
    result = {
        "study": STUDY, "definition": "mean within-patient expression percentile of prespecified published gene sets",
        "n_expression_samples": len(score), "n_samples_outcome":len(eligible), "n_patients_outcome": eligible.PATIENT_ID.nunique(),
        "n_missing_or_unevaluable_outcome":len(joined)-len(eligible), "n_original_matrix_rows": original_rows, "n_missing_symbol_or_entirely_blank":n_missing_symbol,
        "n_unique_gene_symbols":len(matrix), "n_signature_genes": {"Neut_IFN15":len(IFN15), "IFNg_6":len(IFNG6)},
        "response_counts": eligible.RESPONSE.value_counts().to_dict(), "stratified_bootstrap_repetitions":5000, "seed":SEED,
        "objective_response_CR_PR": bootstrap_auc(scores, eligible.RESPONSE.isin([CR, PR]), SEED),
        "disease_control_CR_PR_SD": bootstrap_auc(scores, eligible.RESPONSE.isin([CR, PR, SD]), SEED),
        "signature_spearman_at_evaluable_baseline": float(spearmanr(scores.Neut_IFN15, scores.IFNg_6).statistic),
        "source_files":[{"name":p.name,"download":BASE+p.name,"sha256":sha256(p)} for p in (expression_file,clinical_file,patient_file)],
    }
    (DIR / "imvigor210_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps({k:v for k,v in result.items() if k not in {"source_files"}},indent=2))


if __name__ == "__main__":
    main()
