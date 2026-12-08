"""Compare fixed individual scores and outcome-dependent fits on identical label designs."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _patients(frame):
    required = {"sample", "label", "score"}
    if not required.issubset(frame):
        raise ValueError("Patients table needs sample, label and score")
    data = frame.copy().reset_index(drop=True)
    if data["sample"].isna().any() or data["sample"].astype(str).str.strip().eq("").any() or data["sample"].duplicated().any():
        raise ValueError("Use one unique, nonempty sample ID per independent patient")
    if set(data.label) != {0, 1} or not np.isfinite(data.score.to_numpy(float)).all():
        raise ValueError("Provide finite fixed scores and both binary labels (0 and 1)")
    if "block" in data and data.block.isna().any():
        raise ValueError("Permutation blocks cannot be missing")
    return data


def make_designs(patients, n_permutations=199, seed=1):
    """Shuffle patient labels within optional blocks, preserving all group sizes."""
    data = _patients(patients)
    if not isinstance(n_permutations, (int, np.integer)) or n_permutations < 1:
        raise ValueError("Request at least one permutation")
    groups = list(data.groupby("block", sort=False).indices.values()) if "block" in data else [np.arange(len(data))]
    y = data.label.to_numpy(int)
    if all(np.unique(y[ix]).size == 1 for ix in groups):
        raise ValueError("No outcomes can be exchanged within the specified blocks")
    rng = np.random.default_rng(seed)
    result = []
    for i in range(n_permutations + 1):
        labels = y.copy()
        if i:
            for ix in groups:
                labels[ix] = rng.permutation(y[ix])
        draw = f"permutation_{i:03d}" if i else "observed"
        result.append(pd.DataFrame(dict(draw=draw, sample=data["sample"], label=labels)))
    return pd.concat(result, ignore_index=True)


def compare_draws(patients, designs, group_results):
    """Compare signed AUCs. Each supplied group result must come from a fresh fit for that draw."""
    data = _patients(patients).set_index("sample")
    if not {"draw", "sample", "label"}.issubset(designs) or not {"draw", "group_auc"}.issubset(group_results):
        raise ValueError("Expected design columns draw/sample/label and result columns draw/group_auc")
    if designs[["draw","sample","label"]].isna().any().any() or designs.duplicated(["draw","sample"]).any():
        raise ValueError("Missing identifiers/labels or duplicate patient in a design")
    draws = set(designs.draw)
    if ("observed" not in draws or len(draws) < 2 or group_results.draw.duplicated().any()
            or set(group_results.draw) != draws):
        raise ValueError("Provide an observed design, permutations, and one result row per design")
    aucs = pd.to_numeric(group_results.set_index("draw").group_auc, errors="raise")
    if not aucs.dropna().between(0, 1).all():
        raise ValueError("Group AUCs must be between zero and one, or missing for failed fits")
    rank = rankdata(data.score.to_numpy(float))
    blocks = data["block"] if "block" in data else pd.Series(0, index=data.index)
    counts = data.label.groupby(blocks).sum()
    rows = []
    for draw, group in designs.groupby("draw", sort=False):
        if set(group["sample"]) != set(data.index):
            raise ValueError(f"{draw}: patient IDs differ from the fixed-score cohort")
        label = group.set_index("sample").label.loc[data.index]
        if not label.isin([0,1]).all() or not np.array_equal(label.groupby(blocks).sum(), counts):
            raise ValueError(f"{draw}: invalid labels or group sizes changed")
        if draw == "observed" and not np.array_equal(label, data.label):
            raise ValueError("Observed labels differ from the supplied patient outcomes")
        positive = label.to_numpy() == 1
        n1 = int(positive.sum())
        auc = (rank[positive].sum() - n1*(n1+1)/2)/(n1*(len(rank)-n1))
        rows.append(dict(draw=draw, fixed_auc=auc, group_auc=aucs.loc[draw]))
    out = pd.DataFrame(rows)
    shuf = out[out.draw != "observed"]
    summary = {"permutations_requested": len(shuf), "group_permutations_estimable": int(shuf.group_auc.notna().sum())}
    for col in ("fixed_auc", "group_auc"):
        scores = shuf[col].dropna()
        summary[col+"_extreme"] = int(((scores < .1) | (scores > .9)).sum())
        observed = out.loc[out.draw == "observed", col].iloc[0]
        summary[col+"_observed"] = None if pd.isna(observed) else float(observed)
    return out, summary


def audit_workflow(patients, fit_group_auc, *, n_permutations=199, seed=1):
    """Refit a supplied workflow for each design. The callback receives (draw, patient-indexed labels).

    Return a signed group AUC or None for an unestimable fit. Other exceptions propagate.
    """
    designs = make_designs(patients, n_permutations, seed)
    results = []
    for draw, group in designs.groupby("draw", sort=False):
        labels = group.set_index("sample").label.copy()
        results.append({"draw": draw, "group_auc": fit_group_auc(draw, labels)})
    return compare_draws(patients, designs, pd.DataFrame(results))
