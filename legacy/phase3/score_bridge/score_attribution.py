"""Attribute the clinical percentile score to its measured lineages exactly."""
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase1/paired"))
from compare_panels import source_panels
from paired_ifn import rho, summarize

META = ["cohort", "patient", "tissue", "lineage"]


def score_panel(target_counts, sorted_other):
    """Return mean midrank over target genes, ties with all background genes included."""
    target_counts = np.atleast_2d(target_counts)
    less = np.searchsorted(sorted_other, target_counts, side="left")
    at_most = np.searchsorted(sorted_other, target_counts, side="right")
    own_ranks = rankdata(target_counts, axis=1, method="average")
    return (0.5 * (less + at_most) + own_ranks).mean(axis=1) / (len(sorted_other) + target_counts.shape[1])


def attribute(profile, target):
    whole = profile.sum(axis=0)
    target_profile = profile[:, target]
    n = len(target_profile)
    masks = (np.arange(2**n)[:, None] & (1 << np.arange(n))) != 0
    outside = np.ones(len(whole), dtype=bool)
    outside[target] = False
    sorted_other = np.sort(whole[outside])
    scores = score_panel(masks @ target_profile, sorted_other)
    size = masks.sum(axis=1)
    weights = np.array([1 / (n * comb(n - 1, q)) for q in range(n)])
    components = np.zeros(n)
    for k in range(n):
        without = np.flatnonzero(~masks[:, k])
        components[k] = ((scores[without | (1 << k)] - scores[without]) * weights[size[without]]).sum()
    total_gain = scores[-1] - scores[0]
    assert np.isclose(components.sum(), total_gain, atol=1e-12) and components.min() >= -1e-12
    assert np.isclose(scores[-1], rankdata(whole)[target].mean() / len(whole), atol=1e-12)
    null = whole.copy()
    null[target] = 0
    assert np.isclose(scores[0], rankdata(null)[target].mean() / len(null), atol=1e-12)
    double_scores = score_panel(whole[target] + target_profile, sorted_other) - scores[-1]
    double_first = whole.copy()
    double_first[target] += target_profile[0]
    direct_double = rankdata(double_first)[target].mean() / len(whole) - scores[-1]
    assert np.isclose(direct_double, double_scores[0], atol=1e-12)
    return scores[0], scores[-1], components, double_scores


def individual_rows(keys, profiles, genes, panels, detected):
    genes = list(genes)
    gene_index = {g: i for i, g in enumerate(genes)}
    data = []
    conditions = keys.groupby(META[:3], sort=True).indices
    for (cohort, patient, tissue), ix in conditions.items():
        lineages = keys.iloc[ix].lineage.to_numpy()
        assert len(set(lineages)) == len(ix)
        for scale, common in [("common_assay_genes", np.ones(len(genes), dtype=bool)),
                              ("background_detected_in_every_sample", detected)]:
            for panel, names in panels.items():
                present = [gene_index[g] for g in names if g in gene_index]
                assert len(present) >= 5
                used = common.copy()
                used[present] = True
                subset_genes = np.asarray(genes)[used]
                target = np.flatnonzero(np.isin(subset_genes, [genes[i] for i in present]))
                matrix = profiles[ix][:, used]
                baseline, observed, parts, response = attribute(matrix, target)
                weights = parts / (observed - baseline)
                raw = matrix[:, target].sum(axis=1)
                ranks = rankdata(matrix, axis=1)[:, target].mean(axis=1) / used.sum()
                is_neut = lineages == "Neutrophil"
                assert is_neut.sum() == 1 and (~is_neut).any()
                two_groups = np.vstack([matrix[is_neut].sum(axis=0), matrix[~is_neut].sum(axis=0)])
                _, _, two_parts, _ = attribute(two_groups, target)
                two_group_neut_share = two_parts[0] / (observed - baseline)
                for label, contribution, part, doubled, umis, score in zip(lineages, parts, weights, response, raw, ranks, strict=True):
                    data.append((cohort, patient, tissue, label, panel, scale, len(target), int(used.sum()),
                                 baseline, observed, contribution, part, doubled, umis / raw.sum(), score,
                                 two_group_neut_share))
    columns = [*META, "panel", "universe", "panel_genes", "universe_genes", "zero_panel_score", "whole_score",
               "lineage_additive_score", "lineage_share_of_score_above_zero", "score_change_when_lineage_target_doubles",
               "lineage_share_of_panel_umi", "within_lineage_rank_score", "neut_share_when_other_lineages_pooled"]
    return pd.DataFrame(data, columns=columns)


def rank_transfer(neut):
    target = "within_lineage_rank_score"
    wide = neut.pivot(index="patient", columns="tissue", values=["whole_score", target])
    a = wide[("whole_score", "blood")].to_numpy()
    b = wide[("whole_score", "tumor")].to_numpy()
    ref = wide[(target, "tumor")].to_numpy()
    n = len(wide)
    ix = np.random.default_rng(20261122).integers(n, size=(20000, n))
    ar, br, yr = [rankdata(v[ix], axis=1) - (n+1)/2 for v in (a, b, ref)]
    norms = [np.linalg.norm(x, axis=1) for x in (ar, br, yr)]
    valid = np.logical_and.reduce([norm > 0 for norm in norms])
    draws = [np.einsum("ij,ij->i", x[valid], yr[valid]) / (norm[valid]*norms[2][valid])
             for x, norm in zip([ar, br], norms[:2], strict=True)]
    return {"n": n, "blood_whole_vs_tumor_neut": rho(pd.Series(a), pd.Series(ref)),
            "tumor_whole_vs_tumor_neut": rho(pd.Series(b), pd.Series(ref)),
            "bootstrap_95_difference_blood_minus_tumor": np.quantile(draws[0]-draws[1], [.025,.975]).tolist()}


def summarize_study(result):
    by = ["cohort", "panel", "universe"]
    records = {}
    for key, group in result.groupby(by):
        neut = group[group.lineage.eq("Neutrophil")].copy()
        neut["tissue"] = pd.Categorical(neut.tissue, categories=["blood", "normal", "tumor"], ordered=True)
        d = {tissue: {"n": len(g), "whole_score": float(g.whole_score.median()),
                      "neut_rank_vs_whole_rho": rho(g.within_lineage_rank_score, g.whole_score),
                      "median_capture_umi_fraction": float(g.lineage_share_of_panel_umi.median()),
                      "median_share_of_score_above_zero":float(g.lineage_share_of_score_above_zero.median()),
                      "median_neut_share_when_other_lineages_pooled": float(g.neut_share_when_other_lineages_pooled.median()),
                      "median_score_increase_on_neut_doubling":float(g.score_change_when_lineage_target_doubles.median())}
             for tissue, g in neut.groupby("tissue", observed=True)}
        metrics = ["whole_score", "lineage_additive_score", "lineage_share_of_score_above_zero",
                   "score_change_when_lineage_target_doubles", "neut_share_when_other_lineages_pooled"]
        wide = neut.pivot(index="patient", columns="tissue", values=metrics)
        d["paired_blood_minus_tumor"] = {m: summarize(wide[(m, "blood")] - wide[(m, "tumor")]) for m in metrics}
        d["sample_rank_vs_tumor_neutrophil"] = rank_transfer(neut)
        ranked = group.sort_values("lineage_additive_score", ascending=False).drop_duplicates(["patient", "tissue"])
        d["leading_lineage"] = {t: g.lineage.value_counts().to_dict() for t, g in ranked.groupby("tissue")}
        records["/".join(key)] = d
    return records


if __name__ == "__main__":
    joined = np.load(HERE / "lineage_profiles.npz")
    keys = pd.DataFrame(joined["keys"], columns=META)
    profiles = joined["counts"]
    matched_groups = keys.groupby(META[:3], sort=True).indices
    detected = np.all(np.vstack([profiles[ix].sum(axis=0) > 0 for ix in matched_groups.values()]), axis=0)
    result = individual_rows(keys, profiles, joined["genes"], source_panels(), detected)
    result.to_csv(HERE / "patient_lineage_score_decomposition.tsv", sep="\t", index=False)
    summary = summarize_study(result)
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if "NeutIFN15/common_assay_genes" in k}, indent=2))
