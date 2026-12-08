"""Reproduce the article's frozen outputs and compare source rankings with GSVA target removal.

Run from an environment with the audit wheel installed:
python replay_study.py PROJECT_ROOT OUTPUT_DIRECTORY
"""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from neutifn_audit import attribute_sample, compare_draws


def read(path):
    return pd.read_csv(path, sep="\t")


def compare_removals(sources, drops):
    """Give credit for a top call only when its unique leader also leads the GSVA loss."""
    keys = ["cohort","patient","tissue","lineage"]
    drops = drops[drops.removed!="all"].rename(columns={"removed":"lineage"})
    target = sources[sources.signature=="NeutIFN-15"]
    pairs = target.merge(drops, on=keys, how="outer", indicator=True, validate="one_to_one")
    assert pairs["_merge"].eq("both").all()
    rows = []
    for (cohort,patient,tissue), block in pairs.groupby(keys[:3]):
        assert len(block)==7
        gold = block.loc[np.isclose(block.score_loss, block.score_loss.max(), rtol=0, atol=1e-12),"lineage"].tolist()
        for method in ("score_share","molecule_share","equal_gene_share"):
            v = block[method]
            top = block.loc[np.isclose(v, v.max(), rtol=0, atol=1e-12),"lineage"].tolist()
            rows.append(dict(cohort=cohort, patient=patient, tissue=tissue, method=method,
                             gsva_max_loss="|".join(sorted(gold)), top="|".join(sorted(top)),
                             unique_comparison=len(top)==len(gold)==1,
                             match=len(top)==len(gold)==1 and top==gold,
                             spearman=spearmanr(v,block.score_loss).statistic))
    return pd.DataFrame(rows)


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    tables = root/"data/figure_source"
    src = read(tables/"lineage_resource_patients.tsv")
    markers = read(tables/"lineage_resource_membership.tsv")
    sets = markers.groupby("signature",sort=False).gene.agg(list).to_dict()
    idcols = ["cohort","patient","tissue","lineage","signature"]
    with np.load(root/"archive/original_layout/phase3/score_bridge/lineage_profiles.npz",allow_pickle=False) as f:
        labels = pd.DataFrame(f["keys"],columns=idcols[:4])
        counts, genes = f["counts"], f["genes"]
    lineages = src.lineage.drop_duplicates()
    records = []
    for (cohort,patient,tissue), group in labels[labels.tissue.isin(["blood","tumor"])].groupby(idcols[:3]):
        profile = pd.DataFrame(counts[group.index], index=group.lineage, columns=genes).reindex(lineages,fill_value=0)
        record = attribute_sample(profile, sets, allow_partial=True)
        records.append(record.assign(cohort=cohort, patient=patient, tissue=tissue))
    check = pd.concat(records).merge(src, on=idcols, how="outer",validate="one_to_one",indicator=True)
    assert check["_merge"].eq("both").all()
    for col in ["score_share","molecule_share","equal_gene_share","listed","available","expressed"]:
        np.testing.assert_allclose(check[col+"_x"],check[col+"_y"],rtol=0,atol=1e-12)
    add = check.groupby(idcols[:3]+["signature"]).agg(parts=("contribution","sum"), gain=("increment","first"))
    np.testing.assert_allclose(add.parts,add.gain,rtol=0,atol=1e-12)

    inputs = root/"data/CIBERSORTx_manual_20261130/03_LOCAL_ONLY"
    fixed = read(inputs/"fixed_bulk_scores.tsv").rename(columns={"blind":"sample","response":"label","NeutIFN15":"score"})
    designs = read(inputs/"design_membership.tsv").rename(columns={"blind":"sample"})
    runs = read(root/"data/open_group_simulation/open_group_runs.tsv")
    fits = runs[runs.analysis.isin(["observed","permutation"]) & (runs.level=="bulk") & (runs.dispersion=="estimate")].copy()
    fits = fits.rename(columns={"auc_NeutIFN15":"group_auc"})
    pairs, diagnostics = compare_draws(fixed, designs[designs.draw.isin(fits.draw)], fits)
    paired = pairs.merge(fits[["draw","fixed_bulk_auc"]],on="draw",validate="one_to_one")
    np.testing.assert_allclose(paired.fixed_auc,paired.fixed_bulk_auc,rtol=0,atol=1e-12)
    assert diagnostics["permutations_requested"]==199 and diagnostics["group_auc_extreme"]==63
    comparisons = compare_removals(src,read(tables/"paired_GSVA_lineage_removal.tsv"))
    comparisons.to_csv(output/"gsva_removal_by_specimen.tsv",sep="\t",index=False)
    by_tissue = comparisons.groupby(["tissue","method"],sort=False).agg(
        specimens=("patient","size"),unique_comparisons=("unique_comparison","sum"),
        same_leader=("match","sum"),median_spearman=("spearman","median")).reset_index()
    by_tissue.to_csv(output/"gsva_removal_summary.tsv",sep="\t",index=False)
    summary = dict(signatures=len(sets),specimen_signature_scores=len(add),lineage_rows=len(check),
                   max_abs_share_difference=float((check.score_share_x-check.score_share_y).abs().max()),
                   same_specimen_GSVA_comparison="In-silico comparison of scoring rules using the same inputs",
                   permutation_audit=diagnostics)
    (output/"replay.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    print(by_tissue.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.project,args.output)
