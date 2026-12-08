"""Command-line entry points for study-independent audits."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import attribute_sample, compare_draws, make_designs


def read_table(path, identifiers):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
    if not header or "" in header or len(header) != len(set(header)):
        raise ValueError(f"{path}: empty or duplicate column name")
    return pd.read_csv(path, sep="\t", keep_default_na=False,
                       dtype={col: str for col in identifiers if col in header})


def output(frame, path):
    frame.to_csv(path if path else sys.stdout, sep="\t", index=False, na_rep="")


def demo():
    # This scalar example has a known sampling distribution for simulated group means.
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"sample": [f"P{i:02}" for i in range(50)],
                          "label": np.repeat([0, 1], 25), "score": rng.normal(size=50)})
    designs = make_designs(frame, seed=23)
    results = []
    for draw, group in designs.groupby("draw", sort=False):
        split = group.merge(frame[["sample","score"]], validate="one_to_one").groupby("label").score
        mean = split.mean()
        se = split.sem()
        auc = ndtr((mean[1]-mean[0])/np.hypot(se[0], se[1]))
        results.append({"draw":draw,"group_auc":auc})
    _, summary = compare_draws(frame, designs, pd.DataFrame(results))
    profile = pd.DataFrame([[8,0,2,7],[0,0,4,1]],
                           index=["epithelial","myeloid"], columns=["IFIT1","MX1","A","B"])
    output(attribute_sample(profile, {"demo": ["IFIT1","MX1"]}), None)
    print(json.dumps({"synthetic_normal_group_mean_example":summary}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Audit the sources and patient-level interpretation of gene signatures.")
    commands = parser.add_subparsers(dest="command", required=True)
    att = commands.add_parser("attribute", help="Decompose the within-sample mean percentile rank")
    att.add_argument("profiles", help="TSV: sample, lineage, then one column per gene")
    att.add_argument("signatures", help="TSV: signature, gene (one marker per row)")
    att.add_argument("--allow-partial", action="store_true", help="Report coverage and score the available markers")
    perm = commands.add_parser("designs", help="Generate patient-level label permutations")
    perm.add_argument("patients", help="TSV: sample, score, label and optional block")
    perm.add_argument("--permutations", type=int, default=199)
    perm.add_argument("--seed", type=int, default=1)
    comp = commands.add_parser("compare", help="Compare fixed scores to externally refitted group AUCs")
    comp.add_argument("patients")
    comp.add_argument("designs")
    comp.add_argument("results", help="TSV: draw, group_auc; use a blank AUC for failed fits")
    commands.add_parser("demo", help="Run attribution and a seeded synthetic outcome-group example")
    for cmd in (att, perm, comp):
        cmd.add_argument("-o","--output", type=Path, help="Output TSV (default: standard output)")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo()
        elif args.command == "attribute":
            profiles = read_table(args.profiles, ["sample","lineage"])
            markers = read_table(args.signatures, ["signature","gene"])
            if not {"sample","lineage"}.issubset(profiles) or not {"signature","gene"}.issubset(markers):
                raise ValueError("Expected sample/lineage in profiles and signature/gene in marker table")
            if profiles.empty or profiles["sample"].str.strip().eq("").any() or markers.empty or (markers[["signature","gene"]].apply(lambda s:s.str.strip())=="").any().any():
                raise ValueError("Empty samples or marker definitions")
            panels = markers.groupby("signature",sort=False).gene.agg(list).to_dict()
            rows = []
            for sample, gr in profiles.groupby("sample",sort=False):
                part = attribute_sample(gr.drop(columns="sample").set_index("lineage"), panels, allow_partial=args.allow_partial)
                part.insert(0,"sample",sample)
                rows.append(part)
            output(pd.concat(rows,ignore_index=True), args.output)
        else:
            patients = read_table(args.patients, ["sample","block"])
            if args.command == "designs":
                output(make_designs(patients, args.permutations, args.seed), args.output)
            else:
                results = read_table(args.results, ["draw"]).replace({"group_auc":{"":np.nan}})
                scores, summary = compare_draws(patients, read_table(args.designs, ["draw","sample"]), results)
                output(scores, args.output)
                print(json.dumps(summary,indent=2), file=sys.stderr)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"Input error: {error}\n")
