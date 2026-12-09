"""
sigorigin.cli — Command-line interface for pre-deployment bulk tumor signature auditing.

Commands:
  sigorigin audit       Audit cellular provenance (Axis 1) + state-preserving pruning + optional Axis 2 stats gate.
  sigorigin bulk-audit  Zero-single-cell abundance estimation (median-ratio or NNLS) directly from a bulk matrix + Eq. (1) audit.
  sigorigin gate-sim    Standalone Axis 2 evaluation-unit & response-group simulation-bias gate (Eq. 2).
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd

from .audit import ReferenceAtlas, normalize_lineage
from .stats_gate import audit_statistical_gate
from .report import render_html_card


def _load_genes(args) -> list[str]:
    if args.genes:
        return [g.strip() for g in args.genes.replace(";", ",").split(",") if g.strip()]
    if args.genes_file:
        p = Path(args.genes_file)
        text = p.read_text(encoding="utf-8")
        genes = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            for tok in line.replace("\t", ",").split(","):
                tok = tok.strip()
                if tok:
                    genes.append(tok)
        return genes
    raise ValueError("Provide either --genes or --genes-file.")


def _load_expr(path: str) -> pd.DataFrame:
    sep = "\t" if str(path).endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")) else ","
    return pd.read_csv(path, sep=sep, index_col=0)


def _run_stats(expr_path: str, labels_path: str, genes: list[str], id_col, label_col, log_transform: bool) -> dict:
    expr_df = _load_expr(expr_path)
    sep_l = "\t" if str(labels_path).endswith((".tsv", ".txt")) else ","
    lab_df = pd.read_csv(labels_path, sep=sep_l)
    col_id = id_col or lab_df.columns[0]
    col_y = label_col or lab_df.columns[1]
    lab_s = lab_df.set_index(col_id)[col_y]
    common_s = [c for c in expr_df.columns if c in lab_s.index]
    return audit_statistical_gate(
        expr_df[common_s],
        lab_s.loc[common_s].astype(int).to_numpy(),
        genes=genes,
        log_transform=log_transform,
    )


def _emit_outputs(res: dict, stats_res: dict | None, args) -> None:
    if getattr(args, "out_json", None):
        payload = {"axis1_provenance": res, "axis2_statistics": stats_res}
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Wrote JSON   : {args.out_json}")
    if getattr(args, "out_genes_tsv", None) and res is not None:
        Path(args.out_genes_tsv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["per_gene"]).to_csv(args.out_genes_tsv, sep="\t", index=False)
        print(f"  Wrote Genes  : {args.out_genes_tsv}")
    if getattr(args, "out_html", None) and res is not None:
        html_str = render_html_card(res, stats_res=stats_res)
        Path(args.out_html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_html).write_text(html_str, encoding="utf-8")
        print(f"  Wrote HTML   : {args.out_html}")


def _cmd_audit(args) -> int:
    genes = _load_genes(args)
    atlas = ReferenceAtlas(args.ref_bundle)
    res = atlas.audit_signature(
        genes=genes,
        parent_lineage=args.parent,
        signature_name=args.name or "UserSignature",
        target_cancer=args.cancer,
        target_f=args.target_f,
        prune_R_min=args.prune_r_min,
        prune_k_min=args.prune_k_min,
    )
    stats_res = None
    if args.expr and args.labels:
        stats_res = _run_stats(args.expr, args.labels, genes, args.id_col, args.label_col, args.log_transform)

    print(f"=== SigOrigin Pre-Deployment Audit: {res['signature_name']} ===")
    print(f"  Named parent : {res['named_parent']} ({res['n_genes_matched']}/{res['n_genes_input']} genes matched)")
    print(f"  Verdict      : {res['overall_traffic_light']}  (med mol share = {100*res['med_mol_share_parent']:.1f}%, med Shapley = {100*res['med_shapley_parent']:.1f}%, med R = {res['med_R_parent']:.2f}x)")
    print(f"  Paired blood : {res['blood_paired']['traffic_light']}  (mol share = {100*res['blood_paired']['mol_share_parent']:.1f}%, R = {res['blood_paired']['R_parent']:.2f}x)")
    print(f"  DepMap 889   : mean log2(1+TPM) = {res['depmap_epi_mean_log2']:.2f} ({100*res['depmap_epi_frac_ge1']:.1f}% >= 1 TPM)")
    pr = res["pruning"]
    warn_txt = " [WARN: possible lineage-abundance collapse]" if pr.get("state_collapse_warning") else ""
    print(f"  Pruning      : {pr['status']} ({pr['n_kept']}/{res['n_genes_matched']} genes >= {args.prune_r_min:.1f}x){warn_txt}")
    print(f"  Guidance     : {res['recommendation']}")
    if stats_res:
        print(f"  Stats Gate   : Patient AUC = {stats_res['patient_auc_zscore']:.3f} (95% CI {stats_res['patient_auc_ci95_lo']:.3f}-{stats_res['patient_auc_ci95_hi']:.3f}) | Eq.(2) Phi(z) = {stats_res['eq2_group_sim_phi_z']:.3f} | Risk = {stats_res['group_sim_distortion_risk']}")
    _emit_outputs(res, stats_res, args)
    return 0


def _cmd_bulk_audit(args) -> int:
    genes = _load_genes(args)
    atlas = ReferenceAtlas(args.ref_bundle)
    expr_df = _load_expr(args.bulk_expr)
    par = normalize_lineage(args.parent)
    est_res = atlas.estimate_bulk_f(expr_df, estimator=args.estimator, log_input=args.log_input)
    f_hat = max(min(float(est_res["median_f_hat"].get(par, 0.0)), 0.9999), 1e-6)
    res = atlas.audit_signature(
        genes=genes,
        parent_lineage=par,
        signature_name=args.name or "UserSignature",
        target_f=f_hat,
        prune_R_min=args.prune_r_min,
        prune_k_min=args.prune_k_min,
    )
    res["bulk_composition_estimate"] = est_res
    res["bulk_nnls_abundance"] = est_res  # backward-compatible key
    stats_res = None
    if args.labels:
        stats_res = _run_stats(args.bulk_expr, args.labels, genes, args.id_col, args.label_col, not args.log_input)

    ov = res["target_override"]
    print(f"=== SigOrigin Zero-scRNA Bulk Audit ({est_res['estimator']}): {res['signature_name']} ===")
    print(f"  Bulk cohort  : {est_res['n_samples']} samples ({est_res['n_markers_used']} markers)")
    print(f"  Estimated f  : {par} f_hat = {100*f_hat:.2f}% (Eq. 1 R50 = {ov['R50_required']:.1f}x)")
    print(f"  Bulk Verdict : {ov['traffic_light']}  (predicted mol share = {100*ov['mol_share_parent']:.1f}%, ref R = {ov['R_parent']:.2f}x)")
    _emit_outputs(res, stats_res, args)
    return 0


def _cmd_gate_sim(args) -> int:
    genes = _load_genes(args)
    stats_res = _run_stats(args.expr, args.labels, genes, args.id_col, args.label_col, args.log_transform)
    print(f"=== SigOrigin Axis 2 Evaluation-Unit Gate ({args.name or 'UserSignature'}) ===")
    print(f"  Cohort       : n = {stats_res['n_patients']} ({stats_res['n_responders']} R, {stats_res['n_nonresponders']} NR) | {stats_res['n_genes_covered']}/{stats_res['n_genes_input']} genes")
    print(f"  Patient AUC  : {stats_res['patient_auc_zscore']:.3f} (95% CI {stats_res['patient_auc_ci95_lo']:.3f}-{stats_res['patient_auc_ci95_hi']:.3f})")
    print(f"  Eq.(2) Phi(z): {stats_res['eq2_group_sim_phi_z']:.3f} (Welch z = {stats_res['welch_z']:+.2f}, mean gene r = {stats_res['mean_pairwise_gene_r']:.3f})")
    print(f"  Sim Risk     : {stats_res['group_sim_distortion_risk']}")
    for w in stats_res["warnings"]:
        print(f"  Warning      : {w}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(stats_res, indent=2), encoding="utf-8")
        print(f"  Wrote JSON   : {args.out_json}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sigorigin",
        description="Pre-deployment cellular provenance, zero-scRNA bulk NNLS, state-preserving pruning & simulation-bias audit.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. audit
    a = sub.add_parser("audit", help="Audit cellular provenance (Axis 1) and optional cohort statistics (Axis 2).")
    a.add_argument("--genes", type=str, default=None, help="Comma-separated gene symbols.")
    a.add_argument("--genes-file", type=str, default=None, help="Path to text/CSV file containing gene symbols.")
    a.add_argument("--parent", type=str, required=True, help="Named parent lineage (Neutrophil, myeloid, epithelial, T_NK, B, stroma).")
    a.add_argument("--name", type=str, default="UserSignature", help="Signature label for reports.")
    a.add_argument("--cancer", type=str, default=None, help="Optional target cancer type for focused verdict.")
    a.add_argument("--target-f", type=float, default=None, help="Optional custom target lineage RNA fraction f_c in (0, 1).")
    a.add_argument("--prune-r-min", type=float, default=3.0, help="Per-gene parent enrichment threshold R_min (default 3.0).")
    a.add_argument("--prune-k-min", type=int, default=5, help="Minimum genes required for a pruned core (default 5).")
    a.add_argument("--ref-bundle", type=str, default=None, help="Optional custom path to .npz reference bundle.")
    a.add_argument("--expr", type=str, default=None, help="Optional bulk expression matrix (genes x samples) for Axis 2 stats gate.")
    a.add_argument("--labels", type=str, default=None, help="Optional binary outcome table (sample_id, y) for Axis 2 stats gate.")
    a.add_argument("--id-col", type=str, default=None, help="Sample ID column name in --labels.")
    a.add_argument("--label-col", type=str, default=None, help="Binary label column name (0/1) in --labels.")
    a.add_argument("--log-transform", action="store_true", help="Apply log2(1+x) to --expr before Axis 2 scoring.")
    a.add_argument("--out-html", type=str, default=None, help="Write self-contained HTML pre-deployment audit card.")
    a.add_argument("--out-json", type=str, default=None, help="Write structured JSON audit summary.")
    a.add_argument("--out-genes-tsv", type=str, default=None, help="Write per-gene contaminant table as TSV.")
    a.set_defaults(func=_cmd_audit)

    # 2. bulk-audit (zero-scRNA median-ratio or NNLS f_hat)
    b = sub.add_parser("bulk-audit", help="Estimate target f_hat directly from a bulk matrix (zero target scRNA) and audit Eq. (1).")
    b.add_argument("--bulk-expr", type=str, required=True, help="Bulk expression matrix (genes x samples; linear TPM/CPM by default).")
    b.add_argument("--estimator", type=str, choices=["median_ratio", "nnls"], default="median_ratio",
                   help="Composition estimator: 'median_ratio' (default, robust on RSEM/cross-platform bulk) or 'nnls'.")
    b.add_argument("--log-input", action="store_true", help="Set if --bulk-expr is already log2(1+x) transformed.")
    b.add_argument("--genes", type=str, default=None, help="Comma-separated gene symbols.")
    b.add_argument("--genes-file", type=str, default=None, help="Path to text/CSV file containing gene symbols.")
    b.add_argument("--parent", type=str, required=True, help="Named parent lineage.")
    b.add_argument("--name", type=str, default="UserSignature", help="Signature label for reports.")
    b.add_argument("--prune-r-min", type=float, default=3.0)
    b.add_argument("--prune-k-min", type=int, default=5)
    b.add_argument("--ref-bundle", type=str, default=None)
    b.add_argument("--labels", type=str, default=None, help="Optional binary outcome table for Axis 2 gate.")
    b.add_argument("--id-col", type=str, default=None)
    b.add_argument("--label-col", type=str, default=None)
    b.add_argument("--out-html", type=str, default=None)
    b.add_argument("--out-json", type=str, default=None)
    b.add_argument("--out-genes-tsv", type=str, default=None)
    b.set_defaults(func=_cmd_bulk_audit)

    # 3. gate-sim (standalone Axis 2 Eq. 2 simulation-bias audit)
    g = sub.add_parser("gate-sim", help="Standalone Axis 2 evaluation-unit and Eq. (2) simulation-bias audit.")
    g.add_argument("--expr", type=str, required=True, help="Bulk expression matrix (genes x samples).")
    g.add_argument("--labels", type=str, required=True, help="Binary outcome table (sample_id, y).")
    g.add_argument("--genes", type=str, default=None, help="Comma-separated gene symbols.")
    g.add_argument("--genes-file", type=str, default=None, help="Path to text/CSV file containing gene symbols.")
    g.add_argument("--name", type=str, default="UserSignature")
    g.add_argument("--id-col", type=str, default=None)
    g.add_argument("--label-col", type=str, default=None)
    g.add_argument("--log-transform", action="store_true")
    g.add_argument("--out-json", type=str, default=None)
    g.set_defaults(func=_cmd_gate_sim)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
