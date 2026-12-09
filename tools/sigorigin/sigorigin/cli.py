"""
sigorigin.cli — Command-line interface for pre-deployment bulk tumor signature auditing.

Examples:
  python -m sigorigin.cli audit --genes IFIT1,MX1,HERC5,IFI6,ISG15,IFIT3,RSAD2,GBP1,IFIT2,XAF1,PARP9,UBE2L6,IRF7,PARP14,APOL6 --parent Neutrophil --name NeutIFN-15 --out-html neutifn15_audit.html
  python -m sigorigin.cli audit --genes-file my_sig.txt --parent T_NK --cancer NSCLC --out-json out.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import pandas as pd

from .audit import ReferenceAtlas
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
        sep_e = "\t" if str(args.expr).endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")) else ","
        expr_df = pd.read_csv(args.expr, sep=sep_e, index_col=0)
        sep_l = "\t" if str(args.labels).endswith((".tsv", ".txt")) else ","
        lab_df = pd.read_csv(args.labels, sep=sep_l)
        col_id = args.id_col or lab_df.columns[0]
        col_y = args.label_col or lab_df.columns[1]
        lab_s = lab_df.set_index(col_id)[col_y]
        common_s = [c for c in expr_df.columns if c in lab_s.index]
        stats_res = audit_statistical_gate(
            expr_df[common_s],
            lab_s.loc[common_s].astype(int).to_numpy(),
            genes=genes,
            log_transform=args.log_transform,
        )

    # Concise terminal summary
    print(f"=== SigOrigin Pre-Deployment Audit: {res['signature_name']} ===")
    print(f"  Named parent : {res['named_parent']} ({res['n_genes_matched']}/{res['n_genes_input']} genes matched)")
    print(f"  Verdict      : {res['overall_traffic_light']}  (med mol share = {100*res['med_mol_share_parent']:.1f}%, med Shapley = {100*res['med_shapley_parent']:.1f}%, med R = {res['med_R_parent']:.2f}x)")
    print(f"  Paired blood : {res['blood_paired']['traffic_light']}  (mol share = {100*res['blood_paired']['mol_share_parent']:.1f}%, R = {res['blood_paired']['R_parent']:.2f}x)")
    print(f"  DepMap 889   : mean log2(1+TPM) = {res['depmap_epi_mean_log2']:.2f} ({100*res['depmap_epi_frac_ge1']:.1f}% >= 1 TPM)")
    print(f"  Pruning      : {res['pruning']['status']} ({res['pruning']['n_kept']}/{res['n_genes_matched']} genes >= {args.prune_r_min:.1f}x)")
    print(f"  Guidance     : {res['recommendation']}")
    if stats_res:
        print(f"  Stats Gate   : Patient AUC = {stats_res['patient_auc_zscore']:.3f} (95% CI {stats_res['patient_auc_ci95_lo']:.3f}-{stats_res['patient_auc_ci95_hi']:.3f}) | Eq.(1) Phi(z) = {stats_res['eq1_group_sim_phi_z']:.3f} | Risk = {stats_res['group_sim_distortion_risk']}")

    if args.out_json:
        payload = {"axis1_provenance": res, "axis2_statistics": stats_res}
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"  Wrote JSON   : {args.out_json}")
    if args.out_genes_tsv:
        Path(args.out_genes_tsv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(res["per_gene"]).to_csv(args.out_genes_tsv, sep="\t", index=False)
        print(f"  Wrote Genes  : {args.out_genes_tsv}")
    if args.out_html:
        html_str = render_html_card(res, stats_res=stats_res)
        Path(args.out_html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_html).write_text(html_str, encoding="utf-8")
        print(f"  Wrote HTML   : {args.out_html}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="sigorigin",
        description="Pre-deployment cellular provenance, pruning & simulation-bias audit for bulk tumor signatures.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="Audit cellular provenance (Axis 1) and optional cohort statistics (Axis 2).")
    a.add_argument("--genes", type=str, default=None, help="Comma-separated gene symbols.")
    a.add_argument("--genes-file", type=str, default=None, help="Path to text/CSV file containing gene symbols.")
    a.add_argument("--parent", type=str, required=True, help="Named parent lineage (Neutrophil, myeloid, epithelial, T_NK, B, stroma).")
    a.add_argument("--name", type=str, default="UserSignature", help="Signature label for reports.")
    a.add_argument("--cancer", type=str, default=None, help="Optional target cancer type for focused verdict.")
    a.add_argument("--target-f", type=float, default=None, help="Optional custom target lineage RNA fraction f_c in (0, 1).")
    a.add_argument("--prune-r-min", type=float, default=3.0, help="Per-gene parent enrichment threshold R_min for pruning (default 3.0).")
    a.add_argument("--prune-k-min", type=int, default=5, help="Minimum genes required for a rescued core (default 5).")
    a.add_argument("--ref-bundle", type=str, default=None, help="Optional custom path to .npz reference bundle.")
    a.add_argument("--expr", type=str, default=None, help="Optional bulk expression matrix (genes x samples) for Axis 2 stats gate.")
    a.add_argument("--labels", type=str, default=None, help="Optional binary outcome table (sample_id, y) for Axis 2 stats gate.")
    a.add_argument("--id-col", type=str, default=None, help="Sample ID column name in --labels.")
    a.add_argument("--label-col", type=str, default=None, help="Binary label column name (0/1) in --labels.")
    a.add_argument("--log-transform", action="store_true", help="Apply log2(1+x) to --expr before scoring.")
    a.add_argument("--out-html", type=str, default=None, help="Write self-contained HTML pre-deployment audit card.")
    a.add_argument("--out-json", type=str, default=None, help="Write structured JSON audit summary.")
    a.add_argument("--out-genes-tsv", type=str, default=None, help="Write per-gene contaminant table as TSV.")
    a.set_defaults(func=_cmd_audit)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
