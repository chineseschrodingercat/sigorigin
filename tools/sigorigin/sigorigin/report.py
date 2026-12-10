"""
sigorigin.report — Self-Contained Editorial HTML Pre-Deployment Audit Card Generator.
Produces a crisp, zero-dependency, print-ready HTML report summarizing:
  - Axis 1 Traffic-Light Verdict (GREEN / AMBER / RED) across 9 solid cancers + blood
  - Exact Eq. (2) abundance-specificity diagnostics & 7-lineage Shapley bars
  - DepMap 24Q4 pure epithelial cancer cell line leakage check
  - Per-gene contaminant table + Automatic Fidelity-Guided Pruning proposal
  - Optional Axis 2 Statistical Pre-Deployment Gate (Eq. 1 simulation-bias check)
"""
from __future__ import annotations
import html
import math


def _badge(tl: str) -> str:
    colors = {
        "GREEN": ("#0A6C49", "#E6F6EF", "#A5DEC8"),
        "AMBER": ("#9A5B00", "#FFF6E5", "#F5D491"),
        "RED":   ("#A61C31", "#FDECEF", "#F5B8C2"),
    }
    fg, bg, bd = colors.get(tl, ("#444444", "#F2F2F2", "#CCCCCC"))
    return (
        f'<span style="display:inline-block;padding:3px 10px;border-radius:999px;'
        f'font-weight:700;font-size:12px;letter-spacing:0.04em;color:{fg};'
        f'background:{bg};border:1px solid {bd};">{html.escape(tl)}</span>'
    )


def _fmt_pct(v) -> str:
    return "—" if (v is None or (isinstance(v, float) and not math.isfinite(v))) else f"{100.0 * float(v):.1f}%"


def _fmt_num(v, suffix: str = "", digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}{suffix}"


def _shapley_bar(sh_dict: dict[str, float]) -> str:
    palette = [
        ("Neutrophil", "#00798C"), ("myeloid", "#EDAE49"), ("epithelial", "#D1495B"),
        ("T_NK", "#30638E"), ("B", "#7B5EA7"), ("stroma", "#66A182"), ("other", "#B8C0C8"),
    ]
    segs = []
    for lin, col in palette:
        w = max(0.0, 100.0 * float(sh_dict.get(lin, 0.0)))
        if w >= 0.4:
            segs.append(
                f'<div title="{lin}: {w:.1f}%" style="width:{w:.2f}%;background:{col};height:12px;"></div>'
            )
    return (
        '<div style="display:flex;width:160px;border-radius:3px;overflow:hidden;border:1px solid #DDD;">'
        + "".join(segs)
        + "</div>"
    )


def render_html_card(audit_res: dict, stats_res: dict | None = None) -> str:
    """Render a self-contained HTML pre-deployment audit card."""
    sig = html.escape(audit_res["signature_name"])
    par = html.escape(audit_res["named_parent"])
    tl = audit_res["overall_traffic_light"]
    pr = audit_res["pruning"]

    # Build cancer-by-cancer table rows (blood first, then 9 cancers)
    rows_html = []
    all_tissues = [audit_res["blood_paired"]] + audit_res["per_cancer"]
    for row in all_tissues:
        tname = html.escape(row["tissue"]) + ("*" if row.get("granulocyte_inclusive") and row["tissue"] != "Blood (paired)" else "")
        rows_html.append(
            f"<tr>"
            f"<td><strong>{tname}</strong></td>"
            f"<td>{_badge(row['traffic_light'])}</td>"
            f"<td>{_fmt_pct(row['f_parent'])}</td>"
            f"<td>{_fmt_num(row['R_parent'], '×', 1)}</td>"
            f"<td>{_fmt_num(row['R50_required'], '×', 1)}</td>"
            f"<td>{_fmt_pct(row['mol_share_parent'])}</td>"
            f"<td>{_fmt_pct(row['shapley_parent'])}</td>"
            f"<td>{html.escape(row['leading_lineage'])}</td>"
            f"<td>{_shapley_bar(row['shapley_by_lineage'])}</td>"
            f"</tr>"
        )

    # Pruning block
    if pr["status"] in ("RESCUED_TO_GREEN", "IMPROVED_TO_AMBER", "IMPROVED_WITHIN_AMBER", "ALREADY_FAITHFUL"):
        kept_chips = " ".join(
            f'<code style="background:#E6F6EF;color:#0A6C49;padding:2px 6px;border-radius:4px;margin:2px;display:inline-block;">{html.escape(g)}</code>'
            for g in pr["kept_genes"]
        )
        st_status = pr.get("state_screen_status", "NOT_EVALUABLE")
        rd_s = _fmt_num(pr.get("within_parent_rho_drop", float("nan")))
        rp_s = _fmt_num(pr.get("within_parent_rho_part", float("nan")))
        if pr.get("state_collapse_warning"):
            st_banner = (
                f'<p style="background:#FCECEE;border-left:3px solid #A61C31;padding:8px 10px;border-radius:4px;color:#7A1C24;margin-top:10px;">'
                f'<strong>Within-parent correlation warning ({html.escape(st_status)}):</strong> '
                f'&rho;<sub>drop</sub> = {rd_s} (&ge;0.30 target), &rho;<sub>part</sub> = {rp_s} (&ge;0.50 target). '
                f'Pruned core may lose target-state coherence; inspect canonical pathway markers before deployment.</p>'
            )
        elif st_status == "NOT_EVALUABLE":
            st_banner = (
                '<p style="color:#526071;margin-top:8px;font-size:12.5px;">'
                'Within-parent state correlation screen: <strong>NOT_EVALUABLE</strong> (&lt;2 dropped genes or insufficient parent coverage).</p>'
            )
        else:
            st_banner = (
                f'<p style="background:#EEF7F3;border-left:3px solid #0A6C49;padding:8px 10px;border-radius:4px;color:#0A6C49;margin-top:10px;">'
                f'<strong>Within-parent correlation screen ({html.escape(st_status)}):</strong> '
                f'&rho;<sub>drop</sub> = {rd_s}, &rho;<sub>part</sub> = {rp_s} (patient-level midrank across reference cancers; also verify canonical pathway genes).</p>'
            )
        pruning_html = f"""
        <div class="card" style="border-left:4px solid #0A6C49;">
          <h2>Fidelity-Guided Pruning Proposal ({html.escape(pr['status'])})</h2>
          <p>Retaining genes with pan-cancer enrichment <strong>R &ge; {pr['R_min_threshold']:.1f}&times;</strong> keeps
             <strong>{pr['n_kept']} / {audit_res['n_genes_matched']}</strong> core genes (dropping {pr['n_dropped']} cross-lineage contaminants):</p>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-lbl">Pruned Verdict</div><div class="kpi-val">{_badge(pr['pruned_traffic_light'])}</div></div>
            <div class="kpi"><div class="kpi-lbl">Median Parent Mol Share</div><div class="kpi-val">{_fmt_pct(audit_res['med_mol_share_parent'])} &rarr; {_fmt_pct(pr['pruned_med_mol_share'])}</div></div>
            <div class="kpi"><div class="kpi-lbl">Median Enrichment (R)</div><div class="kpi-val">{_fmt_num(audit_res['med_R_parent'], '×', 1)} &rarr; {_fmt_num(pr['pruned_med_R'], '×', 1)}</div></div>
            <div class="kpi"><div class="kpi-lbl">DepMap Epithelial log2</div><div class="kpi-val">{_fmt_num(audit_res['depmap_epi_mean_log2'])} &rarr; {_fmt_num(pr['pruned_depmap_mean_log2'])}</div></div>
          </div>
          {st_banner}
          <p style="margin-top:10px;"><strong>Retained Core Genes:</strong><br>{kept_chips}</p>
        </div>
        """
    else:
        extra_kpi = ""
        if "pruned_med_mol_share" in pr:
            extra_kpi = (
                f'<div class="kpi-grid">'
                f'<div class="kpi"><div class="kpi-lbl">Best Pruned Verdict</div><div class="kpi-val">{_badge(pr["pruned_traffic_light"])}</div></div>'
                f'<div class="kpi"><div class="kpi-lbl">Pruned Mol Share</div><div class="kpi-val">{_fmt_pct(audit_res["med_mol_share_parent"])} &rarr; {_fmt_pct(pr["pruned_med_mol_share"])}</div></div>'
                f'<div class="kpi"><div class="kpi-lbl">Pruned Enrichment (R)</div><div class="kpi-val">{_fmt_num(audit_res["med_R_parent"], "×", 1)} &rarr; {_fmt_num(pr["pruned_med_R"], "×", 1)}</div></div>'
                f'<div class="kpi"><div class="kpi-lbl">Genes &ge; {pr["R_min_threshold"]:.0f}&times;</div><div class="kpi-val">{pr["n_kept"]} / {audit_res["n_genes_matched"]}</div></div>'
                f'</div>'
            )
        pruning_html = f"""
        <div class="card" style="border-left:4px solid #A61C31;">
          <h2>Fidelity-Guided Pruning Proposal ({html.escape(pr['status'])})</h2>
          <p>{html.escape(pr['recommendation'])}</p>
          {extra_kpi}
        </div>
        """

    # Top 30 per-gene diagnostics table
    gene_rows_html = []
    for gr in audit_res["per_gene"][:40]:
        act_col = "#0A6C49" if gr["pruning_action"] == "KEEP" else "#A61C31"
        gene_rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(gr['gene'])}</code></td>"
            f"<td>{_fmt_num(gr['med_R_parent'], '×', 2)}</td>"
            f"<td>{_fmt_pct(gr['mean_mol_share_parent'])}</td>"
            f"<td>{html.escape(gr['dominant_bulk_lineage'])}</td>"
            f"<td>{_fmt_num(gr['depmap_epi_med_log2'])}</td>"
            f"<td>{_fmt_pct(gr['depmap_epi_frac_ge1'])}</td>"
            f"<td style='color:{act_col};font-weight:700;'>{html.escape(gr['pruning_action'])}</td>"
            f"</tr>"
        )

    # Optional Axis 2 Statistical Gate block
    stats_html = ""
    if stats_res is not None:
        warn_li = "".join(f"<li>{html.escape(w)}</li>" for w in stats_res.get("warnings", []))
        stats_html = f"""
        <div class="card">
          <h2>Axis 2 — Statistical Pre-Deployment Gate (Eq. 2 &amp; Gene Covariance)</h2>
          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-lbl">Patient-Level AUC (95% CI)</div><div class="kpi-val">{stats_res['patient_auc_zscore']:.3f} ({stats_res['patient_auc_ci95_lo']:.3f}–{stats_res['patient_auc_ci95_hi']:.3f})</div></div>
            <div class="kpi"><div class="kpi-lbl">Welch z / Eq.(2) &Phi;(z)</div><div class="kpi-val">{stats_res['welch_z']:+.2f} / {stats_res.get('eq2_group_sim_phi_z', stats_res['eq1_group_sim_phi_z']):.3f}</div></div>
            <div class="kpi"><div class="kpi-lbl">Mean Gene r / SD Shrink</div><div class="kpi-val">{stats_res['mean_pairwise_gene_r']:.3f} / {stats_res['indep_gene_sd_shrinkage_x']:.2f}&times;</div></div>
            <div class="kpi"><div class="kpi-lbl">Group-Sim Bias Risk</div><div class="kpi-val">{_badge('RED' if stats_res['group_sim_distortion_risk']=='HIGH' else ('AMBER' if stats_res['group_sim_distortion_risk']=='MODERATE' else 'GREEN'))}</div></div>
          </div>
          {f'<ul style="margin-top:10px;color:#7A1C24;">{warn_li}</ul>' if warn_li else '<p style="color:#0A6C49;">No simulation distortion flags detected.</p>'}
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SigOrigin Pre-Deployment Audit — {sig}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background:#F6F8FA; color:#1B2430; margin:0; padding:24px; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .hero {{ background:#FFFFFF; border:1px solid #DCE3EB; border-radius:10px; padding:22px 26px; margin-bottom:18px; }}
  .hero h1 {{ margin:0 0 6px 0; font-size:22px; }}
  .sub {{ color:#526071; font-size:13.5px; margin-bottom:14px; }}
  .rec {{ background:#F8FAFC; border-left:4px solid #30638E; padding:12px 14px; border-radius:4px; font-size:14px; line-height:1.45; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:12px; margin-top:14px; }}
  .kpi {{ background:#F8FAFC; border:1px solid #E4EAF1; border-radius:8px; padding:10px 12px; }}
  .kpi-lbl {{ font-size:11.5px; color:#5A6978; text-transform:uppercase; letter-spacing:0.03em; }}
  .kpi-val {{ font-size:17px; font-weight:700; margin-top:4px; }}
  .card {{ background:#FFFFFF; border:1px solid #DCE3EB; border-radius:10px; padding:18px 22px; margin-bottom:18px; }}
  .card h2 {{ margin:0 0 10px 0; font-size:16.5px; color:#1B2430; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.8px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #EAEFF5; }}
  th {{ background:#F4F7FA; color:#3B4958; font-weight:600; }}
  .legend {{ font-size:11.5px; color:#526071; margin-top:8px; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; vertical-align:middle; }}
  .footer {{ text-align:center; font-size:11.5px; color:#7A8794; margin-top:14px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h1>SigOrigin Pre-Deployment Audit: {sig}</h1>
      <div>{_badge(tl)}</div>
    </div>
    <div class="sub">
      Named parent lineage: <strong>{par}</strong> &middot;
      Matched genes: <strong>{audit_res['n_genes_matched']} / {audit_res['n_genes_input']}</strong> &middot;
      Evaluation scope: <strong>{html.escape(audit_res['eval_scope'])}</strong>
    </div>
    <div class="rec">{html.escape(audit_res['recommendation'])}</div>
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-lbl">Median Parent Mol Share</div><div class="kpi-val">{_fmt_pct(audit_res['med_mol_share_parent'])}</div></div>
      <div class="kpi"><div class="kpi-lbl">Median Parent Shapley</div><div class="kpi-val">{_fmt_pct(audit_res['med_shapley_parent'])}</div></div>
      <div class="kpi"><div class="kpi-lbl">Median Relative Density (R)</div><div class="kpi-val">{_fmt_num(audit_res['med_R_parent'], '×', 1)}</div></div>
      <div class="kpi"><div class="kpi-lbl">DepMap 889 Epi Lines</div><div class="kpi-val">{_fmt_num(audit_res['depmap_epi_mean_log2'])} log2 ({_fmt_pct(audit_res['depmap_epi_frac_ge1'])})</div></div>
    </div>
  </div>

  {stats_html}

  <div class="card">
    <h2>Axis 1 — Pan-Cancer Provenance Table (Eq. 1 &amp; Exact 7-Lineage Shapley)</h2>
    <table>
      <thead>
        <tr>
          <th>Tissue / Cancer</th><th>Verdict</th><th>Parent f</th><th>Density R</th>
          <th>Required R50</th><th>Mol Share</th><th>Shapley</th><th>Leader</th><th>7-Lineage Shapley</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
    <div class="legend">
      *Granulocyte-inclusive scRNA cohorts (CRC, NSCLC, PDAC, HNSCC). Traffic-Light contours:
      <strong>GREEN</strong> Share &ge; 50% (&Omega; &ge; 1); <strong>AMBER</strong> 20–50%; <strong>RED</strong> &lt; 20%.<br>
      Lineage bar colors:
      <span class="dot" style="background:#00798C"></span>Neutrophil &nbsp;
      <span class="dot" style="background:#EDAE49"></span>Myeloid &nbsp;
      <span class="dot" style="background:#D1495B"></span>Epithelial &nbsp;
      <span class="dot" style="background:#30638E"></span>T/NK &nbsp;
      <span class="dot" style="background:#7B5EA7"></span>B/Plasma &nbsp;
      <span class="dot" style="background:#66A182"></span>Stroma &nbsp;
      <span class="dot" style="background:#B8C0C8"></span>Other
    </div>
  </div>

  {pruning_html}

  <div class="card">
    <h2>Per-Gene Provenance &amp; Contaminant Diagnostics (Top {min(40, len(audit_res['per_gene']))} of {len(audit_res['per_gene'])})</h2>
    <table>
      <thead>
        <tr>
          <th>Gene</th><th>Median R (Parent)</th><th>Mean Parent Share</th>
          <th>Dominant Bulk Lineage</th><th>DepMap Epi log2</th><th>DepMap &ge;1 TPM</th><th>Pruning Action</th>
        </tr>
      </thead>
      <tbody>{''.join(gene_rows_html)}</tbody>
    </table>
  </div>

  <div class="footer">Generated by <strong>sigorigin v0.1.0</strong> &middot; Reference Atlas: 145 primary solid tumors (9 cancers) + 16 paired blood + 889 DepMap 24Q4 epithelial cancer cell lines.</div>
</div>
</body>
</html>
"""
