"""Synchronize all official submission deliverables with clean public naming (no internal draft/date tags):
  1. Update manuscript/Supplementary Data 1.xlsx (39 sheets + clean Read me);
  2. Build clean public_release/ tree (semantic folder & file names: pan_literature_audit/,
     fibroblast_s05_validation/, clinical_pancohort_benchmark/, clinical_and_mechanism_audit/,
     figure_index/; removing obsolete draft scripts and internal upgrade/route2/date prefixes);
  3. Rebuild manuscript/Analysis code.zip from clean public_release/;
  4. Rebuild manuscript/Source data.zip with clean semantic subfolders, updated Figure_panel_index.tsv,
     and accurate current README.txt matching Figs. 1-6, SFigs. 1-17 and STables 1-18;
  5. Sync manuscript/bioRxiv_submission/ with latest 450-DPI Main PDF, SI PDF & Supplementary Data 1.xlsx.
"""
import os
import shutil
import zipfile
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
PAN_RES = DATA / "pan_literature_audit/results"
MS = ROOT / "manuscript"
BIO = MS / "bioRxiv_submission"
CODE_PAN = ROOT / "source code/pan_literature_audit"
PUB = ROOT / "source code/public_release"
PANEL_IDX = ROOT / "source code/figure_index/Figure_panel_index.tsv"
MAIN_STEM = "When single-cell gene signatures lose their cellular specificity in bulk tumors"

HEADER_FILL = PatternFill(start_color="E9EEF0", end_color="E9EEF0", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True)

# Clean semantic mapping for public release & Source data.zip (eliminating internal date/iteration tags)
DIR_RENAMES = {
    "pan_literature_audit": "pan_literature_audit",
    "fibroblast_s05_validation": "fibroblast_s05_validation",
    "clinical_pancohort_benchmark": "clinical_pancohort_benchmark",
    "clinical_and_mechanism_audit": "clinical_and_mechanism_audit",
    "figure_index": "figure_index",
}

FILE_PREFIX_RENAMES = [
    ("loco_", "loco_"),
    ("extended_", "extended_"),
    ("tcga_deconv_", "tcga_deconv_"),
    ("render_manuscript.py", "render_manuscript.py"),
    ("sync_deliverables.py", "sync_deliverables.py"),
    ("05_make_compendium_figures.py", "05_make_compendium_figures.py"),
    ("06_loco_loco_traffic_light.py", "06_loco_traffic_light.py"),
    ("07_loco_loco_pruning_and_validation.py", "07_loco_pruning_and_validation.py"),
    ("08_make_loco_figure.py", "08_make_loco_figure.py"),
    ("10_crosspatient_variance_and_nnls_loco.py", "10_crosspatient_variance_and_nnls_loco.py"),
    ("sota_01_loco_switchers_and_medratio.py", "sota_01_loco_switchers_and_medratio.py"),
    ("sota_02_bayesprism_prep.py", "sota_02_bayesprism_prep.py"),
    ("sota_02_bayesprism_worker.R", "sota_02_bayesprism_worker.R"),
    ("sota_02_bayesprism_eval.py", "sota_02_bayesprism_eval.py"),
    ("sota_03_tcga_prep.py", "sota_03_tcga_prep.py"),
    ("sota_03_tcga_epic_quantiseq_worker.R", "sota_03_tcga_epic_quantiseq_worker.R"),
    ("sota_03_tcga_sota_eval.py", "sota_03_tcga_sota_eval.py"),
]

DROP_PUBLIC_FILES = {"make_routeB_main_figures.py"}

SOURCE_DATA_README = """Source data for:
"When single-cell gene signatures lose their cellular specificity in bulk tumors"

Authoritative display-to-file mapping:
  See Figure_panel_index.tsv in this directory for the exact mapping of every display item
  (Figs. 1-6, Supplementary Figs. 1-19 and Supplementary Tables 10-18) to its source files.

Directory summary:
  - pan_literature_audit/          : 141-signature open-access compendium, 9-cancer scRNA-seq + blood
                                     attribution (161 specimens; Fig. 1b source table), cross-patient variance
                                     bridge (8-cohort, 8-cancer, 9-cancer and target-only ablation), DepMap 889
                                     lines, intact CRC GeoMx, BRCA24 matched physical bulk, 32-signature
                                     IMvigor210 group simulation, 1,260-pair LOCO calibration (fold manifest,
                                     sensitivity matrix, prospective training-only switchers, L2CO 36-pair
                                     ranking, matched Top-287 operating characteristics, exact/NNLS/median-ratio
                                     & matched BRCA24), 68-signature strict fold-specific pruning correlation
                                     screen & CLI parity audit, Pan-TCGA 8,620-tumor dual non-RNA validation
                                     (DNA purity & 450K methylation leukocyte fraction), 30-cancer composition
                                     calibration (median-ratio vs quanTIseq, EPIC & NNLS on both RSEM-CPM and
                                     GENCODE v22 length-normalized TPM) and official BayesPrism 2.2.3 / RefPost
                                     / SubHiRes deconvolution recovery & conditional bleed-through benchmark
                                     (Figs. 1-4, 6e; Supplementary Figs. 16-18; Supplementary Tables 13-18).
  - open_group_simulation/         : 270-design open response-group simulation benchmark in IMvigor210
                                     (Fig. 6f; Supplementary Figs. 4, 15, 18; Supplementary Tables 5-6).
  - clinical_and_mechanism_audit/  : Nine-cohort clinical AUCs & paired DeLong contrasts, rank-dependence
                                     restoration, tumor-only single-cell series, melanoma compartment audit and
                                     DepMap/PDX NeutIFN-15 tables (Fig. 6c,f; Supplementary Figs. 8, 9, 11, 14, 18-19).
  - clinical_pancohort_benchmark/  : Pan-cohort correlations, eight-cohort OS Cox meta-analysis (n = 835),
                                     incremental response fit, multi-cohort/multi-method simulations, quantitative
                                     GeoMx summaries and pilot 28-signature x 4-cancer phase table
                                     (Fig. 6d; Supplementary Figs. 1, 5, 19; Supplementary Tables 10-11).
  - fibroblast_s05_validation/     : Non-interferon EcoTyper Fibroblast S05 vs S03 validation across DepMap,
                                     PDXs, CRC GeoMx, Visium HD and nine clinical bulk cohorts
                                     (Fig. 5; Supplementary Fig. 12; Supplementary Table 12).
  - clinical_reanalysis/           : Published vs measured NeutIFN-15 & IFN-gamma-6 clinical scores (Fig. 6c; SFig. 19a-b).
  - spatial_validation/            : Visium HD section summaries and CRC CODEX patient protein tables (Fig. 6b; SFig. 10).
  - tumor_attribution/             : External tumor-only single-cell cohort attribution tables (Supplementary Fig. 8).
  - deconvolution_audit/           : Circulating epithelial label audit and blinded recovery controls.

Note on legacy root filenames:
  Root-level tables with historical filenames (e.g., Figure_1.xlsx, Figure_2.xlsx, Figure_3b_*.tsv,
  Figure_4*.tsv, Supplementary_Figure_1..7*.tsv/.xlsx) retain their original filenames to preserve
  exact path compatibility with archived analysis scripts; Figure_panel_index.tsv maps every file to
  its current display number (e.g., Figure_1.xlsx -> Fig. 6a & SFig. 19d; Figure_2.xlsx -> SFigs. 13 & 19c;
  Figure_4a_b_organoid_RNA.tsv -> Supplementary Fig. 14).
"""


def clean_rel_name(name: str) -> str:
    out = name
    for old, new in DIR_RENAMES.items():
        out = out.replace(old, new)
    for old, new in FILE_PREFIX_RENAMES:
        out = out.replace(old, new)
    return out


def clean_text_refs(text: str) -> str:
    out = text
    for old, new in DIR_RENAMES.items():
        out = out.replace(old, new)
    for old, new in FILE_PREFIX_RENAMES:
        out = out.replace(old, new)
    return out


def write_df_sheet(wb, name: str, df: pd.DataFrame):
    assert len(name) <= 31, f"Sheet name too long: {name}"
    if name in wb.sheetnames:
        idx = wb.sheetnames.index(name)
        del wb[name]
        ws = wb.create_sheet(title=name, index=idx)
    else:
        ws = wb.create_sheet(title=name)
    ws.append(list(df.columns))
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for row in df.itertuples(index=False, name=None):
        clean = [None if (isinstance(v, float) and pd.isna(v)) else v for v in row]
        ws.append(clean)
    ws.freeze_panes = "A2"


def update_supplementary_data_1():
    sd1_path = MS / "Supplementary Data 1.xlsx"
    wb = openpyxl.load_workbook(sd1_path)
    ws_rm = wb["Read me"]
    additions = [
        (
            "141-sig OA catalog & checksums",
            "141-sig OA catalog records all 141 primary-source open-access signatures from 26 studies (domain, construction design_type, DOI, source file and gene count), alongside OA source SHA-256 digests (Figs. 1-2, Supplementary Table 13).",
        ),
        (
            "141-sig 4-modal & 9-cancer audit",
            "141-sig 4-modal audit and 9-cancer by cancer report exact equation (1) molecular shares, seven-lineage Shapley leadership, DepMap 24Q4 889-line epithelial expression, intact CRC GeoMx PanCK+ vs PanCK- polarity and 24 matched physical bulk-scRNA breast tumors (GSE176078) across 145 primary solid tumors and 16 paired blood specimens (Figs. 1-2).",
        ),
        (
            "32-sig IMvigor210 group sim",
            "32-sig group sim reports two-sided equation (2) simulation collapse and covariance-restored recovery across 32 flagship open-access signatures spanning all six domains in IMvigor210 (n = 298, 32 seeds per signature; Fig. 6e, Supplementary Fig. 18a).",
        ),
        (
            "LOCO traffic-light & pruning",
            "LOCO bulk f_hat (1,260 out-of-cancer predictions across 9 held-out solid cancers with exact scRNA, zero-scRNA bulk-NNLS and cross-platform median-ratio f_hat), LOCO fold manifest, LOCO sensitivity (all-1,260, granulocyte-eligible 1,170, non-two-marker 980, 88 retrospective switchers [422 pos] and prospective training-only switchers [764 pairs]), LOCO L2CO ranking (zero-artifact 36 cancer-pair ranking), LOCO op. chars (default and matched Top-287 FP/PPV), BRCA24 matched24, LOCO 88 switchers, LOCO pruning summary (140 signatures), Pruning strict screen (strict fold-specific dual-threshold within-parent correlation screen: 14 pass vs 6 fail + 4 pure rare anchors; with 20/20 SigOrigin CLI parity audit), Cross-pat GSVA bridge (8 scRNA cohorts, n=134 tumors) and Pruning 4-modal val report independent out-of-cancer validation of the provenance standard packaged in sigorigin (Figs. 1, 3 and 4, Supplementary Tables 14-15).",
        ),
        (
            "Pan-TCGA dual non-RNA validation",
            "TCGA 141-sig DualDNA (141 signatures across 22 epithelial carcinomas n=7,179 [12 unseen n=3,109] vs DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction), TCGA 30-cancer Calib & TCGA lenTPM vs RSEM (zero-scRNA Median-Ratio and NNLS benchmarked against official quantiseqr 1.22.0 and EPIC 1.1.7 across 8,620 primary solid tumors on both RSEM-CPM and GENCODE v22 length-normalized TPM, including 8 non-epithelial negative controls) and TCGA Pruning Audit (34 altered non-epithelial cores across 7,179 carcinomas; Figs. 2d-e, 3d, Supplementary Fig. 16, Supplementary Table 17).",
        ),
        (
            "Deconvolution recovery benchmark",
            "Deconv CRC+NSCLC BP (264 strictly held-out LOCO pairs comparing Direct bulk, official BayesPrism 2.2.3 [Gibbs Z and updated psi_env], RefPost, SubHiRes and OracleSub across realized and prospective bulk-predicted tiers, reporting par|epi, baseline rho(P,E) and conditional bleed-through rho(X,E|P)) and Deconv BRCA24 BP (114 non-epithelial signatures on 24 real physical bulk breast tumors including conditional bleed-through and paired decontamination Delta-bleed; Fig. 4c-d, Supplementary Fig. 17, Supplementary Table 18).",
        ),
    ]
    # Remove stale key if renamed
    for r in range(ws_rm.max_row, 0, -1):
        if str(ws_rm.cell(r, 1).value or "").strip() == "Deconvolution rescue ceiling":
            ws_rm.delete_rows(r, 1)
    for k, v in additions:
        found_row = None
        for r in range(1, ws_rm.max_row + 1):
            if str(ws_rm.cell(r, 1).value or "").strip() == k:
                found_row = r
                break
        if found_row is not None:
            ws_rm.cell(found_row, 2).value = v
        else:
            ws_rm.append([k, v])

    sheets = [
        ("141-sig OA catalog",       pd.read_table(PAN_RES / "oa_compendium_catalog.tsv")),
        ("OA source SHA256",         pd.read_table(PAN_RES / "oa_sources_sha256.tsv")),
        ("141-sig 4-modal audit",    pd.read_table(PAN_RES / "master_141sigs_multimodal_audit.tsv")),
        ("9-cancer by cancer",       pd.read_table(PAN_RES / "pan_literature_by_cancer.tsv")),
        ("Cross-pat GSVA bridge",    pd.read_table(PAN_RES / "extended_crosspatient_gsva_bridge.tsv")),
        ("32-sig group sim",         pd.read_table(PAN_RES / "expanded_multisig_group_sim_32seeds.tsv")),
        ("LOCO bulk f_hat",          pd.read_table(PAN_RES / "loco_with_bulk_fhat_and_medratio.tsv")),
        ("LOCO fold manifest",       pd.read_table(PAN_RES / "loco_fold_manifest.tsv")),
        ("LOCO sensitivity",         pd.read_table(PAN_RES / "loco_sensitivity_matrix.tsv")),
        ("LOCO L2CO ranking",        pd.read_table(PAN_RES / "loco_l2co_pairwise_ranking.tsv")),
        ("LOCO op. chars",           pd.read_table(PAN_RES / "loco_operating_characteristics.tsv")),
        ("BRCA24 matched24",         pd.read_table(PAN_RES / "brca24_matched24_benchmark.tsv")),
        ("LOCO 88 switchers",        pd.read_table(PAN_RES / "loco_switchers_summary.tsv")),
        ("LOCO pruning summary",     pd.read_table(PAN_RES / "loco_loco_pruning_summary.tsv")),
        ("Pruning strict screen",    pd.read_table(PAN_RES / "pruning_strict_summary.tsv")),
        ("SigOrigin CLI parity",     pd.read_table(PAN_RES / "sigorigin_cli_parity_audit.tsv")),
        ("Pruning 4-modal val",      pd.read_table(PAN_RES / "loco_pruning_multimodal_validation.tsv")),
        ("TCGA 141-sig DualDNA",     pd.read_table(PAN_RES / "tcga_141sigs_dual_dna_audit.tsv")),
        ("TCGA 30-cancer Calib",     pd.read_table(PAN_RES / "tcga_30cancers_sota_epic_quantiseq.tsv")),
        ("TCGA lenTPM vs RSEM",      pd.read_table(PAN_RES / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv")),
        ("TCGA Pruning Audit",       pd.read_table(PAN_RES / "tcga_pruning_deep_diagnostics.tsv")),
        ("Deconv CRC+NSCLC BP",      pd.read_table(PAN_RES / "granulocyte_tumors_deconv_bayesprism.tsv")),
        ("Deconv BRCA24 BP",         pd.read_table(PAN_RES / "brca24_physical_bulk_deconv_bayesprism.tsv")),
    ]
    for old_sh in ("LOCO traffic-light", "Deconv Ceiling CRC+NSCLC", "Deconv Ceiling BRCA24", "Pruning state-pres."):
        if old_sh in wb.sheetnames:
            del wb[old_sh]
    for sname, df in sheets:
        write_df_sheet(wb, sname, df)

    wb.save(sd1_path)
    print(f"[XLSX] Updated {sd1_path.name} ({len(wb.sheetnames)} sheets, {sd1_path.stat().st_size / 1e6:.2f} MB)")


def clean_and_sync_public_release_and_code_zip():
    # 1. Rename any legacy dated subdirectories in public_release/analysis/ -> clean semantic directories
    ana = PUB / "analysis"
    for old_d, new_d in DIR_RENAMES.items():
        p_old = ana / old_d
        p_new = ana / new_d
        if p_old.exists():
            if p_new.exists():
                shutil.rmtree(p_new)
            p_old.rename(p_new)

    # 2. Sync clean Figure_panel_index.tsv into figure_index/
    fig_idx_dir = ana / "figure_index"
    fig_idx_dir.mkdir(parents=True, exist_ok=True)
    clean_idx_txt = clean_text_refs(PANEL_IDX.read_text(encoding="utf-8"))
    (fig_idx_dir / "Figure_panel_index.tsv").write_text(clean_idx_txt, encoding="utf-8")

    # 2b. Sync latest sigorigin package into public_release/tools/sigorigin/
    src_sig = ROOT / "source code/sigorigin"
    dst_sig = PUB / "tools/sigorigin"
    if src_sig.exists():
        if dst_sig.exists():
            shutil.rmtree(dst_sig)
        shutil.copytree(src_sig, dst_sig, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", "sigorigin.egg-info"))

    # 3. Sync clean pan_literature_audit/ scripts + reference_tables/
    dst_pan = ana / "pan_literature_audit"
    if dst_pan.exists():
        shutil.rmtree(dst_pan)
    dst_pan.mkdir(parents=True, exist_ok=True)
    for f in sorted(CODE_PAN.iterdir()):
        if f.is_file() and f.suffix in {".py", ".R", ".md"} and f.name not in DROP_PUBLIC_FILES:
            new_fn = clean_rel_name(f.name)
            (dst_pan / new_fn).write_text(clean_text_refs(f.read_text(encoding="utf-8")), encoding="utf-8")

    ref_dir = dst_pan / "reference_tables"
    ref_dir.mkdir(exist_ok=True)
    keep_refs = [
        "oa_compendium_catalog.tsv",
        "oa_compendium_membership.tsv",
        "oa_sources_sha256.tsv",
        "master_141sigs_multimodal_audit.tsv",
        "expanded_multisig_group_sim_32seeds.tsv",
        "loco_loco_per_cancer_auc.tsv",
        "loco_loco_pruning_summary.tsv",
        "loco_pruning_multimodal_validation.tsv",
        "loco_geomx_pruning_validation.tsv",
        "extended_crosspatient_gsva_bridge.tsv",
        "extended_pruning_state_preservation.tsv",
        "extended_loco_with_bulk_fhat.tsv",
        "loco_with_bulk_fhat_and_medratio.tsv",
        "loco_fold_manifest.tsv",
        "loco_sensitivity_matrix.tsv",
        "loco_l2co_pairwise_ranking.tsv",
        "loco_operating_characteristics.tsv",
        "brca24_matched24_benchmark.tsv",
        "loco_switchers_summary.tsv",
        "pruning_strict_summary.tsv",
        "sigorigin_cli_parity_audit.tsv",
        "tcga_141sigs_dual_dna_audit.tsv",
        "tcga_30cancers_composition_calibration.tsv",
        "tcga_30cancers_sota_epic_quantiseq.tsv",
        "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv",
        "tcga_pruning_deep_diagnostics.tsv",
        "granulocyte_tumors_deconv_ceiling.tsv",
        "brca24_physical_bulk_deconv_ceiling.tsv",
        "granulocyte_tumors_deconv_bayesprism.tsv",
        "brca24_physical_bulk_deconv_bayesprism.tsv",
        "fig1b_points.tsv.gz",
    ]
    for fn in keep_refs:
        shutil.copy2(PAN_RES / fn, ref_dir / clean_rel_name(fn))

    # 4. Rewrite all text references across public_release/ so zero stale dated paths remain
    skip_dirs = {".git", ".venv", ".pytest_cache", "__pycache__", "sigorigin.egg-info"}
    for root, dirs, files in os.walk(PUB):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in files:
            fp = Path(root) / fn
            if fp.suffix in {".py", ".R", ".md", ".tsv", ".txt"}:
                orig = fp.read_text(encoding="utf-8", errors="ignore")
                upd = clean_text_refs(orig)
                # Also update verify_source_tables.py old figure labels if present
                if fn == "verify_source_tables.py":
                    upd = upd.replace("Fig. 7 exact specimen-level", "Pilot 4-cancer (STable 11) exact specimen-level")
                    upd = upd.replace("Fig. 7 phase diagram", "Pilot 4-cancer (STable 11) phase diagram")
                    upd = upd.replace("Fig. 8 Fibroblast S05", "Fig. 5 Fibroblast S05")
                    upd = upd.replace("Fig. 8a DepMap", "Fig. 5a DepMap")
                    upd = upd.replace("Fig. 8b GeoMx", "Fig. 5b GeoMx")
                if upd != orig:
                    fp.write_text(upd, encoding="utf-8")

    # 5. Rebuild manuscript/Analysis code.zip cleanly
    zip_path = MS / "Analysis code.zip"
    tmp_zip = MS / "Analysis code.tmp.zip"
    skip_suffixes = {".pyc", ".tmp"}
    count = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, dirs, files in os.walk(PUB):
            dirs[:] = sorted(d for d in dirs if d not in skip_dirs)
            for fn in sorted(files):
                fp = Path(root) / fn
                if fp.suffix in skip_suffixes:
                    continue
                rel = fp.relative_to(PUB).as_posix()
                zf.write(fp, f"sigorigin/{rel}")
                count += 1
    tmp_zip.replace(zip_path)
    print(f"[ZIP]  Rebuilt clean {zip_path.name} ({count} files, {zip_path.stat().st_size / 1e6:.2f} MB)")


def rebuild_source_data_zip():
    old_zip = MS / "Source data.zip"
    tmp_zip = MS / "Source data.tmp.zip"
    kept = 0
    added = 0
    seen_out = set()
    with zipfile.ZipFile(old_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for info in zin.infolist():
            name = info.filename
            if (
                name.startswith("pan_literature_audit/")
                or name.startswith("pan_literature_audit/")
                or name in ("Figure_panel_index.tsv", "README.txt")
            ):
                continue
            new_name = clean_rel_name(name)
            if new_name in seen_out:
                continue
            seen_out.add(new_name)
            raw = zin.read(name)
            zout.writestr(new_name, raw)
            kept += 1
        # Write accurate current README.txt and clean Figure_panel_index.tsv
        zout.writestr("README.txt", SOURCE_DATA_README.encode("utf-8"))
        zout.writestr("Figure_panel_index.tsv", clean_text_refs(PANEL_IDX.read_text(encoding="utf-8")).encode("utf-8"))
        added += 2
        for f in sorted(PAN_RES.iterdir()):
            if f.is_file() and f.suffix in {".tsv", ".gz"}:
                arc = f"pan_literature_audit/{clean_rel_name(f.name)}"
                zout.write(f, arc)
                added += 1
    tmp_zip.replace(old_zip)
    print(f"[ZIP]  Rebuilt clean {old_zip.name} ({kept} preserved/renamed + {added} added = {kept + added} files, {old_zip.stat().st_size / 1e6:.2f} MB)")


def sync_biorxiv():
    BIO.mkdir(exist_ok=True)
    for stale in (
        "Lineage_fidelity_and_response-group_simulation_bias_in_bulk_tumor_immune_signatures.pdf",
        "Cellular_provenance_and_simulation_bias_in_bulk_tumor_microenvironment_signatures.pdf",
    ):
        old_pdf = BIO / stale
        if old_pdf.exists():
            old_pdf.unlink()
    shutil.copy2(MS / f"{MAIN_STEM}.pdf", BIO / "When_single-cell_gene_signatures_lose_their_cellular_specificity_in_bulk_tumors.pdf")
    shutil.copy2(MS / "Supplementary Information.pdf", BIO / "Supplementary_Information.pdf")
    shutil.copy2(MS / "Supplementary Data 1.xlsx", BIO / "Supplementary_Data_1.xlsx")
    print("[BIO]  Synced manuscript/bioRxiv_submission/ (Main PDF, SI PDF, Supplementary_Data_1.xlsx)")


if __name__ == "__main__":
    update_supplementary_data_1()
    clean_and_sync_public_release_and_code_zip()
    rebuild_source_data_zip()
    sync_biorxiv()
