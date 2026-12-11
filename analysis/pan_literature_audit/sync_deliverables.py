"""Synchronize all official submission deliverables with clean public naming (no internal draft/date tags):
  1. Update manuscript/Supplementary Data 1.xlsx (complete canonical Rev2 sheets + clean Read me);
  2. Build clean public_release/ tree (semantic folder & file names: pan_literature_audit/,
     fibroblast_s05_validation/, clinical_pancohort_benchmark/, clinical_and_mechanism_audit/,
     figure_index/; removing obsolete draft/conflicting scripts and internal upgrade/route2/rev2/date prefixes);
  3. Rebuild manuscript/Analysis code.zip from clean public_release/;
  4. Rebuild manuscript/Source data.zip with clean semantic subfolders, updated Figure_panel_index.tsv,
     and accurate current README.txt matching Figs. 1-6, SFigs. 1-20 and STables 1-18;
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
    ("make_sfig20_mechanistic_controls.py", "make_sfig20_mechanistic_controls.py"),
    ("singler_01_reannotate_pdac_bladder_singler.R", "singler_01_reannotate_pdac_bladder_singler.R"),
    ("singler_01b_reannotate_pdac_singler.R", "singler_01b_reannotate_pdac_singler.R"),
    ("derivation_02_controlled_derivation_r1m2.py", "derivation_02_controlled_derivation_r1m2.py"),
    ("derivation_02b_rebuild_atlas_and_eval_r1m2.py", "derivation_02b_rebuild_atlas_and_eval_r1m2.py"),
    ("loco_04_rebuild_bundle_and_loco.py", "loco_04_rebuild_bundle_and_loco.py"),
    ("pruning_04b_pruning_tcga_crosspat.py", "pruning_04b_pruning_tcga_crosspat.py"),
    ("pruning_04c_sync_master_and_pruning.py", "pruning_04c_sync_master_and_pruning.py"),
    ("deconv_05_unified_deconv_and_semisynth.py", "deconv_05_unified_deconv_and_semisynth.py"),
    ("sync_06a_sync_official_results.py", "sync_06a_sync_official_results.py"),
    ("sync_06b_tcga_sfig16_sync.py", "sync_06b_tcga_sfig16_sync.py"),
    ("sync_06c_sync_manifest_and_cli_parity.py", "sync_06c_sync_manifest_and_cli_parity.py"),
    ("06_loco_loco_traffic_light.py", "06_loco_traffic_light.py"),
    ("07_loco_loco_pruning_and_validation.py", "07_loco_pruning_and_validation.py"),
    ("10_crosspatient_variance_and_nnls_loco.py", "10_crosspatient_variance_and_nnls_loco.py"),
    ("sota_01_loco_switchers_and_medratio.py", "sota_01_loco_switchers_and_medratio.py"),
    ("sota_02_bayesprism_prep.py", "sota_02_bayesprism_prep.py"),
    ("sota_02_bayesprism_worker.R", "sota_02_bayesprism_worker.R"),
    ("sota_02_bayesprism_eval.py", "sota_02_bayesprism_eval.py"),
    ("sota_03_tcga_prep.py", "sota_03_tcga_prep.py"),
    ("sota_03_tcga_epic_quantiseq_worker.R", "sota_03_tcga_epic_quantiseq_worker.R"),
    ("sota_03_tcga_sota_eval.py", "sota_03_tcga_sota_eval.py"),
]

# Drop superseded / conflicting exploratory scripts from public_release (R2-M3 / R3-M2 clean archive)
DROP_PUBLIC_FILES = {
    "make_routeB_main_figures.py",
    "05_make_upgrade2_figures.py",
    "08_make_loco_figure.py",
    "check_geo_and_r.py",
    "download_brca_and_check_geo.py",
    "download_ovarian_pdac.py",
    "test_hnscc.R",
}

SOURCE_DATA_README = """Source data for:
"When single-cell gene signatures lose their cellular specificity in bulk tumors"

Authoritative display-to-file mapping:
  See Figure_panel_index.tsv in this directory for the exact mapping of every display item
  (Figs. 1-6, Supplementary Figs. 1-20 and Supplementary Tables 10-18) to its source files.

Directory summary:
  - pan_literature_audit/          : 141-signature open-access compendium (139 external published across 24
                                     primary studies + 2 curated canonical controls), 9-cancer scRNA-seq +
                                     paired blood attribution (145 solid tumors [112 primary + 33 metastatic]
                                     + 16 blood = 161 specimens; SingleR 2.16.0 PDAC/bladder annotation with
                                     archived two-marker sensitivity bounds; 19,036 defined pairs), 20-pair
                                     controlled signature derivation benchmark (BRCA_Wu & NSCLC_Salcher, k=20,
                                     evaluated on 8 held-out cancers), 24-study LOSO sensitivity, cross-patient
                                     variance bridge (8-cohort n=134 and 9-cancer n=145), DepMap 889 lines,
                                     intact CRC GeoMx, BRCA24 matched physical bulk, 32-signature IMvigor210
                                     group simulation, 1,260-pair exact-parity LOCO calibration (fold manifest,
                                     6-train-1-test 7-cancer retrained LOCO, sensitivity matrix, prospective
                                     training-only switchers, zero-artifact L2CO 36-pair & 21-pair ranking,
                                     overall and per-cancer matched Top-367 operating characteristics, 400x
                                     nested patient block bootstrap & matched BRCA24), 65-signature strict
                                     fold-specific pruning correlation screen (22/22 CLI parity & same-cancer
                                     melanoma clinical decoupling), Pan-TCGA 8,620-tumor dual non-RNA validation
                                     (DNA purity & 450K methylation leukocyte fraction; 10 seen epi, 12 unseen
                                     epi, 1 seen non-epi SKCM, 7 unseen non-epi), strictly cancer-excluded
                                     30-cancer composition calibration (median-ratio vs quanTIseq 1.22.0,
                                     EPIC 1.1.7 & NNLS on both RSEM-CPM and GENCODE v22 length-normalized TPM),
                                     non-overlapping Pan-TCGA pruning audit, unified official BayesPrism 2.2.3
                                     / RefPost / SubHiRes deconvolution recovery & signed/absolute conditional
                                     bleed-through benchmark (264 CRC/NSCLC LOCO pairs + 114 BRCA24 physical
                                     bulk pairs) and 132-signature NSCLC semi-synthetic orthogonal epithelial-
                                     perturbation control (Figs. 1-4, 6e; Supplementary Figs. 16-18, 20;
                                     Supplementary Tables 13-18).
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
            "141-sig OA catalog records all 141 open-access signatures (139 external published across 24 primary studies + 2 study-curated canonical controls; domain, construction design_type, DOI, source file and gene count), alongside OA source SHA-256 digests and 24-study LOSO sensitivity (Figs. 1-2, Supplementary Table 13).",
        ),
        (
            "141-sig 4-modal & 9-cancer audit",
            "141-sig 4-modal audit, 9-cancer by cancer, R1M1 PDAC-Bladder bounds, Cross-pat GSVA bridge (8 cohorts n=134) and Cross-pat 9c n145 report exact equation (1) molecular shares, seven-lineage Shapley leadership (SingleR 2.16.0 PDAC/bladder with original two-marker sensitivity bounds), DepMap 24Q4 889-line epithelial expression, intact CRC GeoMx PanCK+ vs PanCK- polarity and 24 matched physical bulk-scRNA breast tumors (GSE176078) across 145 solid tumors (112 primary + 33 metastatic) and 16 paired blood specimens (Figs. 1-2).",
        ),
        (
            "Controlled paired derivation",
            "R1M2 Controlled deriv. and R1M2 Derived sigs report the 20-pair controlled signature derivation benchmark (BRCA_Wu and NSCLC_Salcher, fixed k=20, within-lineage DE alone vs discovery cross-lineage R>=3x) evaluated across 8 held-out cancers for Shapley leadership and within-parent partial Spearman rho against strictly disjoint 40-gene state modules (Supplementary Fig. 20a,b).",
        ),
        (
            "32-sig IMvigor210 group sim",
            "32-sig group sim reports two-sided equation (2) simulation collapse and covariance-restored recovery across 32 flagship open-access signatures spanning all six domains in IMvigor210 (n = 298, 32 seeds per signature; Fig. 6e, Supplementary Fig. 18a).",
        ),
        (
            "LOCO traffic-light & pruning",
            "LOCO bulk f_hat (1,260 out-of-cancer predictions across 9 held-out solid cancers with exact 1,260/1,260 sigorigin parity), LOCO fold manifest, LOCO 7c retrained (6-train-1-test non-PDAC/bladder), LOCO sensitivity, LOCO L2CO ranking (36 pairs) & LOCO L2CO 7c (21 pairs), LOCO op. chars (default & overall/per-cancer matched Top-367 quotas), LOCO nested boot 400, BRCA24 matched24, LOCO switchers, Pruning strict screen (65 failing signatures, 22 cores: 17 Pass vs 5 Fail, 22/22 sigorigin CLI parity), Pruning by fold, Pruning 4-modal val and R3M4 Melanoma pruning (same-cancer clinical decoupling across 4 melanoma ICB cohorts) report independent out-of-cancer validation of sigorigin (Figs. 3-4, Supplementary Fig. 20d, Supplementary Tables 14-15).",
        ),
        (
            "Pan-TCGA dual non-RNA validation",
            "TCGA 141-sig DualDNA (141 signatures incl. Rooney2015_CYT across 22 epithelial carcinomas n=7,179 [10 seen n=4,070, 12 unseen n=3,109] vs DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction), TCGA lenTPM vs RSEM (strictly cancer-excluded zero-scRNA Median-Ratio and NNLS benchmarked against official quantiseqr 1.22.0 and EPIC 1.1.7 across 8,620 primary solid tumors [10 seen epi, 12 unseen epi, 1 seen non-epi SKCM, 7 unseen non-epi] on both RSEM-CPM and GENCODE v22 length-normalized TPM) and TCGA Pruning non-ovlp (22 non-overlapping pruned non-epithelial cores across 7,179 carcinomas; Figs. 2d-e, 3d, Supplementary Fig. 16, Supplementary Table 17).",
        ),
        (
            "Deconvolution & orthogonal ctrl",
            "Deconv CRC+NSCLC BP (264 strictly held-out LOCO pairs unified across Direct, official BayesPrism 2.2.3 [Gibbs Z and updated psi_env], RefPost, SubHiRes and OracleSub with signed and absolute conditional bleed-through), Deconv BRCA24 BP (114 non-epithelial signatures on 24 real physical bulk breast tumors) and Semi-synth orthog. (132 NSCLC signatures under controlled orthogonal epithelial perturbation, true rho(P,E)=-0.037; Fig. 4c-d, Supplementary Figs. 17 & 20c, Supplementary Table 18).",
        ),
    ]
    for stale_key in ("Deconvolution rescue ceiling", "Deconvolution recovery benchmark"):
        for r in range(ws_rm.max_row, 0, -1):
            if str(ws_rm.cell(r, 1).value or "").strip() == stale_key:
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
        ("R1M1 PDAC-Bladder bounds", pd.read_table(PAN_RES / "r1m1_pdac_bladder_bounds.tsv")),
        ("LOSO 24 studies",          pd.read_table(PAN_RES / "loso_24_published_studies.tsv")),
        ("R1M2 Controlled deriv.",   pd.read_table(PAN_RES / "r1m2_controlled_derivation_heldout.tsv")),
        ("R1M2 Derived sigs",        pd.read_table(PAN_RES / "r1m2_derived_paired_signatures.tsv")),
        ("Cross-pat GSVA bridge",    pd.read_table(PAN_RES / "extended_crosspatient_gsva_bridge.tsv")),
        ("Cross-pat 9c n145",        pd.read_table(PAN_RES / "crosspatient_9cancers_n145.tsv")),
        ("32-sig group sim",         pd.read_table(PAN_RES / "expanded_multisig_group_sim_32seeds.tsv")),
        ("LOCO bulk f_hat",          pd.read_table(PAN_RES / "loco_with_bulk_fhat_and_medratio.tsv")),
        ("LOCO fold manifest",       pd.read_table(PAN_RES / "loco_fold_manifest.tsv")),
        ("LOCO 7c retrained",        pd.read_table(PAN_RES / "loco_7cancers_retrained_6train1test.tsv")),
        ("LOCO sensitivity",         pd.read_table(PAN_RES / "loco_sensitivity_matrix.tsv")),
        ("LOCO L2CO ranking",        pd.read_table(PAN_RES / "loco_l2co_pairwise_ranking.tsv")),
        ("LOCO L2CO 7c",             pd.read_table(PAN_RES / "loco_l2co_7c_21pairs.tsv")),
        ("LOCO op. chars",           pd.read_table(PAN_RES / "loco_operating_characteristics.tsv")),
        ("LOCO nested boot 400",     pd.read_table(PAN_RES / "loco_nested_bootstrap_400.tsv")),
        ("BRCA24 matched24",         pd.read_table(PAN_RES / "brca24_matched24_benchmark.tsv")),
        ("LOCO switchers",           pd.read_table(PAN_RES / "loco_switchers_summary.tsv")),
        ("Pruning strict screen",    pd.read_table(PAN_RES / "pruning_strict_summary.tsv")),
        ("Pruning by fold",          pd.read_table(PAN_RES / "pruning_strict_by_fold.tsv")),
        ("SigOrigin CLI parity",     pd.read_table(PAN_RES / "sigorigin_cli_parity_audit.tsv")),
        ("Pruning 4-modal val",      pd.read_table(PAN_RES / "loco_pruning_multimodal_validation.tsv")),
        ("R3M4 Melanoma pruning",    pd.read_table(PAN_RES / "r3m4_same_cancer_pruning_clinical.tsv")),
        ("TCGA 141-sig DualDNA",     pd.read_table(PAN_RES / "tcga_141sigs_dual_dna_audit.tsv")),
        ("TCGA lenTPM vs RSEM",      pd.read_table(PAN_RES / "a03_tcga_30cancers_lenTPM_vs_RSEM.tsv")),
        ("TCGA Pruning non-ovlp",    pd.read_table(PAN_RES / "tcga_pruning_nonoverlapping.tsv")),
        ("Deconv CRC+NSCLC BP",      pd.read_table(PAN_RES / "granulocyte_tumors_deconv_bayesprism.tsv")),
        ("Deconv BRCA24 BP",         pd.read_table(PAN_RES / "brca24_physical_bulk_deconv_bayesprism.tsv")),
        ("Semi-synth orthog.",       pd.read_table(PAN_RES / "semisynthetic_orthogonal_bleed.tsv")),
    ]
    stale_sheets = (
        "LOCO traffic-light",
        "LOCO 88 switchers",
        "LOCO pruning summary",
        "Deconv Ceiling CRC+NSCLC",
        "Deconv Ceiling BRCA24",
        "Pruning state-pres.",
        "TCGA 30-cancer Calib",
        "TCGA Pruning Audit",
    )
    for old_sh in stale_sheets:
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

    # 3. Sync clean pan_literature_audit/ scripts + canonical Rev2 reference_tables/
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
    for f in sorted(PAN_RES.iterdir()):
        if f.is_file() and f.suffix in {".tsv", ".gz"}:
            shutil.copy2(f, ref_dir / clean_rel_name(f.name))

    # 4. Rewrite all text references across public_release/ so zero stale dated paths remain
    skip_dirs = {".git", ".venv", ".pytest_cache", "__pycache__", "sigorigin.egg-info"}
    for root, dirs, files in os.walk(PUB):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in files:
            fp = Path(root) / fn
            if fp.suffix in {".py", ".R", ".md", ".tsv", ".txt"}:
                orig = fp.read_text(encoding="utf-8", errors="ignore")
                upd = clean_text_refs(orig)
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
