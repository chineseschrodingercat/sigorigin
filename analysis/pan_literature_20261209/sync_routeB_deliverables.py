"""Synchronize all Route B official submission deliverables:
  1. Update manuscript/Supplementary Data 1.xlsx (add 7 pan-literature, 32-sig sim,
     LOCO traffic-light & LOCO pruning sheets + update Read me);
  2. Sync source code/public_release/ (analysis/pan_literature_20261209/,
     updated Figure_panel_index.tsv, verified tools/sigorigin/);
  3. Rebuild manuscript/Analysis code.zip from source code/public_release/;
  4. Rebuild manuscript/Source data.zip adding all pan_literature_20261209/ derived TSVs
     (excluding binary .npz reference bundle which lives in Analysis code.zip / sigorigin);
  5. Sync manuscript/bioRxiv_submission/ with latest Main PDF, SI PDF & Supplementary Data 1.xlsx.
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
PAN_RES = DATA / "pan_literature_20261209/results"
MS = ROOT / "manuscript"
BIO = MS / "bioRxiv_submission"
CODE_PAN = ROOT / "source code/pan_literature_20261209"
PUB = ROOT / "source code/public_release"
PANEL_IDX = ROOT / "source code/nc_format_20261204/Figure_panel_index.tsv"
MAIN_STEM = "Cellular provenance and simulation bias govern the translation of bulk tumor microenvironment signatures"

HEADER_FILL = PatternFill(start_color="E9EEF0", end_color="E9EEF0", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True)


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
    existing_keys = {str(ws_rm.cell(r, 1).value or "").strip() for r in range(1, ws_rm.max_row + 1)}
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
            "32-sig group sim reports two-sided equation (2) simulation collapse and covariance-restored recovery across 32 flagship open-access signatures spanning all six domains in IMvigor210 (n = 298, 32 seeds per signature; Fig. 3a).",
        ),
        (
            "LOCO traffic-light & pruning",
            "LOCO traffic-light (1,260 out-of-cancer predictions across 9 held-out solid cancers with exact scRNA and zero-scRNA bulk-NNLS f_hat), LOCO pruning summary (140 signatures), Pruning state-pres. (14 state-preserving rescues vs 6 lineage-abundance collapses vs 4 pure rare anchors), Cross-pat GSVA bridge (8 scRNA cancers, n=134 tumors) and Pruning 4-modal val report independent out-of-cancer validation of the pre-deployment standard packaged in sigorigin (Figs. 1 and 6, Supplementary Tables 14-15).",
        ),
        (
            "Pan-TCGA dual non-RNA validation",
            "TCGA 141-sig DualDNA (141 signatures across 22 epithelial carcinomas n=7,179 [12 unseen n=3,109] vs DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction), TCGA 30-cancer Calib (NNLS vs Median-Ratio zero-scRNA composition calibration across 8,620 primary solid tumors including 8 non-epithelial negative controls) and TCGA Pruning Audit (34 altered non-epithelial cores across 7,179 carcinomas; Fig. 2d-e, Supplementary Fig. 16, Supplementary Table 17).",
        ),
        (
            "Deconvolution rescue ceiling",
            "Deconv Ceiling CRC+NSCLC (264 strictly held-out LOCO pairs comparing Direct bulk, BayesPost, SubHiRes and OracleSub across GREEN/AMBER/RED) and Deconv Ceiling BRCA24 (114 non-epithelial signatures on 24 real physical bulk breast tumors; Fig. 6e-f, Supplementary Fig. 17, Supplementary Table 18).",
        ),
    ]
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
        ("141-sig OA catalog",     pd.read_table(PAN_RES / "oa_compendium_catalog.tsv")),
        ("OA source SHA256",       pd.read_table(PAN_RES / "oa_sources_sha256.tsv")),
        ("141-sig 4-modal audit",  pd.read_table(PAN_RES / "master_141sigs_multimodal_audit.tsv")),
        ("9-cancer by cancer",     pd.read_table(PAN_RES / "pan_literature_by_cancer.tsv")),
        ("Cross-pat GSVA bridge",  pd.read_table(PAN_RES / "upgrade4_crosspatient_gsva_bridge.tsv")),
        ("32-sig group sim",       pd.read_table(PAN_RES / "expanded_multisig_group_sim_32seeds.tsv")),
        ("LOCO bulk f_hat",        pd.read_table(PAN_RES / "upgrade4_loco_with_bulk_fhat.tsv")),
        ("LOCO pruning summary",   pd.read_table(PAN_RES / "upgrade3_loco_pruning_summary.tsv")),
        ("Pruning state-pres.",    pd.read_table(PAN_RES / "upgrade4_pruning_state_preservation.tsv")),
        ("Pruning 4-modal val",    pd.read_table(PAN_RES / "upgrade3_pruning_multimodal_validation.tsv")),
        ("TCGA 141-sig DualDNA",   pd.read_table(PAN_RES / "tcga_141sigs_dual_dna_audit.tsv")),
        ("TCGA 30-cancer Calib",   pd.read_table(PAN_RES / "tcga_30cancers_composition_calibration.tsv")),
        ("TCGA Pruning Audit",     pd.read_table(PAN_RES / "tcga_pruning_deep_diagnostics.tsv")),
        ("Deconv Ceiling CRC+NSCLC", pd.read_table(PAN_RES / "granulocyte_tumors_deconv_ceiling.tsv")),
        ("Deconv Ceiling BRCA24",  pd.read_table(PAN_RES / "brca24_physical_bulk_deconv_ceiling.tsv")),
    ]
    # Remove redundant old LOCO traffic-light sheet now superseded by LOCO bulk f_hat (which is a strict superset!)
    if "LOCO traffic-light" in wb.sheetnames:
        del wb["LOCO traffic-light"]
    for sname, df in sheets:
        write_df_sheet(wb, sname, df)

    wb.save(sd1_path)
    print(f"[XLSX] Updated {sd1_path.name} ({len(wb.sheetnames)} sheets, {sd1_path.stat().st_size / 1e6:.2f} MB)")


def sync_public_release_and_code_zip():
    # 1. Copy updated Figure_panel_index.tsv
    shutil.copy2(PANEL_IDX, PUB / "analysis/nc_format_20261204/Figure_panel_index.tsv")

    # 2. Sync analysis/pan_literature_20261209/ (clean scripts + compact reference TSVs)
    dst_pan = PUB / "analysis/pan_literature_20261209"
    dst_pan.mkdir(parents=True, exist_ok=True)
    for f in sorted(CODE_PAN.iterdir()):
        if f.is_file() and f.suffix in {".py", ".R", ".md"}:
            shutil.copy2(f, dst_pan / f.name)

    ref_dir = dst_pan / "reference_tables"
    ref_dir.mkdir(exist_ok=True)
    keep_refs = [
        "oa_compendium_catalog.tsv",
        "oa_compendium_membership.tsv",
        "oa_sources_sha256.tsv",
        "master_141sigs_multimodal_audit.tsv",
        "expanded_multisig_group_sim_32seeds.tsv",
        "upgrade3_loco_per_cancer_auc.tsv",
        "upgrade3_loco_pruning_summary.tsv",
        "upgrade3_pruning_multimodal_validation.tsv",
        "upgrade3_geomx_pruning_validation.tsv",
        "upgrade4_crosspatient_gsva_bridge.tsv",
        "upgrade4_pruning_state_preservation.tsv",
        "upgrade4_loco_with_bulk_fhat.tsv",
        "tcga_141sigs_dual_dna_audit.tsv",
        "tcga_30cancers_composition_calibration.tsv",
        "tcga_pruning_deep_diagnostics.tsv",
        "granulocyte_tumors_deconv_ceiling.tsv",
        "brca24_physical_bulk_deconv_ceiling.tsv",
    ]
    for fn in keep_refs:
        shutil.copy2(PAN_RES / fn, ref_dir / fn)
    print(f"[SYNC] Synced analysis/pan_literature_20261209/ + {len(keep_refs)} reference tables to public_release")

    # 3. Rebuild manuscript/Analysis code.zip cleanly
    zip_path = MS / "Analysis code.zip"
    tmp_zip = MS / "Analysis code.tmp.zip"
    skip_dirs = {".git", ".venv", ".pytest_cache", "__pycache__", "sigorigin.egg-info"}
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
    print(f"[ZIP]  Rebuilt {zip_path.name} ({count} files, {zip_path.stat().st_size / 1e6:.2f} MB)")


def rebuild_source_data_zip():
    old_zip = MS / "Source data.zip"
    tmp_zip = MS / "Source data.tmp.zip"
    kept = 0
    added = 0
    with zipfile.ZipFile(old_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for info in zin.infolist():
            name = info.filename
            if name.startswith("pan_literature_20261209/") or name == "Figure_panel_index.tsv":
                continue
            zout.writestr(info, zin.read(name))
            kept += 1
        zout.write(PANEL_IDX, "Figure_panel_index.tsv")
        added += 1
        for f in sorted(PAN_RES.iterdir()):
            if f.is_file() and f.suffix in {".tsv", ".gz"}:
                zout.write(f, f"pan_literature_20261209/{f.name}")
                added += 1
    tmp_zip.replace(old_zip)
    print(f"[ZIP]  Rebuilt {old_zip.name} ({kept} preserved + {added} added = {kept + added} files, {old_zip.stat().st_size / 1e6:.2f} MB)")


def sync_biorxiv():
    BIO.mkdir(exist_ok=True)
    old_pdf = BIO / "Lineage_fidelity_and_response-group_simulation_bias_in_bulk_tumor_immune_signatures.pdf"
    if old_pdf.exists():
        old_pdf.unlink()
    shutil.copy2(MS / f"{MAIN_STEM}.pdf", BIO / "Cellular_provenance_and_simulation_bias_in_bulk_tumor_microenvironment_signatures.pdf")
    shutil.copy2(MS / "Supplementary Information.pdf", BIO / "Supplementary_Information.pdf")
    shutil.copy2(MS / "Supplementary Data 1.xlsx", BIO / "Supplementary_Data_1.xlsx")
    print("[BIO]  Synced manuscript/bioRxiv_submission/ (Main PDF, SI PDF, Supplementary_Data_1.xlsx)")


if __name__ == "__main__":
    update_supplementary_data_1()
    sync_public_release_and_code_zip()
    rebuild_source_data_zip()
    sync_biorxiv()
