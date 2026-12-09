"""Synchronize all submission data and code deliverables after revisions:
  1. Update manuscript/Supplementary Data 1.xlsx (28-sig 4-cancer phase diagram,
     1,735 patient-signature rows, 28-sig membership/provenance, 5-gene non-gate
     TLS sensitivity, updated 835-patient OS Cox meta-analysis & midrank-fixed
     pan-cohort correlations);
  2. Update data/clinical_pancohort_benchmark/Source Data - New and Updated Analyses.xlsx;
  3. Sync source code/clinical_pancohort_benchmark/ and updated Figure_panel_index.tsv into
     source code/public_release/ and rebuild manuscript/Analysis code.zip;
  4. Rebuild manuscript/Source data.zip with all updated clinical_pancohort_benchmark/
     outputs (including 28-sig 4-cancer tables, 835-patient OS scores, TLS
     sensitivity, and updated Figure_panel_index.tsv) while preserving all
     existing source tables intact.
"""
import os
import shutil
import zipfile
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
NEW_A = DATA / "clinical_pancohort_benchmark"
P2_DATA = DATA / "fibroblast_s05_validation"
MS = ROOT / "manuscript"
CODE_UPG = ROOT / "source code/clinical_pancohort_benchmark"
CODE_P2 = ROOT / "source code/fibroblast_s05_validation"
PUB = ROOT / "source code/public_release"
PANEL_IDX = ROOT / "source code/figure_index/Figure_panel_index.tsv"

HEADER_FILL = PatternFill(start_color="E9EEF0", end_color="E9EEF0", fill_type="solid")
HEADER_FONT = Font(name="Arial", size=10, bold=True)
BODY_FONT = Font(name="Arial", size=10)


def write_df_sheet(wb, name: str, df: pd.DataFrame):
    if name in wb.sheetnames:
        idx = wb.sheetnames.index(name)
        del wb[name]
        ws = wb.create_sheet(title=name, index=idx)
    else:
        ws = wb.create_sheet(title=name)
    cols = list(df.columns)
    ws.append(cols)
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for row in df.itertuples(index=False, name=None):
        clean = [None if (isinstance(v, float) and pd.isna(v)) else v for v in row]
        ws.append(clean)
    ws.freeze_panes = "A2"


def update_workbooks():
    ph28 = pd.read_table(NEW_A / "source_fidelity_4cancers_28sigs_phase.tsv")
    pat28 = pd.read_table(NEW_A / "source_fidelity_4cancers_28sigs_patients.tsv")
    sum28 = pd.read_table(NEW_A / "source_fidelity_4cancers_28sigs_summary.tsv")
    mem28 = pd.read_table(NEW_A / "source_fidelity_28sigs_membership.tsv")
    tls_sens = pd.read_table(NEW_A / "source_fidelity_tls_nongate_sensitivity.tsv")
    os_meta = pd.read_table(NEW_A / "pancohort_os_meta.tsv")
    os_cox = pd.read_table(NEW_A / "pancohort_os_cox.tsv")
    pcor = pd.read_table(NEW_A / "pancohort_correlations.tsv")
    mcsim = pd.read_table(NEW_A / "multicohort_group_simulation.tsv")
    geomx = pd.read_table(NEW_A / "geomx_patient_quantitative.tsv")
    p2_m1 = pd.read_table(P2_DATA / "module1_depmap_pdx_fibro.tsv")
    p2_m2 = pd.read_table(P2_DATA / "module2_spatial_fibro.tsv")
    p2_m3 = pd.read_table(P2_DATA / "module3_clinical_bulk_fibro.tsv")
    p2_m4 = pd.read_table(P2_DATA / "module4_multisig_group_sim.tsv")

    # 1. Update manuscript/Supplementary Data 1.xlsx
    sd1_path = MS / "Supplementary Data 1.xlsx"
    wb = openpyxl.load_workbook(sd1_path)

    # Update Read me
    ws_rm = wb["Read me"]
    existing_keys = {str(ws_rm.cell(r, 1).value or "").strip() for r in range(1, ws_rm.max_row + 1)}
    additions = [
        (
            "Four-cancer 28-signature phase atlas",
            "Source-fidelity phase (168 cohort-tissue rows) and Source-fidelity patients (1,735 patient-signature rows; 1,287 valid tumor-signature combinations across 46 tumors in CRC, NSCLC, melanoma and bladder plus 448 paired blood combinations) report exact single-specimen molecular shares via equation (2), named-lineage RNA fractions f, relative densities R, patient counts exceeding 50% molecular share, and seven-lineage equal-weight Shapley shares (Fig. 7 and Supplementary Table 11).",
        ),
        (
            "28-sig membership & TLS sensitivity",
            "28-sig membership records every gene, named parent, uniform equal-weight midrank scoring rule and provenance. TLS non-gate sens. reports the five-gene non-overlapping TLS/B-cell sensitivity check excluding the four bladder/melanoma B/plasma gating markers (CD79A, CD79B, MS4A1, MZB1).",
        ),
        (
            "Pan-cohort OS & correlations",
            "Pan-cohort OS & corr reports REML random-effects Cox meta-analyses across all 835 pretreatment OS-evaluable patients (515 deaths, 8 cohorts, including trivariate NeutIFN-15 + IFN-gamma-6 + disjoint ISG.RS) and the 773-patient response-evaluable subset (462 deaths). Pan-cohort correlations reports 5,000-draw average-rank patient-bootstrap Spearman intervals across all 9 cohorts.",
        ),
        (
            "Second paradigm (Fibroblast S05) & multi-signature sim",
            "Fibroblast S05 models, Fibroblast S05 spatial and Fibroblast S05 clinical report validation of EcoTyper Fibroblast S05 vs faithful Fibroblast S03 across 1,329 DepMap lines, 52 breast PDXs, GeoMx (10 CRC), Visium HD (3 CRC) and nine bulk clinical cohorts (Fig. 8, Supplementary Fig. 12 and Supplementary Table 12). Multi-sig group sim reports two-sided equation (1) simulation across eight IMvigor210 signatures (Supplementary Fig. 5e,f and Supplementary Table 7).",
        ),
    ]
    for k, v in additions:
        if k not in existing_keys:
            ws_rm.append([k, v])

    write_df_sheet(wb, "Source-fidelity phase", ph28)
    write_df_sheet(wb, "Source-fidelity patients", pat28)
    write_df_sheet(wb, "28-sig membership", mem28)
    write_df_sheet(wb, "TLS non-gate sens.", tls_sens)
    write_df_sheet(wb, "Pan-cohort OS & corr", os_meta)
    write_df_sheet(wb, "Pan-cohort correlations", pcor)
    write_df_sheet(wb, "Multi-cohort simulation", mcsim)
    write_df_sheet(wb, "Multi-sig group sim", p2_m4)
    write_df_sheet(wb, "Fibroblast S05 models", p2_m1)
    write_df_sheet(wb, "Fibroblast S05 spatial", p2_m2)
    write_df_sheet(wb, "Fibroblast S05 clinical", p2_m3)
    wb.save(sd1_path)
    print(f"[XLSX] Updated {sd1_path.name} ({len(wb.sheetnames)} sheets: {wb.sheetnames})")

    # 2. Update data/clinical_pancohort_benchmark/Source Data - New and Updated Analyses.xlsx
    new_wb = openpyxl.Workbook()
    new_wb.remove(new_wb.active)
    write_df_sheet(new_wb, "Source-fidelity phase", ph28)
    write_df_sheet(new_wb, "Source-fidelity patients", pat28)
    write_df_sheet(new_wb, "Source-fidelity summary", sum28)
    write_df_sheet(new_wb, "28-sig membership", mem28)
    write_df_sheet(new_wb, "TLS non-gate sens.", tls_sens)
    write_df_sheet(new_wb, "Pan-cohort OS meta", os_meta)
    write_df_sheet(new_wb, "Pan-cohort OS cohorts", os_cox)
    write_df_sheet(new_wb, "Pan-cohort correlations", pcor)
    write_df_sheet(new_wb, "Multi-cohort simulation", mcsim)
    write_df_sheet(new_wb, "GeoMx patient quant", geomx)
    write_df_sheet(new_wb, "Multi-sig group sim", p2_m4)
    write_df_sheet(new_wb, "Fibroblast S05 models", p2_m1)
    write_df_sheet(new_wb, "Fibroblast S05 spatial", p2_m2)
    write_df_sheet(new_wb, "Fibroblast S05 clinical", p2_m3)
    out_new_xlsx = NEW_A / "Source Data - New and Updated Analyses.xlsx"
    new_wb.save(out_new_xlsx)
    print(f"[XLSX] Updated {out_new_xlsx.name} ({len(new_wb.sheetnames)} sheets)")


def sync_public_release_and_code_zip():
    # Copy updated Figure_panel_index.tsv
    shutil.copy2(PANEL_IDX, PUB / "analysis/figure_index/Figure_panel_index.tsv")

    # Sync analysis/clinical_pancohort_benchmark/ and analysis/fibroblast_s05_validation/
    dst = PUB / "analysis/clinical_pancohort_benchmark"
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(CODE_UPG.iterdir()):
        if f.is_file() and f.suffix in {".py", ".docx", ".md", ".tsv"}:
            shutil.copy2(f, dst / f.name)
    shutil.copy2(NEW_A / "source_fidelity_28sigs_membership.tsv", dst / "source_fidelity_28sigs_membership.tsv")

    dst2 = PUB / "analysis/fibroblast_s05_validation"
    dst2.mkdir(parents=True, exist_ok=True)
    for f in sorted(CODE_P2.iterdir()):
        if f.is_file() and f.suffix in {".py", ".R", ".md", ".tsv"} and f.name != "make_preview_panel.py":
            shutil.copy2(f, dst2 / f.name)

    # Rebuild manuscript/Analysis code.zip cleanly
    zip_path = MS / "Analysis code.zip"
    tmp_zip = MS / "Analysis code.tmp.zip"
    skip_dirs = {".git", ".venv", ".pytest_cache", "__pycache__"}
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
                zf.write(fp, f"neutifn15-tumor-sources/{rel}")
                count += 1
    tmp_zip.replace(zip_path)
    print(f"[ZIP]  Rebuilt {zip_path.name} ({count} files, {zip_path.stat().st_size / 1e6:.2f} MB)")


def rebuild_source_data_zip():
    old_zip = MS / "Source data.zip"
    tmp_zip = MS / "Source data.tmp.zip"
    skip_new = {"reporting_summary_xfa_datasets.xml", "reporting_summary_xfa_datasets_updated.xml", "_reporting_summary_static.docx"}
    kept = 0
    added = 0
    with zipfile.ZipFile(old_zip, "r") as zin, zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zout:
        for info in zin.infolist():
            name = info.filename
            if name.startswith("clinical_pancohort_benchmark/") or name.startswith("fibroblast_s05_validation/") or name == "Figure_panel_index.tsv":
                continue
            zout.writestr(info, zin.read(name))
            kept += 1
        # Add updated Figure_panel_index.tsv at archive root
        zout.write(PANEL_IDX, "Figure_panel_index.tsv")
        added += 1
        # Add all updated clinical_pancohort_benchmark and fibroblast_s05_validation data tables + workbook
        for f in sorted(NEW_A.iterdir()):
            if f.is_file() and f.name not in skip_new:
                zout.write(f, f"clinical_pancohort_benchmark/{f.name}")
                added += 1
        for f in sorted(P2_DATA.iterdir()):
            if f.is_file() and f.suffix == ".tsv":
                zout.write(f, f"fibroblast_s05_validation/{f.name}")
                added += 1
    tmp_zip.replace(old_zip)
    print(f"[ZIP]  Rebuilt {old_zip.name} ({kept} preserved + {added} updated/added = {kept + added} files, {old_zip.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    update_workbooks()
    sync_public_release_and_code_zip()
    rebuild_source_data_zip()
