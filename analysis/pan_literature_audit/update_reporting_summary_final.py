"""Update BOTH Reporting Summary PDFs (official XFA editable + static flattened PDF)
to 11 December 2026 final manuscript state (141 OA signatures [139 external from 24 studies +
2 curated controls], 9 cancers / 145 solid tumors [112 primary + 33 metastatic], SingleR 2.16.0
PDAC/bladder annotation with two-marker bounds, 20-pair controlled derivation, cross-patient
variance bridge, 32-sig sim, 1,260/1,260 exact-parity LOCO & zero-scRNA bulk calibration,
7-cancer retrained LOCO, L2CO 36/21 pairs, 400x nested patient bootstrap, strict 65-sig pruning
[22/22 CLI parity] with same-cancer melanoma decoupling, unified BayesPrism 2.2.3 + semi-synthetic
orthogonal control, sigorigin toolkit at github.com/chineseschrodingercat/sigorigin,
Supplementary Figures 1-20, Supplementary Tables 1-18 and Supplementary Methods 1-6)."""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "source code/clinical_pancohort_benchmark"))
import build_reporting_summary as brs

DATA = ROOT / "data"
XML_IN = DATA / "clinical_pancohort_benchmark" / "reporting_summary_xfa_datasets_updated.xml"
XML_OUT = DATA / "pan_literature_audit/results/reporting_summary_xfa_datasets_final.xml"

def patch_xml(xml_str: str) -> str:
    repls = [
        ("<lastupdate>7 December 2026</lastupdate>", "<lastupdate>11 December 2026</lastupdate>"),
        (
            "github.com/chineseschrodingercat/neutifn15-tumor-sources",
            "github.com/chineseschrodingercat/sigorigin",
        ),
        (
            "Additional analyses cover paired random-effects AUCs, eight-cohort overall survival Cox meta-analysis (835 patients, 515 deaths), nine-cohort, multi-method (GSVA, ssGSEA, mean z-score) and eight-signature simulation checks, quantitative GeoMx PanCK+/PanCK- comparisons, 28-signature, four-cancer (46 tumors) exact specimen-level source-fidelity phase attribution, and non-interferon validation of EcoTyper Fibroblast S05 versus Fibroblast S03 across 1,329 DepMap lines, 52 PDXs, GeoMx, Visium HD and nine clinical bulk cohorts.",
            "The open-source Python toolkit sigorigin (bundled 16.1 MB normalized SingleR pan-cancer + blood + DepMap + patient-level within-parent rank reference archive, CLI commands audit, bulk-audit [--estimator median_ratio or nnls] and gate-sim, verified by 18 automated unit and CLI integration tests with 1,260/1,260 LOCO and 22/22 pruning parity) implements exact seven-lineage Shapley attribution, equation (1) leave-one-cancer-out traffic-light calibration (exact scRNA and zero-scRNA bulk estimation, 6-train-1-test 7-cancer retrained LOCO, strict training-only prospective switchers, zero-artifact L2CO 36-pair and 21-pair ranking, overall and per-cancer matched Top-367 quotas, and 400x nested patient block bootstrap), strict fold-specific pruning with dual-threshold within-parent correlation screening (65 failing signatures, 22 cores, 17 passing vs 5 failing, plus same-cancer melanoma clinical decoupling), unified official BayesPrism 2.2.3 / RefPost / SubHiRes bulk deconvolution recovery and signed/absolute conditional bleed-through benchmarking (264 CRC/NSCLC LOCO pairs, 114 BRCA24 matched physical bulk pairs, plus a 132-signature NSCLC semi-synthetic orthogonal epithelial-perturbation control), and equation (2) simulation gating. Full analyses span 141 open-access signatures (139 external published across 24 primary studies plus 2 study-curated canonical controls) across 145 solid tumors (112 primary + 33 metastatic) in nine cancers (plus 16 paired blood = 161 specimens; 72 granulocyte-inclusive; PDAC and bladder independently annotated with SingleR 2.16.0 / celldex 1.24.0 while archiving two-marker sensitivity bounds), a 20-pair controlled signature derivation experiment (BRCA_Wu and NSCLC_Salcher, fixed k=20, evaluated across 8 held-out cancers against disjoint 40-gene state modules), cross-patient variance attribution (n = 134 tumors across 8 cohorts; verified across 9 cancers n = 145 and target-only ablation), 24 matched physical bulk-scRNA breast tumors (GSE176078), 8,620 TCGA PanCanAtlas primary solid tumors across 30 cancers evaluated with strictly cancer-excluded references on overlapping codes against RNA-independent DNA ABSOLUTE purity and 450K DNA-methylation leukocyte fraction (10 seen carcinomas n = 4,070, 12 unseen carcinomas n = 3,109, 1 seen non-epithelial SKCM n = 103, and 7 unseen non-epithelial solid cancers n = 1,338; benchmarked against official EPIC 1.1.7 and quantiseqr 1.22.0 on both RSEM-CPM and GENCODE v22 length-normalized TPM), 32-signature IMvigor210 simulation, nine-cohort clinical/survival synthesis (819/835 patients), intact spatial/protein validation and EcoTyper Fibroblast S05 vs S03 validation across 1,329 DepMap lines, 52 PDXs, GeoMx, Visium HD and nine clinical cohorts.",
        ),
        (
            "Supplementary Tables 1–12, Supplementary Methods 1–4 and source data. Sources include Zenodo 17878122, 15508679 and 17671259, GEO GSE127465, GSE267718, GSE159115, GSE242299, GSE280318 and GSE322495, the UKIM-V NSCLC cohort, public immunotherapy transcriptomes, BioStudies S-BIAD2208 and PRIDE PXD031634.",
            "Supplementary Figures 1–20, Supplementary Tables 1–18, Supplementary Methods 1–6, Supplementary Data 1 and source data. Sources include Zenodo 17878122, 15508679 and 17671259, GEO GSE127465, GSE155698, GSE234933, GSE176078, GSE165897, GSE267718, GSE159115, GSE242299, GSE280318 and GSE322495, the UKIM-V NSCLC cohort, NCI GDC TCGA PanCanAtlas and PanImmune (8,620 primary solid tumors: EB++ RNA-seq, TCGA-CDR, ABSOLUTE DNA purity and 450K DNA-methylation leukocyte fraction), primary-source OA signature repositories (SHA-256 digests archived in Supplementary Data 1), public immunotherapy transcriptomes, BioStudies S-BIAD2208 and PRIDE PXD031634.",
        ),
        (
            "Independent source analyses included 17 primary lung tumors and eight malignant bladder specimens, seven and six renal tumors in independent series, and 22 pretreatment melanomas.",
            "The harmonized nine-cancer single-cell atlas comprised 145 solid tumors—112 primary (11 CRC, 5 Zilionis NSCLC, 17 Salcher NSCLC, 16 Steele PDAC [SingleR 2.16.0], 23 Bill HNSCC, 26 Wu breast [24 with matched physical bulk RNA-seq], 8 Tran bladder [SingleR 2.16.0] and 6 Vilnius verified ccRCC; 72 granulocyte-inclusive primary tumors across five cohorts) plus 33 metastatic solid tumors (11 Zhang HGSOC peritoneum/omentum/mesentery metastases and 22 Pozniak pretreatment cutaneous/subcutaneous/lymph-node melanoma biopsies)—together with 16 paired blood specimens (161 specimens total), alongside 7 Zhang ccRCC tumors in secondary checks.",
        ),
        (
            "Orthogonal comparisons are reported in Figure 5 and Supplementary Table 10.",
            "Orthogonal comparisons are reported in Figure 6, Supplementary Fig. 19 and Supplementary Table 10.",
        ),
    ]
    out = xml_str
    for old, new in repls:
        assert old in out, f"Missing target in Reporting Summary XML: {old[:80]}"
        out = out.replace(old, new, 1)
    return out


if __name__ == "__main__":
    raw = XML_IN.read_text(encoding="utf-8")
    updated = patch_xml(raw)
    XML_OUT.write_text(updated, encoding="utf-8")
    brs.write_updated_xfa_pdf(updated)
    brs.build_static_reporting_summary(updated)
    print("[RS]   Both Reporting Summary PDFs updated to 11 December 2026 & rev2 sigorigin!")
