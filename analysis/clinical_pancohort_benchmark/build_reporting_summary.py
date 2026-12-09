"""Update the official Nature Portfolio Reporting Summary XFA XML and also generate a
clean, static, universally readable flattened Reporting Summary PDF (no XFA 'Please wait...' error)."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import pymupdf
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import win32com.client

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("NEUTIFN_DATA", ROOT / "data"))
OUT_DIR = ROOT / "manuscript"
ORIG_RS = ROOT / "archive/before_NC_format_20261204/Reporting Summary.pdf"
if not ORIG_RS.exists():
    ORIG_RS = OUT_DIR / "Reporting Summary (official XFA editable).pdf"
OUT_XFA = OUT_DIR / "Reporting Summary (official XFA editable).pdf"
OUT_STATIC_DOCX = DATA / "clinical_pancohort_benchmark" / "_reporting_summary_static.docx"
OUT_STATIC_PDF = OUT_DIR / "Reporting Summary.pdf"


def update_xfa_xml(xml_str: str) -> str:
    replacements = [
        ("<lastupdate>4 December 2026</lastupdate>", "<lastupdate>7 December 2026</lastupdate>"),
        (
            "Additional analyses in the accompanying code archive cover paired random-effects AUCs, gene dependence and matched-compartment response scores.",
            "Additional analyses cover paired random-effects AUCs, eight-cohort overall survival Cox meta-analysis (835 patients, 515 deaths), nine-cohort, multi-method (GSVA, ssGSEA, mean z-score) and eight-signature simulation checks, quantitative GeoMx PanCK+/PanCK- comparisons, 28-signature, four-cancer (46 tumors) exact specimen-level source-fidelity phase attribution, and non-interferon validation of EcoTyper Fibroblast S05 versus Fibroblast S03 across 1,329 DepMap lines, 52 PDXs, GeoMx, Visium HD and nine clinical bulk cohorts.",
        ),
        (
            "Supplementary Tables 1, 4 and 5 and source data.",
            "Supplementary Tables 1–12, Supplementary Methods 1–4 and source data.",
        ),
        ("(Supplementary Note 4)", "(Supplementary Methods 3)"),
        (
            "The nine pretreatment clinical cohorts contributed 819 within-study patient records.",
            "The nine pretreatment clinical cohorts contributed 819 response-evaluable patient records across five cancers, and eight cohorts with verified survival follow-up contributed 835 pretreatment patients (515 deaths) to the overall survival meta-analysis.",
        ),
        (
            "Orthogonal comparisons are reported in Figure 5 and Supplementary Table 3.",
            "Orthogonal comparisons are reported in Figure 5 and Supplementary Table 10.",
        ),
        (
            "as specified in Supplementary Note 2.",
            "as specified in Supplementary Methods 1. Overall survival across eight pretreatment cohorts (835 patients, 515 deaths) was modeled via Efron-tie Cox proportional hazards pooled by REML with modified Hartung–Knapp intervals.",
        ),
    ]
    out = xml_str
    for old, new in replacements:
        assert old in out, f"Missing expected XFA text: {old}"
        out = out.replace(old, new, 1)
    return out


def write_updated_xfa_pdf(updated_xml: str):
    doc = pymupdf.open(str(ORIG_RS))
    # Locate the datasets XFA stream xref (previously verified at xref 76)
    target_xref = None
    for xref in range(1, doc.xref_length()):
        if doc.xref_is_stream(xref):
            try:
                raw = doc.xref_stream(xref).decode("utf-8", errors="ignore")
                if raw.startswith("<xfa:datasets"):
                    target_xref = xref
                    break
            except Exception:
                pass
    assert target_xref is not None, "Could not locate XFA datasets stream"
    doc.update_stream(target_xref, updated_xml.encode("utf-8"))
    tmp_xfa = OUT_XFA.with_suffix(".tmp.pdf")
    doc.save(str(tmp_xfa), deflate=True)
    doc.close()
    tmp_xfa.replace(OUT_XFA)
    print(f"[XFA]    Updated official editable form saved: {OUT_XFA.name} (stream xref={target_xref})")


def set_cell_bg(cell, hex_color):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    cell._tc.get_or_add_tcPr().append(shd)


def set_table_borders(table, color="C5CFD3"):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:color"), color)
        borders.append(el)
    for side in ("left", "right", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tblPr.append(borders)


def build_static_reporting_summary(updated_xml: str):
    root = ET.fromstring(updated_xml)
    mc = root.find(".//Maincontent")

    def get(path):
        el = mc.find(path)
        return (el.text or "").strip() if el is not None else ""

    def get_all(path):
        return [(el.text or "").strip() for el in mc.findall(path) if (el.text or "").strip()]

    d = Document()
    sec = d.sections[0]
    for s in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, s, Inches(0.65))

    normal = d.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(8.5)
    normal.font.color.rgb = RGBColor(0x1F, 0x29, 0x33)

    # Banner
    p = d.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("nature portfolio  |  reporting summary")
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = RGBColor(0x00, 0x5A, 0x56)

    p2 = d.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(6)
    r2 = p2.add_run(
        f"Corresponding author(s): {get('Header/author')}   |   "
        f"Last updated by author(s): {get('Header/lastupdate')}   |   "
        "Study field: Life sciences (Flattened static PDF)"
    )
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = RGBColor(0x4A, 0x55, 0x60)

    def add_section_header(title):
        p = d.add_paragraph()
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(title)
        r.bold = True
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0x00, 0x5A, 0x56)

    def add_kv_table(rows):
        t = d.add_table(rows=len(rows), cols=2)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        set_table_borders(t)
        widths = [Inches(2.15), Inches(5.05)]
        for i, (k, v) in enumerate(rows):
            row = t.rows[i]
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            for j, text in enumerate((k, v)):
                cell = row.cells[j]
                cell.width = widths[j]
                if j == 0:
                    set_cell_bg(cell, "F2F6F7")
                cp = cell.paragraphs[0]
                cp.paragraph_format.space_before = Pt(2.5)
                cp.paragraph_format.space_after = Pt(2.5)
                cp.paragraph_format.line_spacing = 1.08
                run = cp.add_run(text)
                run.font.name = "Arial"
                run.font.size = Pt(8.2)
                if j == 0:
                    run.bold = True

    # Statistics checklist
    q = mc.find("Universal/Statistics/questions")
    yn = lambda tag: "Confirmed" if get(f"Universal/Statistics/questions/{tag}") == "2" else "n/a"
    add_section_header("Statistics")
    add_kv_table([
        ("Exact sample size (n) for each experimental group/condition", yn("samplesize")),
        ("Statement on whether measurements were taken from distinct samples or repeated", yn("collection")),
        ("Statistical tests, two-sided vs one-sided, exact P values / test statistics", yn("statstests")),
        ("Description of all covariates tested", yn("covariates")),
        ("Description of assumptions or corrections for multiple comparisons", yn("assumptions")),
        ("Full description of central tendency, variation and error bars", yn("descstats")),
        ("Exact P values / test statistics for null hypothesis testing", yn("nullhypothesis")),
        ("Bayesian analysis (priors and Markov chain diagnostics)", yn("bayesian")),
        ("Hierarchical / complex designs (random-effects REML, Cox models)", yn("hierarchical")),
        ("Estimates of effect sizes and confidence/prediction intervals", yn("effectsizes")),
    ])

    add_section_header("Software and code")
    add_kv_table([
        ("Data collection", get("Universal/Software/collectioninfo")),
        ("Data analysis", get("Universal/Software/analysisinfo")),
    ])

    add_section_header("Data availability")
    add_kv_table([
        ("Accessions and repositories", get("Universal/Dataavail/DAS/howselectedsamplesize")),
    ])

    add_section_header("Human research participants (secondary analysis of public de-identified studies)")
    h_items = get_all("Humans/humandetails")
    add_kv_table([
        ("Sex and gender reporting", h_items[0] if len(h_items) > 0 else ""),
        ("Race, ethnicity and demographic categories", h_items[1] if len(h_items) > 1 else ""),
        ("Population characteristics", h_items[2] if len(h_items) > 2 else ""),
        ("Recruitment", get("Humans/recruitment")),
        ("Ethics oversight", get("Humans/ethics")),
    ])

    add_section_header("Life sciences study design")
    add_kv_table([
        ("Sample size", get("Life/howselectedsamplesize")),
        ("Data exclusions", get("Life/exclusions")),
        ("Replication", get("Life/limitations")),
        ("Randomization", get("Life/methodrandomization")),
        ("Blinding", get("Life/blindinggroupallocation")),
    ])

    add_section_header("Reporting for specific materials, systems and methods")
    mat_yn = lambda tag: "Involved in study" if get(f"MethodModules/MethodspecificReporting/materials/{tag}") == "2" else "n/a"
    meth_yn = lambda tag: "Involved in study" if get(f"MethodModules/MethodspecificReporting/methods/{tag}") == "2" else "n/a"
    add_kv_table([
        ("Materials & experimental systems",
         f"Antibodies: {mat_yn('antibodies')}  |  Eukaryotic cell lines: {mat_yn('celllines')}  |  "
         f"Clinical data: {mat_yn('clinical')}  |  Animals/Palaeontology/Plants/DURC: n/a"),
        ("Methods modules",
         f"ChIP-seq: {meth_yn('chip-seq')}  |  Flow cytometry: {meth_yn('flowcytometry')}  |  MRI: {meth_yn('mri')}"),
        ("Antibodies (secondary data)", get("Antibodies/antibodyprofile")),
        ("Antibody validation", get("Antibodies/antibodyvalidation")),
        ("Eukaryotic cell lines — source", get("Celllines/celllinesource")),
        ("Authentication / Mycoplasma / ICLAC", get("Celllines/celllineauthentication")),
        ("Clinical trial registrations", get("Clinical/trialreg")),
        ("Study protocols", get("Clinical/studyprotocol")),
        ("Clinical data collection", get("Clinical/datacollection")),
        ("Clinical outcomes", get("Clinical/outcomes")),
    ])

    d.save(str(OUT_STATIC_DOCX))

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(OUT_STATIC_DOCX), ReadOnly=True)
        try:
            doc.ExportAsFixedFormat(OutputFileName=str(OUT_STATIC_PDF), ExportFormat=17, OpenAfterExport=False)
        finally:
            doc.Close(SaveChanges=False)
    finally:
        word.Quit()
    OUT_STATIC_DOCX.unlink(missing_ok=True)
    pdf = pymupdf.open(str(OUT_STATIC_PDF))
    pages = len(pdf)
    txt0 = pdf[0].get_text()
    pdf.close()
    assert "Please wait" not in txt0 and "Zhicheng Peng" in txt0
    print(f"[STATIC] Flattened Reporting Summary saved: {OUT_STATIC_PDF.name} ({pages} pages, verified readable)")


if __name__ == "__main__":
    orig_xml = (DATA / "clinical_pancohort_benchmark" / "reporting_summary_xfa_datasets.xml").read_text(encoding="utf-8")
    updated = update_xfa_xml(orig_xml)
    (DATA / "clinical_pancohort_benchmark" / "reporting_summary_xfa_datasets_updated.xml").write_text(updated, encoding="utf-8")
    write_updated_xfa_pdf(updated)
    build_static_reporting_summary(updated)
