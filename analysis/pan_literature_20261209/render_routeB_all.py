"""Render Route B upgraded Nature Communications Main Manuscript, Supplementary Information,
and Cover Letter to publication DOCX (pandoc + reference.docx) and PDF (Microsoft Word COM)."""
import os
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
BASE = ROOT / "manuscript"
REF = ROOT / "source code/nc_upgrade_20261205/reference.docx"
MAIN = "Cellular provenance and simulation bias govern the translation of bulk tumor microenvironment signatures"


def page_number_footer(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for el in list(p._p):
        if el.tag != qn("w:pPr"):
            p._p.remove(el)
    r = p.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            f = OxmlElement("w:fldChar")
            f.set(qn("w:fldCharType"), kind)
            r._r.append(f)
        else:
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = text
            r._r.append(it)
    r.font.size = Pt(9)


def format_display_eq(p, tag):
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(3.135), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
    matching = [r for r in p.runs if tag in r.text]
    if matching:
        last = matching[-1]
        if last.text.rstrip().endswith(tag):
            last.text = last.text.rstrip()[: -len(tag)].rstrip() + "\t" + tag
            p.runs[0].text = "\t" + p.runs[0].text


def render_doc(stem: str, src_name: str, n_fig: int, mode: str):
    """mode in ('main', 'si', 'cover')"""
    out = BASE / f"{stem}.docx"
    src = BASE / src_name
    subprocess.run(
        [
            "pandoc",
            str(src),
            "--from=markdown-smart",
            "--to=docx",
            f"--reference-doc={REF}",
            f"--resource-path={BASE}",
            f"--output={out}",
        ],
        check=True,
    )
    d = Document(str(out))
    d.core_properties.author = "Minhao Liu and Zhicheng Peng"
    if mode == "main":
        d.core_properties.title = d.paragraphs[0].text
    elif mode == "si":
        d.core_properties.title = "Supplementary Information"
    else:
        d.core_properties.title = "Cover Letter"

    sec = d.sections[0]
    text_w = 6.27 if mode in ("main", "cover") else 6.92
    if mode in ("main", "cover"):
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1.0))
    if mode == "main":
        ln = OxmlElement("w:lnNumType")
        ln.set(qn("w:countBy"), "1")
        ln.set(qn("w:restart"), "continuous")
        ln.set(qn("w:distance"), "360")
        sec._sectPr.append(ln)
    if mode in ("main", "si"):
        page_number_footer(sec)

    for table in d.tables:
        n = len(table.columns)
        first_cell = table.rows[0].cells[0].text.strip()
        step = first_cell == "Step"
        widths = {
            3: [1.72, 1.70, 3.50],
            4: [0.92, 2.25, 1.30, 2.45],
            5: [1.20, 1.45, 1.23, 1.05, 1.99],
            6: [1.32, 1.05, 0.89, 1.16, 1.30, 1.20],
            7: [1.25, 0.82, 0.98, 0.98, 0.96, 0.98, 0.95],
            8: [1.15, 0.80, 0.80, 0.80, 0.85, 0.85, 0.85, 0.82],
        }.get(n, [6.92 / n] * n)
        if step:
            widths = [1.15, 2.72, 3.05]
        if n == 7 and first_cell == "Designs":
            widths = [1.42, 0.85, 0.80, 0.82, 1.36, 0.80, 0.87]
        if n == 7 and first_cell == "Cancer type":
            widths = [0.85, 1.15, 1.75, 0.65, 0.60, 0.95, 0.97]
        if n == 7 and first_cell == "Held-out cancer":
            widths = [1.05, 0.72, 0.92, 0.85, 0.78, 1.28, 1.32]
        if n == 7 and first_cell == "Signature":
            widths = [1.38, 0.72, 0.82, 1.02, 0.95, 0.93, 1.10]
        if n == 6 and first_cell == "Capability":
            widths = [1.18, 1.38, 1.05, 1.05, 1.13, 1.13]
        widths = [w * text_w / sum(widths) for w in widths]
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, col in enumerate(table.columns):
            col.width = Inches(widths[j])
        for i, row in enumerate(table.rows):
            trPr = row._tr.get_or_add_trPr()
            trPr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trPr.append(OxmlElement("w:tblHeader"))
            for j, cell in enumerate(row.cells):
                cell.width = Inches(widths[j])
                if i == 0:
                    shade = OxmlElement("w:shd")
                    shade.set(qn("w:val"), "clear")
                    shade.set(qn("w:color"), "auto")
                    shade.set(qn("w:fill"), "E9EEF0")
                    cell._tc.get_or_add_tcPr().append(shade)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for p in cell.paragraphs:
                    is_t11 = (mode == "si" and n == 6 and first_cell in ("Signature", "Capability"))
                    is_t7 = (mode == "si" and n == 9)
                    is_compact7 = (mode == "si" and n == 7 and first_cell in ("Held-out cancer", "Signature"))
                    p.paragraph_format.keep_with_next = i == 0
                    p.paragraph_format.space_before = Pt(1.1 if (is_t7 or is_compact7) else 2)
                    p.paragraph_format.space_after = Pt(1.1 if (is_t7 or is_compact7) else 2)
                    p.paragraph_format.line_spacing = 1.0 if (is_t7 or is_compact7) else 1.02
                    for r in p.runs:
                        r.font.size = Pt(
                            7.6 if is_t11 else (7.8 if (is_t7 or is_compact7) else (8.5 if mode == "main" else 8.5 if n >= 7 else 9))
                        )
                        if i == 0:
                            r.bold = True

    in_leg = False
    for p in d.paragraphs:
        txt = p.text
        if mode == "main":
            sty = p.style.name
            if sty.startswith("Heading") or sty == "Title":
                if sty == "Heading 2":
                    in_leg = txt.strip() == "Figure legends" or txt.strip().startswith("Table ")
                p.paragraph_format.keep_with_next = True
                continue
            if p._p.xpath(".//w:drawing"):
                p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                continue
            p.paragraph_format.line_spacing = 1.15 if in_leg else 2.0
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if txt.startswith("Sharec") and txt.rstrip().endswith("(1)"):
                format_display_eq(p, "(1)")
            elif txt.startswith("AUCsim") and txt.rstrip().endswith("(2)"):
                format_display_eq(p, "(2)")
        elif mode == "cover":
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT

    pars = d.paragraphs
    for i, p in enumerate(pars[:-1]):
        if (
            not p.text.strip()
            and p._p.xpath('.//w:br[@w:type="page"]')
            and pars[i + 1].text.strip()
        ):
            pars[i + 1].paragraph_format.page_break_before = True
            p._p.getparent().remove(p._p)

    d.save(str(out))
    assert len(d.inline_shapes) == n_fig, (stem, len(d.inline_shapes), n_fig)
    print(f"[DOCX] {stem}.docx OK | figures={len(d.inline_shapes)} tables={len(d.tables)}")
    return out


def export_pdfs_via_word(docx_paths):
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        for dp in docx_paths:
            pdf_path = dp.with_suffix(".pdf")
            doc = word.Documents.Open(str(dp), ReadOnly=True)
            try:
                doc.Fields.Update()
                doc.ExportAsFixedFormat(
                    OutputFileName=str(pdf_path),
                    ExportFormat=17,
                    OpenAfterExport=False,
                    OptimizeFor=0,
                    CreateBookmarks=1,
                    DocStructureTags=True,
                    IncludeDocProps=True,
                )
            finally:
                doc.Close(SaveChanges=False)
            print(f"[PDF]  {pdf_path.name} OK ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    finally:
        word.Quit()


if __name__ == "__main__":
    outs = [
        render_doc(MAIN, f"{MAIN}.md", 6, "main"),
        render_doc("Supplementary Information", "Supplementary Information.md", 15, "si"),
        render_doc("Cover letter", "Cover letter.md", 0, "cover"),
    ]
    export_pdfs_via_word(outs)
