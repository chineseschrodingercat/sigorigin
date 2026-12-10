"""Render Route B + Route 2 upgraded Nature Communications Main Manuscript, Supplementary Information,
and Cover Letter to publication DOCX (pandoc + reference.docx) and PDF (Microsoft Word COM),
guaranteeing every embedded PNG in BOTH DOCX and PDF sits strictly within 300–600 DPI (target 450 DPI)."""
import io
import os
import subprocess
from pathlib import Path

import pymupdf
from PIL import Image
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(os.environ.get("NEUTIFN_ROOT", Path(__file__).resolve().parents[2]))
BASE = ROOT / "manuscript"
REF = ROOT / "source code/clinical_pancohort_benchmark/reference.docx"
MAIN = "When single-cell gene signatures lose their cellular specificity in bulk tumors"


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
    if mode == "main":
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(1.0))
    elif mode == "cover":
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)
        sec.top_margin = Inches(0.80)
        sec.bottom_margin = Inches(0.80)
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
        if n == 8 and first_cell == "TCGA cohort subset":
            widths = [1.10, 0.72, 0.62, 1.38, 0.78, 0.56, 0.78, 0.98]
        if n == 9 and first_cell.startswith("Benchmark"):
            widths = [1.42, 0.42, 0.66, 0.86, 0.68, 0.68, 0.70, 0.80, 0.70]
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
                    is_compact7 = (mode == "si" and ((n == 7 and first_cell in ("Held-out cancer", "Signature")) or (n == 8 and first_cell == "TCGA cohort subset") or (n == 9 and first_cell.startswith("Benchmark"))))
                    p.paragraph_format.keep_with_next = i == 0
                    p.paragraph_format.space_before = Pt(1.1 if (is_t7 or is_compact7) else 2)
                    p.paragraph_format.space_after = Pt(1.1 if (is_t7 or is_compact7) else 2)
                    p.paragraph_format.line_spacing = 1.0 if (is_t7 or is_compact7) else 1.02
                    for r in p.runs:
                        r.font.size = Pt(
                            7.2 if (mode == "si" and ((n == 8 and first_cell == "TCGA cohort subset") or (n == 9 and first_cell.startswith("Benchmark")))) else (7.6 if is_t11 else (7.8 if (is_t7 or is_compact7) else (8.5 if mode == "main" else 8.5 if n >= 7 else 9)))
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
            p.paragraph_format.line_spacing = 1.08
            p.paragraph_format.space_after = Pt(4.5)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                r.font.size = Pt(10.0)

    pars = d.paragraphs
    for i, p in enumerate(pars[:-1]):
        if (
            not p.text.strip()
            and p._p.xpath('.//w:br[@w:type="page"]')
            and pars[i + 1].text.strip()
        ):
            pars[i + 1].paragraph_format.page_break_before = True
            p._p.getparent().remove(p._p)

    # Disable automatic Word picture compression & standardize every embedded PNG strictly to 300–600 DPI (target 450 DPI)
    settings_el = d.settings.element
    if settings_el.find(qn("w:doNotCompressPictures")) is None:
        settings_el.append(OxmlElement("w:doNotCompressPictures"))

    verified_png_blobs = []
    if len(d.inline_shapes) > 0:
        for idx_s, sh in enumerate(d.inline_shapes):
            w_in = float(sh.width) / 914400.0
            blips = sh._inline.xpath(".//a:blip")
            if not blips:
                continue
            rId = blips[0].get(qn("r:embed"))
            part = d.part.related_parts[rId]
            im = Image.open(io.BytesIO(part.blob))
            if im.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                im_rgba = im.convert("RGBA")
                bg.paste(im_rgba, mask=im_rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            eff_dpi = im.width / max(w_in, 1e-6)
            if eff_dpi > 580.0 or eff_dpi < 300.0:
                target_dpi = 450.0
                new_w = max(int(round(w_in * target_dpi)), 1)
                new_h = max(int(round(im.height * (new_w / im.width))), 1)
                im_out = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
                out_dpi = (target_dpi, target_dpi)
            else:
                im_out = im
                out_dpi = (round(eff_dpi), round(eff_dpi))
            buf = io.BytesIO()
            im_out.save(buf, format="PNG", dpi=out_dpi, optimize=True)
            blob = buf.getvalue()
            part._blob = blob
            verified_png_blobs.append((blob, im_out.width, im_out.height, im_out.width / max(w_in, 1e-6)))

    d.save(str(out))
    assert len(d.inline_shapes) == n_fig, (stem, len(d.inline_shapes), n_fig)
    if verified_png_blobs:
        dpis = [x[3] for x in verified_png_blobs]
        assert min(dpis) >= 300.0 and max(dpis) <= 600.0, f"DOCX DPI out of [300,600]: {dpis}"
        print(f"[DOCX] {stem}.docx OK | figures={len(d.inline_shapes)} (DPI {min(dpis):.0f}-{max(dpis):.0f}) tables={len(d.tables)}")
    else:
        print(f"[DOCX] {stem}.docx OK | figures=0 tables={len(d.tables)}")
    return out, verified_png_blobs


def upgrade_pdf_images_to_lossless_png(pdf_path: Path, verified_png_blobs: list):
    """Replace Word-COM 200-DPI downsampled raster bitmaps inside the exported PDF with the exact
    verified 300–600 DPI lossless PNGs from DOCX while preserving 100% of Word's typography/layout."""
    if not verified_png_blobs:
        return
    doc = pymupdf.open(str(pdf_path))
    ordered_hits = []
    seen_xrefs = set()
    for page in doc:
        for img in page.get_images(full=True):
            xref = img[0]
            if xref not in seen_xrefs:
                seen_xrefs.add(xref)
                ordered_hits.append((page, xref))
    assert len(ordered_hits) == len(verified_png_blobs), (
        f"PDF image count mismatch in {pdf_path.name}: {len(ordered_hits)} vs {len(verified_png_blobs)}"
    )
    for (page, xref), (blob, w_px, h_px, _) in zip(ordered_hits, verified_png_blobs):
        page.replace_image(xref, stream=blob)
    tmp_pdf = pdf_path.with_suffix(".highdpi.pdf")
    doc.save(str(tmp_pdf), garbage=3, deflate=True)
    doc.close()
    tmp_pdf.replace(pdf_path)

    # Verify final embedded PDF effective DPI is strictly in [300, 600]
    vdoc = pymupdf.open(str(pdf_path))
    pdf_dpis = []
    for page in vdoc:
        for img in page.get_images(full=True):
            xref = img[0]
            base = vdoc.extract_image(xref)
            rects = page.get_image_rects(xref)
            if rects:
                w_in = rects[0].width / 72.0
                pdf_dpis.append(base["width"] / max(w_in, 1e-6))
    vdoc.close()
    assert pdf_dpis and min(pdf_dpis) >= 300.0 and max(pdf_dpis) <= 600.0, f"PDF DPI out of [300,600]: {pdf_dpis}"
    print(f"[PDF-DPI] {pdf_path.name} verified {len(pdf_dpis)} PNGs at {min(pdf_dpis):.0f}-{max(pdf_dpis):.0f} DPI ({pdf_path.stat().st_size / 1e6:.2f} MB)")


def export_pdfs_via_word(docx_entries):
    import win32com.client

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        for dp, png_blobs in docx_entries:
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
            upgrade_pdf_images_to_lossless_png(pdf_path, png_blobs)
            print(f"[PDF]  {pdf_path.name} OK ({pdf_path.stat().st_size / 1e6:.2f} MB)")
    finally:
        word.Quit()


if __name__ == "__main__":
    outs = [
        render_doc(MAIN, f"{MAIN}.md", 6, "main"),
        render_doc("Supplementary Information", "Supplementary Information.md", 19, "si"),
        render_doc("Cover letter", "Cover letter.md", 0, "cover"),
    ]
    export_pdfs_via_word(outs)
