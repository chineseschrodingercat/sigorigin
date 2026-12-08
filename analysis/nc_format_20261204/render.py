from docx.enum.text import WD_TAB_ALIGNMENT
"""Render the manuscript markdown to DOCX (pandoc + reference.docx styles) and PDF (LibreOffice).
Usage: python render.py [main] [si]   (reads and writes in the manuscript folder, see paths.py)
Main manuscript: Nature Communications Word format (double-spaced, single column, page numbers in the footer, line numbers).
Supplementary Information: single-spaced, page numbers."""
import subprocess, sys, re, copy
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_COLOR_INDEX, WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import MANUSCRIPT
B = MANUSCRIPT.rstrip('/\\') + os.sep
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference.docx')

def page_number_footer(section):
    p = section.footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for el in list(p._p):
        if el.tag != qn('w:pPr'): p._p.remove(el)
    r = p.add_run()
    for kind, text in (('begin', None), (None, 'PAGE'), ('end', None)):
        if kind:
            f = OxmlElement('w:fldChar'); f.set(qn('w:fldCharType'), kind); r._r.append(f)
        else:
            it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = text; r._r.append(it)
    r.font.size = Pt(9)

def render(stem, src, n_fig, main):
    out = B + stem + '.docx'
    subprocess.run(['pandoc', B + src, '--from=markdown-smart', '--to=docx', '--reference-doc=' + REF, '--resource-path=' + B, '--output=' + out], check=True)
    d = Document(out)
    d.core_properties.author = 'Minhao Liu'; d.core_properties.title = d.paragraphs[0].text if main else 'Supplementary Information'
    sec = d.sections[0]
    text_w = 6.27 if main else 6.92
    if main:
        for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, side, Inches(1.0))
        ln = OxmlElement('w:lnNumType'); ln.set(qn('w:countBy'), '1'); ln.set(qn('w:restart'), 'continuous'); ln.set(qn('w:distance'), '360')
        sec._sectPr.append(ln)
    page_number_footer(sec)
    for table in d.tables:
        n = len(table.columns)
        step = table.rows[0].cells[0].text.strip() == 'Step'
        widths = {3: [1.72, 1.70, 3.50], 4: [.70, 2.43, 1.29, 2.50], 5: [1.20, 1.45, 1.23, 1.05, 1.99], 6: [1.32, 1.05, .89, 1.16, 1.30, 1.20], 7: [1.20, .78, 1.02, 1.02, 1.00, 1.02, .88]}.get(n, [6.92 / n] * n)
        if step: widths = [1.15, 2.72, 3.05]
        if n == 7 and table.rows[0].cells[0].text.strip() == 'Designs': widths = [1.42, .85, .8, .82, 1.36, .8, .87]
        widths = [w * text_w / sum(widths) for w in widths]
        table.autofit = False; table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, col in enumerate(table.columns): col.width = Inches(widths[j])
        for i, row in enumerate(table.rows):
            trPr = row._tr.get_or_add_trPr(); trPr.append(OxmlElement('w:cantSplit'))
            if i == 0: trPr.append(OxmlElement('w:tblHeader'))
            for j, cell in enumerate(row.cells):
                cell.width = Inches(widths[j])
                if i == 0:
                    shade = OxmlElement('w:shd'); shade.set(qn('w:val'), 'clear'); shade.set(qn('w:color'), 'auto'); shade.set(qn('w:fill'), 'E9EEF0'); cell._tc.get_or_add_tcPr().append(shade)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = i == 0
                    p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2); p.paragraph_format.line_spacing = 1.02
                    for r in p.runs:
                        r.font.size = Pt(8.5 if main else 9)
                        if i == 0: r.bold = True
    in_refs = False; in_leg = False
    for p in d.paragraphs:
        txt = p.text
        if 'CIBERSORTx placeholder' in txt or '[—]' in txt:
            for r in p.runs: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif 'OAK/POPLAR placeholder' in txt:
            for r in p.runs:
                if r.bold: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif 'OAK/POPLAR author remark' in txt:
            # highlight only the bracketed remark
            for r in p.runs:
                if r.bold: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        if main:
            sty = p.style.name
            if sty.startswith('Heading') or sty == 'Title':
                in_refs = txt.strip() == 'References'
                if sty == 'Heading 2': in_leg = txt.strip() == 'Figure legends'
                p.paragraph_format.keep_with_next = True
                continue
            if p._p.xpath('.//w:drawing'):          # figure paragraphs stay single-spaced
                p.paragraph_format.line_spacing = 1.0; p.alignment = WD_ALIGN_PARAGRAPH.CENTER; continue
            p.paragraph_format.line_spacing = 1.15 if in_leg else 2.0
            p.paragraph_format.space_after = Pt(6)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if txt.startswith('AUCsim') and txt.rstrip().endswith('(1)'):
                # display equation: centred on a centre tab, number on a right tab
                ts = p.paragraph_format.tab_stops
                ts.add_tab_stop(Inches(3.135), WD_TAB_ALIGNMENT.CENTER); ts.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
                last = [r for r in p.runs if '(1)' in r.text][-1]
                assert last.text.rstrip().endswith('(1)')
                last.text = last.text.rstrip()[:-3].rstrip() + '\t(1)'
                p.runs[0].text = '\t' + p.runs[0].text
    pars = d.paragraphs
    for i, p in enumerate(pars[:-1]):
        if not p.text.strip() and p._p.xpath('.//w:br[@w:type="page"]') and pars[i + 1].text.strip():
            pars[i + 1].paragraph_format.page_break_before = True
            p._p.getparent().remove(p._p)
    d.save(out)
    assert len(d.inline_shapes) == n_fig, (stem, len(d.inline_shapes))
    try:
        subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', B, out], check=True, capture_output=True)
    except FileNotFoundError:
        print('LibreOffice (soffice) not found on PATH: export the PDF from Word instead')
    print(stem, 'ok, figures', len(d.inline_shapes), 'tables', len(d.tables))
MAIN = 'Whole-tumor scores of a neutrophil interferon signature report epithelial and myeloid interferon responses'
if __name__ == '__main__':
    which = sys.argv[1:] or ['main', 'si']
    if 'main' in which: render(MAIN, MAIN + '.md', 6, True)
    if 'si' in which: render('Supplementary Information', 'Supplementary Information.md', 11, False)
