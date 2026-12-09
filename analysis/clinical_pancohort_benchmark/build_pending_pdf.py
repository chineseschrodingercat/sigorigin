"""Build the PENDING PDFs (Main Manuscript + Supplementary Information) that restore:
  1. The 'OAK (NSCLC) access pending' and 'POPLAR (NSCLC) access pending' rows in Fig. 1c;
  2. The two yellow-highlighted [OAK/POPLAR placeholder ...] and [CIBERSORTx placeholder ... [—]]
     blocks in the upgraded Main Manuscript, plus the CIBERSORTx placeholder in Supplementary Methods 2.

Temporary .md, .docx, and Figure_1_pending image files are removed after PDF export so the
manuscript folder keeps only the clean submission package plus the two clearly named PENDING PDFs.
"""
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import make_main_figures as mf
import render_all as ra

BASE = ra.BASE
MAIN = ra.MAIN

OAK_OLD = (
    "Two additional controlled-access trials from the original compilation "
    "(OAK and POPLAR) are summarized in Supplementary Table 2 for provenance without unverified re-scoring."
)
OAK_NEW = (
    "Controlled-access OAK and POPLAR values are displayed for context. "
    "**[OAK/POPLAR placeholder. If access is granted: score both cohorts after verifying "
    "the atezolizumab arm, pretreatment timing, response key and overlap with the published strata; "
    "update this paragraph and the next, Fig. 1c–e, the summary estimates in the Abstract, Table 1 "
    "and Supplementary Tables 2 and 3, and the Discussion paragraph on the original Fig. 7B. "
    "If it is not granted: delete this bracketed note.]**"
)

CIB_ANCHOR = "Together, equation (1) and the dependence control establish"
CIB_BLOCK = (
    "**[CIBERSORTx placeholder. If the licensed run is completed: fill the [—] values from the vendor "
    "outputs, add the vendor rows to Supplementary Table 5, complete the placeholder in Supplementary "
    "Methods 2, add a Methods paragraph describing the licensed run, and update the cover letter and "
    "the Reporting Summary, which currently state or imply that CIBERSORTx was not run. If it is not "
    "completed: delete this paragraph and follow the instruction in the Supplementary Methods 2 "
    "placeholder.]** With the vendor software, LM22 merged into ten classes and the same 270 designs, "
    "Group mode with the observed labels gave a simulated NeutIFN-15 AUC of [—], permutations spanned "
    "[—] (median |AUC − 0.5| [—]) and the median AUC rose from [—] to [—] across cohort sizes. "
    "Outcome-blind High-Resolution neutrophil profiles of the 298 patients gave a patient-level AUC "
    "of [—] (95% CI [—]) (Supplementary Table 5).\n\n"
)

DISC_OLD = (
    "Pinpointing the exact numerical implementation behind the published 0.9681 value would require "
    "the original non-public CIBERSORTx settings and intermediate outputs; our open simulations and "
    "archived vendor-ready inputs isolate the analytical mechanisms responsible."
)
DISC_NEW = (
    "Pinpointing the exact numerical origin of the published 0.9681 value requires the original "
    "CIBERSORTx settings and outputs, which we have requested."
)

LEG_OLD = (
    "across the nine publicly available pretreatment cohorts of the original study "
    "(n = 819; two controlled-access cohorts are archived in Supplementary Table 2)."
)
LEG_NEW = (
    "across all 11 pretreatment cohorts of the original study "
    "(nine publicly scored, n = 819; two controlled-access cohorts marked access pending)."
)

SI_OAK_OLD = (
    "Processed OAK (EGAD00001008391) and POPLAR (EGAD00001008390) transcriptomes are under EGA "
    "controlled access (EGAD00001007703); the publicly available reduced matrix covers only two panel genes."
)
SI_OAK_NEW = (
    SI_OAK_OLD
    + " **[OAK/POPLAR author remark: controlled access pending. After receipt, verify atezolizumab arm, "
    "pretreatment timing, response key and overlap with the published strata before adding paired "
    "patient-level results.]**"
)

SI_OLD = (
    "We did not run the licensed CIBERSORTx software; complete matched input matrices and "
    "scoring scripts are archived for independent execution."
)
SI_NEW = (
    "**[CIBERSORTx placeholder. If the licensed run is completed, report here the job settings, "
    "the number of simulated profiles and the Group-mode and High-Resolution results for each design "
    "type. If it is not completed, replace this placeholder with: "
    "“We did not run the CIBERSORTx software.”]**"
)


def main():
    # 1. Generate Figure_1_pending.png with OAK / POPLAR access pending rows
    mf.make_fig1(include_pending=True, stem="Figure_1_pending")

    # 2. Build temporary pending markdown files
    main_txt = (BASE / f"{MAIN}.md").read_text(encoding="utf-8")
    assert OAK_OLD in main_txt, "Missing OAK_OLD anchor"
    assert CIB_ANCHOR in main_txt, "Missing CIB_ANCHOR"
    assert DISC_OLD in main_txt, "Missing DISC_OLD anchor"
    assert LEG_OLD in main_txt, "Missing LEG_OLD anchor"
    assert "![](figures/Figure_1.png)" in main_txt, "Missing Fig 1 link"

    main_pending = (
        main_txt
        .replace(OAK_OLD, OAK_NEW, 1)
        .replace(CIB_ANCHOR, CIB_BLOCK + CIB_ANCHOR, 1)
        .replace(DISC_OLD, DISC_NEW, 1)
        .replace(LEG_OLD, LEG_NEW, 1)
        .replace("![](figures/Figure_1.png)", "![](figures/Figure_1_pending.png)", 1)
    )

    si_txt = (BASE / "Supplementary Information.md").read_text(encoding="utf-8")
    assert SI_OLD in si_txt, "Missing SI_OLD anchor"
    assert SI_OAK_OLD in si_txt, "Missing SI_OAK_OLD anchor"
    si_pending = si_txt.replace(SI_OLD, SI_NEW, 1).replace(SI_OAK_OLD, SI_OAK_NEW, 1)

    main_stem = f"{MAIN} (PENDING OAK-POPLAR & CIBERSORTx)"
    si_stem = "Supplementary Information (PENDING CIBERSORTx)"
    tmp_main_md = BASE / f"{main_stem}.md"
    tmp_si_md = BASE / f"{si_stem}.md"
    tmp_main_md.write_text(main_pending, encoding="utf-8")
    tmp_si_md.write_text(si_pending, encoding="utf-8")

    outs = []
    try:
        outs.append(ra.render_doc(main_stem, tmp_main_md.name, 8, "main"))
        outs.append(ra.render_doc(si_stem, tmp_si_md.name, 12, "si"))
        ra.export_pdfs_via_word(outs)
    finally:
        # Clean up temporary scratch files, leaving ONLY the two PENDING PDFs
        for p in [
            tmp_main_md,
            tmp_si_md,
            BASE / f"{main_stem}.docx",
            BASE / f"{si_stem}.docx",
            BASE / "figures/Figure_1_pending.png",
            BASE / "figures/Figure_1_pending.svg",
        ]:
            if p.exists():
                p.unlink()
        print("Cleaned up temporary pending scratch files.")


if __name__ == "__main__":
    main()
