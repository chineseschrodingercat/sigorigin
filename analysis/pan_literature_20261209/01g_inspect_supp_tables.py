import openpyxl, pandas as pd, json, re, xml.etree.ElementTree as ET
from pathlib import Path

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
SUPP = OA / "suppl_tables"

for xf in sorted(SUPP.glob("*.xlsx")):
    wb = openpyxl.load_workbook(xf, read_only=True)
    print(f"\n=== XLSX: {xf.name} === sheets={wb.sheetnames}")
    for sh in wb.sheetnames[:8]:
        try:
            df = pd.read_excel(xf, sheet_name=sh, nrows=4)
            print(f"  [{sh}] cols={df.columns.tolist()[:8]}")
        except Exception as e:
            print(f"  [{sh}] ERR {e}")

# Inspect Salcher LUCA GitHub tree for TRN / signature / csv / tsv / gmt / rds / py
luca = json.loads((SUPP / "Salcher_LUCA_master_tree.json").read_text(encoding="utf-8"))
print("\n=== Salcher LUCA GitHub files matching sig/trn/tan/neut/table/gmt/csv/tsv ===")
for it in luca.get("tree", []):
    p = it["path"]
    if any(k in p.lower() for k in ["trn", "tan", "sig", "neut", "marker", "gmt", "table", "s4", "s5"]):
        print(" ", p)

# Check Bolli 2026 XML for revised neutrophil signature genes & GitHub URL
b_txt = "".join(ET.parse(OA / "verified_Bolli_2026_CancerCell_PMC13179570.xml").getroot().itertext())
print("\n=== Bolli 2026 github / zenodo / revised neutrophil signature mentions ===")
for m in re.finditer(r"(?:github\.com|zenodo\.org|revised neutrophil|neutrophil signature|CSF3R|FCGR3B|CXCR2|CCL3)[^\n]{0,250}", b_txt, re.I):
    s = re.sub(r"\s+", " ", m.group(0))
    if any(k in s.lower() for k in ["github", "zenodo", "signature", "predictor", "genes"]):
        print(" ", s[:240])

# Check NeuMap_article.xml title & NeuMap_human_Table4 clusters
nm_xml = Path(r"e:\public_oncology_ideas_20261121\data\original_inputs\phase4\orthogonal\sources\NeuMap_article.xml")
if nm_xml.exists():
    r = ET.parse(nm_xml).getroot()
    t = "".join(r.find(".//article-title").itertext()).strip() if r.find(".//article-title") is not None else "?"
    j = "".join(r.find(".//journal-title").itertext()).strip() if r.find(".//journal-title") is not None else "?"
    print(f"\n=== Local NeuMap_article.xml === {j} | {t}")
nm_df = pd.read_excel(r"e:\public_oncology_ideas_20261121\data\original_inputs\phase4\orthogonal\sources\NeuMap_human_Table4.xlsx",
                      sheet_name="hNeuMap_integrated_hub_markers")
print("NeuMap hubs:", nm_df["cluster"].value_counts().to_dict())
