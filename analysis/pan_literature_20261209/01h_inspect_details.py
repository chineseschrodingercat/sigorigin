"""Inspect exact signature tables inside downloaded OA spreadsheets, Salcher LUCA GitHub, NeuMap, and 3CA."""
from pathlib import Path
import pandas as pd, json, urllib.request, re

OA = Path(r"e:\public_oncology_ideas_20261121\data\pan_literature_20261209\oa_sources")
SUPP = OA / "suppl_tables"

# 1. Fetch Salcher LUCA signature script from GitHub master
luca = json.loads((SUPP / "Salcher_LUCA_master_tree.json").read_text(encoding="utf-8"))
cand_paths = [it["path"] for it in luca["tree"] if any(k in it["path"].lower() for k in ["94d_cell_type_signatures", "37_neutrophil", "trn", "signature"]) and it["type"] == "blob"]
print("=== Salcher LUCA candidate files ===")
for p in cand_paths[:20]:
    print(" ", p)
for p in cand_paths:
    if "94d" in p or "37_neutrophil" in p or "signature" in p.lower() and p.endswith((".py", ".R", ".csv", ".tsv", ".gmt", ".txt")):
        url = f"https://raw.githubusercontent.com/icbi-lab/luca/master/{p}"
        try:
            txt = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", "ignore")
            out = SUPP / ("Salcher_LUCA_" + Path(p).name)
            out.write_text(txt, encoding="utf-8")
            print(f"  [DL] {p} ({len(txt):,} chars)")
        except Exception as e:
            print(f"  [ERR] {p}: {e}")

# 2. Inspect Chu 2023 Nat Med Table S4 & S6 (Curated CD8/CD4 signatures + Table S3/S5 DEGs incl Tstr!)
print("\n=== Chu 2023 Nat Med Table S4 (CD8 curated) ===")
df_s4 = pd.read_excel(SUPP / "Chu_2023_NatMed_MOESM3.xlsx", sheet_name="Table S4", header=1)
print(df_s4.columns.tolist())
for c in df_s4.columns:
    vals = df_s4[c].dropna().astype(str).tolist()
    print(f"  {c} (n={len(vals)}): {vals[:10]}")

print("\n=== Chu 2023 Nat Med Table S3 (CD8 cluster DEGs - check Tstr cluster!) ===")
df_s3 = pd.read_excel(SUPP / "Chu_2023_NatMed_MOESM3.xlsx", sheet_name="Table S3", header=1)
print(df_s3.columns.tolist())
print(df_s3.head(5).to_string())

# 3. Inspect Senbabaoglu 2016 Genome Biol Table S1
print("\n=== Senbabaoglu 2016 Table S1 ===")
df_sb = pd.read_excel(SUPP / "Senbabaoglu_2016_MOESM2.xlsx", sheet_name="Table S1", header=1)
print(df_sb.columns.tolist())
print(df_sb.head(5).to_string())
if "Cell type" in df_sb.columns or df_sb.shape[1] <= 5:
    print(df_sb.iloc[:, 0].value_counts().to_dict())

# 4. Inspect Chakravarthy 2018 Nat Commun MOESM3 (C-ECM)
print("\n=== Chakravarthy 2018 MOESM3 ===")
df_ck = pd.read_excel(SUPP / "Chakravarthy_2018_MOESM3.xlsx")
print("shape:", df_ck.shape, "logFC>0:", (df_ck["logFC"] > 0).sum(), "logFC<0:", (df_ck["logFC"] < 0).sum())
print(df_ck.head(10).to_string())

# 5. Inspect Maier 2020 Nature MOESM3 (mregDC)
print("\n=== Maier 2020 MOESM3 ===")
df_mr = pd.read_excel(SUPP / "Maier_2020_MOESM3.xlsx", header=1)
print(df_mr.columns.tolist(), df_mr.shape)
print(df_mr.head(8).to_string())

# 6. Inspect Gavish 2023 3CA MP_list.json full keys
mp = json.loads((OA / "Gavish_2023_3CA_MP_list.json").read_text(encoding="utf-8"))
print("\n=== Gavish 2023 3CA MP names by compartment ===")
for comp, d in mp.items():
    print(f"  {comp} ({len(d)}): {list(d.keys())}")

# 7. Inspect NeuMap human Table 4 top markers per hub
nm = pd.read_excel(r"e:\public_oncology_ideas_20261121\data\original_inputs\phase4\orthogonal\sources\NeuMap_human_Table4.xlsx",
                   sheet_name="hNeuMap_integrated_hub_markers")
print("\n=== NeuMap Nature human hubs top 15 markers ===")
for hub, g in nm.groupby("cluster"):
    top = g.sort_values("avg_log2FC", ascending=False)["gene"].head(15).tolist()
    print(f"  {hub} (total={len(g)}): {top}")
