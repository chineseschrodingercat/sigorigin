"""
Generate 5 live end-to-end Pre-Deployment HTML + JSON Audit Cards using `sigorigin`
combining Axis 1 (9-cancer Eq. 2 Traffic Light + DepMap + Pruning) and Axis 2
(IMvigor210 patient-level & Eq. 1 simulation-bias gate).
Writes exclusively to data/pan_literature_audit/sigorigin_demos/.
"""
import os, sys, json, time, importlib.util
from pathlib import Path
import pandas as pd

ROOT = Path(r"e:\public_oncology_ideas_20261121")
DATA = ROOT / "data"
CODE = ROOT / "source code"
BASE = ROOT / r"data\pan_literature_audit"
DEMO = BASE / "sigorigin_demos"
DEMO.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE / "sigorigin_pkg"))
from sigorigin import ReferenceAtlas, audit_statistical_gate, render_html_card

os.environ["NEUTIFN_ROOT"] = str(ROOT)
os.environ["NEUTIFN_DATA"] = str(DATA)
spec_9 = importlib.util.spec_from_file_location("score_crc9", CODE / "clinical_and_mechanism_audit" / "clinical" / "score_crc9.py")
crc9 = importlib.util.module_from_spec(spec_9)
spec_9.loader.exec_module(crc9)

pheno, tpm, _ = crc9.full_imvigor()
ev = pheno.source_response.isin(["CR", "PR", "SD", "PD"])
tpm_ev = tpm.loc[:, ev]
imv_y = pheno.loc[ev, "source_response"].isin(["CR", "PR"]).astype(int).to_numpy()

mem_df = pd.read_csv(BASE / "results" / "oa_compendium_membership.tsv", sep="\t")
sig_map = {s: g["gene"].astype(str).tolist() for s, g in mem_df.groupby("signature")}

atlas = ReferenceAtlas()
DEMOS = [
    ("demo_01_Bagaev_T_cells",             "Bagaev_T_cells",             "T_NK"),
    ("demo_02_3CA_B_MP5_Bcells1",          "3CA_B_MP5_Bcells1",          "B"),
    ("demo_03_Jiang2018_TIDE_Tex",         "Jiang2018_TIDE_Tex",         "T_NK"),
    ("demo_04_Bagaev_Granulocyte_traffic", "Bagaev_Granulocyte_traffic", "Neutrophil"),
    ("demo_05_NeutIFN15",                  "NeutIFN-15",                 "Neutrophil"),
    ("demo_06_EcoTyper_Fibroblast_S05",    "Fibroblast S05",             "stroma"),
]

for fname, sname, par in DEMOS:
    t_s = time.time()
    genes = sig_map[sname]
    a1 = atlas.audit_signature(genes=genes, parent_lineage=par, signature_name=sname)
    a2 = audit_statistical_gate(tpm_ev, imv_y, genes=genes, log_transform=True, n_boot=500, seed=42)
    html_s = render_html_card(a1, stats_res=a2)
    (DEMO / f"{fname}.html").write_text(html_s, encoding="utf-8")
    (DEMO / f"{fname}.json").write_text(json.dumps({"axis1": a1, "axis2": a2}, indent=2), encoding="utf-8")
    dt = time.time() - t_s
    print(
        f"[{dt:.2f}s] {sname:28s} | Axis1: {a1['overall_traffic_light']:5s} (mol={100*a1['med_mol_share_parent']:4.1f}%, R={a1['med_R_parent']:5.1f}x) "
        f"| Blood: {a1['blood_paired']['traffic_light']:5s} "
        f"| Prune: {a1['pruning']['status']:22s} "
        f"| Axis2: patAUC={a2['patient_auc_zscore']:.3f} vs Phi(z)={a2['eq1_group_sim_phi_z']:.3f} ({a2['group_sim_distortion_risk']})"
    )
