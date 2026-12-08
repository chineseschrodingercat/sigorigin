"""Verify gene-level directions against the published DESeq2 summaries and probe shared baseline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from openpyxl import load_workbook
from scipy.stats import rankdata, spearmanr

from cytokine_response import IFN15

ROOT=Path(__file__).resolve().parent
BASE="https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-025-61670-9/MediaObjects/41467_2025_61670_MOESM"


def published_comparison(spec):
    hour,file_number=spec
    path=ROOT/f"MacroMap_DESeq2_{hour}h.xlsx"
    if not path.exists():
        response=requests.get(f"{BASE}{file_number}_ESM.xlsx",timeout=55)
        response.raise_for_status()
        assert response.content[:2]==b"PK"
        path.write_bytes(response.content)
    book=load_workbook(path,read_only=True,data_only=True)
    results=[]
    medians=pd.read_csv(ROOT/"macromap_gene_donor_changes.tsv",sep="\t").groupby(["Stimulus","Hours"])[IFN15].median()
    for treatment in ["IFNB","IFNG"]:
        sheet=book[f"Ctrl_vs_{treatment} ({hour} hours)"]
        iterator=sheet.values
        fields=next(iterator)
        target_gene=fields.index("hgnc"); effect=fields.index("log2FoldChange")
        for values in iterator:
            name=values[target_gene]
            if name in IFN15:
                results.append({"stim":treatment,"hours":hour,"gene":name,
                                "published_log2FC":float(values[effect]),
                                "our_median_log_change":medians.loc[(treatment,hour),name]})
    assert len(results)==30
    return results


def main():
    donors=pd.read_csv(ROOT/"macromap_donor_responses.tsv",sep="\t")
    rows=[]
    for (stim,hour),g in donors.groupby(["Stimulus","Hours"]):
        x=np.column_stack([np.ones(len(g)),rankdata(g.NeutIFN15_control),rankdata(g.Alpha88_control)])
        residuals=[]
        for name in ["NeutIFN15_delta","Alpha88_delta"]:
            y=rankdata(g[name]);residuals.append(y-x@np.linalg.lstsq(x,y,rcond=None)[0])
        rows.append({"stim":stim,"hours":hour,"n":len(g),
                     "delta_rho":spearmanr(g.NeutIFN15_delta,g.Alpha88_delta).statistic,
                     "delta_partial_rank_both_control_scores":np.corrcoef(*residuals)[0,1],
                     "baseline_rho":spearmanr(g.NeutIFN15_control,g.Alpha88_control).statistic,
                     "stimulated_rho":spearmanr(g.NeutIFN15,g.Alpha88).statistic})
    pd.DataFrame(rows).to_csv(ROOT/"macromap_shared_baseline_sensitivity.tsv",sep="\t",index=False)
    with ThreadPoolExecutor(2) as pool:
        compared=pd.DataFrame([row for block in pool.map(published_comparison,[(6,4),(24,5)]) for row in block])
    compared["sign_match"]=np.sign(compared.published_log2FC)==np.sign(compared.our_median_log_change)
    compared.to_csv(ROOT/"macromap_published_gene_check.tsv",sep="\t",index=False)
    print(compared.groupby(["stim","hours"]).agg(gene_count=("gene","size"),sign_matches=("sign_match","sum")))
    print(compared.groupby(["stim","hours"]).apply(lambda d:spearmanr(d.published_log2FC,d.our_median_log_change).statistic,include_groups=False))


if __name__=="__main__":
    main()
