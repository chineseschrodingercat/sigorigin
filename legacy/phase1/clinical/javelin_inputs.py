"""Reconstruct fixed per-sample percentile signatures from JAVELIN supplementary table 13."""
import hashlib
import json
import math
import re
from pathlib import Path
import zipfile

from lxml import etree
import numpy as np
from openpyxl import load_workbook
import pandas as pd
import requests
from scipy.stats import rankdata


HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
OUT=HERE/"results"
BOOK=PROJECT/"lanes"/"capture"/"JAVELIN_tables.xlsx"
PRIOR=PROJECT/"phase0"/"clinical"
MARKERS=["NeutIFN15","IFNalpha","IFNg6","NeuAbundance"]
VALUE=re.compile(rb"<v>([^<]*)</v>")
FIRST_CELL=re.compile(rb'<c\b[^>]*\br="A(\d+)"[^>]*>')


def store(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")


def workbook_rows(handle):
    remain=b""
    while chunk:=handle.read(1<<20):
        parts=(remain+chunk).split(b"</row>")
        yield from parts[:-1]
        remain=parts[-1]


def matrix():
    values=[]
    genes=[]
    anomalous=[]
    with zipfile.ZipFile(BOOK) as z:
        shared=["".join(node.itertext()) for node in etree.fromstring(z.read("xl/sharedStrings.xml"))]
        with z.open("xl/worksheets/sheet13.xml") as sheet:
            rows=workbook_rows(sheet)
            title=shared[int(VALUE.findall(next(rows))[0])]
            header=[shared[int(v)] for v in VALUE.findall(next(rows))]
            assert header[0]=="HUGO" and len(set(header[1:]))==len(header)-1
            for xmlrow in rows:
                vec=VALUE.findall(xmlrow)
                if not vec:
                    continue
                first=FIRST_CELL.search(xmlrow)
                assert first is not None
                if b't="s"' in first.group(0):
                    gene=shared[int(vec[0])]
                else:
                    excel_row=int(first.group(1))
                    gene=f"__numeric_source_label_row_{excel_row}"
                    anomalous.append({"excel_row":excel_row,"numeric_label":vec[0].decode(),"analysis_label":gene})
                if len(vec)!=len(header):
                    raise ValueError(f"Non-dense row in S13 for {gene}")
                genes.append(gene)
                vals=np.fromstring(b" ".join(vec[1:]),sep=" ")
                assert len(vals)==len(header)-1
                values.append(vals)
    df=pd.DataFrame(np.stack(values),index=genes,columns=header[1:])
    return df,title,anomalous


def previous_symbols(symbol,observed):
    record_dir=HERE/"hgnc"
    record_dir.mkdir(exist_ok=True)
    def get(key,endpoint):
        path=record_dir/(key+".json")
        if not path.exists():
            res=requests.get("https://rest.genenames.org/"+endpoint,headers={"Accept":"application/json"},timeout=30)
            res.raise_for_status()
            path.write_text(json.dumps(res.json(),indent=2)+"\n",encoding="utf8")
        return json.loads(path.read_text("utf8"))["response"]["docs"]
    docs=get("approved_"+symbol,"fetch/symbol/"+symbol)
    if len(docs)!=1 or docs[0].get("symbol")!=symbol:
        return None
    record=docs[0]
    candidates=set(record.get("prev_symbol",[]))&observed
    if len(candidates)==1:
        previous=candidates.pop()
        # The historical symbol must point back to exactly the same approved gene.
        back=get("previous_"+previous,"fetch/prev_symbol/"+previous)
        if len(back)==1 and back[0].get("hgnc_id")==record["hgnc_id"]:
            return previous
    return None


def get_sheet(wb,title):
    rows=iter(wb[title].iter_rows(min_row=2,values_only=True))
    cols=next(rows)
    df=pd.DataFrame(rows,columns=cols)
    return df.dropna(subset=[cols[0]])


def main():
    OUT.mkdir(exist_ok=True)
    with BOOK.open("rb") as fh:
        digest=hashlib.file_digest(fh,"sha256").hexdigest()
    item=next(x for x in json.loads((PRIOR/"inputs"/"download_manifest.json").read_text("utf8"))["files"] if x["local"].endswith("JAVELIN_tables.xlsx"))
    assert item["sha256"]==digest
    raw,title,anomalous=matrix()
    pd.DataFrame(anomalous).to_csv(OUT/"numeric_source_gene_labels.csv",index=False)
    n_raw=len(raw)
    duplicates=int(raw.index.duplicated().sum())
    matrix0=raw.groupby(level=0,sort=False).mean() if duplicates else raw
    assert matrix0.index.is_unique and matrix0.columns.is_unique
    library=pd.read_csv(PRIOR/"results"/"signature_gene_coverage.csv")[["signature","gene"]]
    records=[]
    selected={}
    observed=set(matrix0.index.tolist())
    for symbol in library.gene.unique():
        chosen=symbol if symbol in observed else previous_symbols(symbol,observed)
        selected[symbol]=chosen
    for row in library.itertuples(index=False):
        actual=selected[row.gene]
        records.append({"signature":row.signature,"frozen_gene":row.gene,"observed_symbol":actual,
                        "match":"exact" if actual==row.gene else ("previous_HGNC_symbol" if actual else "unmeasured"),
                        "n_finite":int(np.isfinite(matrix0.loc[actual]).sum()) if actual else 0})
    cov=pd.DataFrame(records)
    cov.to_csv(OUT/"gene_coverage.csv",index=False)
    universe=sorted({g for g in selected.values() if g})
    idx=matrix0.index.get_indexer(universe)
    ranks={}
    for sid in matrix0:
        vals=matrix0[sid].to_numpy(dtype=float)
        finite=np.isfinite(vals)
        scores=np.full(len(vals),np.nan)
        scores[finite]=rankdata(vals[finite],method="average")/finite.sum()
        ranks[sid]=scores[idx]
    ranks=pd.DataFrame(ranks,index=universe)
    output=pd.DataFrame(index=matrix0.columns)
    for name,entries in cov.groupby("signature"):
        actual=entries.observed_symbol.dropna().to_list()
        assert len(set(actual))==len(actual)
        rank_mat=ranks.loc[actual]
        output[name]=rank_mat.mean().where(rank_mat.count()>=math.ceil(.8*len(entries)))
    output.index.name="ID"
    output[MARKERS].to_csv(OUT/"scores_before_outcome_join.csv",float_format="%.14g")
    output[MARKERS].corr(method="spearman").to_csv(OUT/"score_spearman.csv")
    qs=output[MARKERS].describe()
    qs.to_csv(OUT/"score_distribution.csv")
    store("measurement_audit.json",{"xlsx_sha256":digest,"xlsx_size":BOOK.stat().st_size,"published_url":item["url"],"S13_label":title,
               "expression_gene_rows":n_raw,"duplicate_gene_rows":duplicates,"numeric_source_gene_labels_kept_as_distinct_rows":len(anomalous),"unique_rows_for_percentiles":len(matrix0),
               "expression_samples":len(output),"finite_values":int(np.isfinite(matrix0.to_numpy()).sum()),
               "expected_values":int(matrix0.size),"number_at_0.01_floor":int((matrix0==.01).to_numpy().sum()),
               "raw_scores_NA_by_marker":output.isna().sum().to_dict(),"VIF":dict(zip(MARKERS,np.diag(np.linalg.inv(output[MARKERS].corr().values))))})
    # Clinical data enter only after individual scores have been saved.
    wb=load_workbook(BOOK,read_only=True,data_only=True)
    clinical=get_sheet(wb,"S11_Clinical_data").replace("NA",np.nan)
    assert clinical.ID.is_unique and set(output.index).issubset(set(clinical.ID))
    assert set(clinical.PFS_P_CNSR.dropna()).issubset({0,1})
    clinical["event"]=1-pd.to_numeric(clinical.PFS_P_CNSR)
    clinical["has_RNA"]=clinical.ID.isin(output.index)
    check=clinical.merge(output,on="ID",validate="one_to_one",how="inner")
    check["arm"]=check.TRT01P.map({"Sunitinib":"sunitinib","Avelumab+Axitinib":"avelumab_axitinib"})
    assert check.arm.notna().all()
    check=check.rename(columns={"PFS_P":"PFS_MONTHS","ID":"PATIENT_ID"})
    check.to_csv(OUT/"JAVELIN_linked_patients.csv",index=False,float_format="%.14g")
    clinical.groupby(["TRT01P","has_RNA"],dropna=False).agg(n=("ID","size"),events=("event","sum"),n_PFS=("PFS_P","count"),
        n_censor_field=("PFS_P_CNSR","count"),n_age=("AGE","count")).reset_index().to_csv(OUT/"clinical_flow.csv",index=False)
    positive_control=get_sheet(wb,"S16_Pathway_scores")
    immuno="B9991003_Javelin_Renal_101_genes26"
    assert immuno in positive_control.columns
    positive_control=positive_control[["row_id",immuno]].rename(columns={"row_id":"ID",immuno:"original_26_gene_score"})
    ctl=clinical.merge(positive_control,on="ID",how="inner",validate="one_to_one")
    ctl[["ID","PFS_P","event","TRT01P","original_26_gene_score"]].to_csv(OUT/"original_signature_control.csv",index=False)
    store("clinical_audit.json",{"randomized":len(clinical),"RNA_matched":len(check),"missing_clinical_columns":check[["PFS_MONTHS","event","AGE","SEX","PDL1FL"]].isna().sum().to_dict(),
          "source_PDL1_counts":check.PDL1FL.fillna("<missing>").value_counts().to_dict(),"sex_counts":check.SEX.fillna("<missing>").value_counts().to_dict(),
          "PFS_range_months":check.PFS_MONTHS.agg(["min","max"]).to_dict(),"PFS_nonpositive":int((check.PFS_MONTHS<=0).sum()),
          "events":int(check.event.sum()),"source_censor_values":check.PFS_P_CNSR.value_counts().to_dict()})
    print(len(raw),len(output),len(check),check.event.sum(),cov.match.value_counts().to_dict())


if __name__=="__main__":
    main()
