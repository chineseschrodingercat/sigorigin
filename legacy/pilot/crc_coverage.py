"""Verify the stand-alone CRC study's donor, tissue, lineage and gene coverage, keeping expression held out."""
import json

import h5py
import pandas as pd

from atlas_coverage import RemoteFile, as_column, ROOT
from lineages import IFN

URL="https://zenodo.org/api/records/17878122/files/MUI_Innsbruck-adata.h5ad/content"
with h5py.File(RemoteFile(URL),"r") as f:
    obs=f["obs"]
    keys=["patient_id","sample_id","sample_type","cell_type","treatment_status"]
    a=pd.DataFrame({k:as_column(obs[k]) for k in keys})
    a.groupby(keys,observed=True,dropna=False).size().reset_index(name="cells").to_csv(
        ROOT/"crc_coverage.tsv",sep="\t",index=False)
    labels=a.cell_type.astype("string")
    a["compartment"]=labels.where(labels.eq("Neutrophil"),
                         labels.where(~labels.isin(["Monocyte","Macrophage","Dendritic cell"]),"MMD"))
    stats={}
    for k in (10,25,50):
        s=a.groupby(["patient_id","sample_type","compartment"],observed=True).size().unstack(fill_value=0)
        yes=(s.Neutrophil.ge(k)&s.MMD.ge(k)).unstack(fill_value=False)
        stats[str(k)]={"tumor":int(yes.tumor.sum()),
                       "tumor_blood":int((yes.tumor&yes.blood).sum()),
                       "tumor_normal_blood":int(yes.all(axis=1).sum())}
    genes=as_column(f["var/GeneSymbol"])
    report={"file":URL,"cells":len(a),"unique_people":int(a.patient_id.nunique()),
            "unique_samples":int(a.sample_id.nunique()),"tumor_neutrophils":int(((a.sample_type=="tumor")&(labels=="Neutrophil")).sum()),
            "thresholds":stats,"panel_genes_found":[g for g in IFN if g in set(genes)],
            "expression_read":False}
    print(json.dumps(report,indent=2))
    (ROOT/"crc_coverage.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
