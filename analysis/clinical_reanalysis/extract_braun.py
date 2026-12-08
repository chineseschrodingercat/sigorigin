"""Extract the primary Braun et al. supplementary tables S1 and S4A."""
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

base=Path(__file__).resolve().parents[2]/"data/clinical_reanalysis/raw"
w=openpyxl.load_workbook(base/"Braun_supplement.xlsx",read_only=True,data_only=True)
rows=iter(w["S1_Clinical_and_Immune_Data"].values)
next(rows)
fields=next(rows)
d=pd.DataFrame(rows,columns=fields)
d=d[d.RNA_ID.notna() & d.RNA_ID.ne("NA")].copy()
assert len(d)==311 and d.RNA_ID.is_unique and d.SUBJID.is_unique
d[["SUBJID","Cohort","Arm","RNA_ID","ORR"]].to_csv(base/"Braun_author_clinical.tsv",sep="\t",index=False)
rows=iter(w["S4A_RNA_Expression"].values)
next(rows)
header=next(rows)
assert set(header[1:])==set(d.RNA_ID)
names=[]
values=[]
for row in rows:
    if row[0] is None:
        continue
    names.append(str(row[0]))
    values.append(np.asarray(row[1:],dtype=float))
x=np.asarray(values)
assert x.shape==(len(names),311) and len(names)>43000
np.savez_compressed(base/"Braun_author_expression.npz",matrix=x,genes=np.array(names),samples=np.array(header[1:]))
print(x.shape,np.nanmin(x),np.nanmax(x))
