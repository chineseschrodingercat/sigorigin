"""Study data, tabular I/O and locked local protocol."""
import csv
import hashlib
import json
import re
from pathlib import Path
import gzip

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent
P15 = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
P6 = "IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG".split()
SETS = {"NeutIFN15": P15, "IFNg6": P6}
FILES = {
 "IMvigor210_linear_TPM_298.tsv.gz": "b8ab858bd2cfe7e1a0133eb206703f194b15fb99b18c318bd62f83c22c14f4e3",
 "IMvigor210_label_assignments.tsv": "30c3cb233821d5a3b0461ed1c36ea075125ce28d81cbdc6ba4824605208d8905",
 "IMvigor210_348_crosswalk.tsv": "75776704c75718640199ff9f152b41f7b9ebd18a7819bc3ed42795c0a82b4883"
}
def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def verify_input_digest(path):
    if digest(path) == FILES[path.name]:
        return
    # A different zlib build can produce another container for byte-identical tabular data.
    if path.name == "IMvigor210_linear_TPM_298.tsv.gz":
        with gzip.open(path,"rb") as handle:
            if hashlib.file_digest(handle,"sha256").hexdigest() == "070b7c512d9d2656c4d7416b531a30a687c7027e4ebc2305c96ab5b477217c55":
                return
    raise ValueError("Frozen study input hash mismatch: "+path.name)

def save_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")

def read_mat(path):
    opener=gzip.open if str(path).endswith(".gz") else open
    with opener(path,"rt",encoding="utf-8-sig") as f:
        header=next(csv.reader(f,delimiter="\t"))
    if len(header)<2 or len(set(header[1:]))!=len(header)-1:
        raise ValueError(f"Missing or duplicate columns in {path.name}")
    d=pd.read_csv(path,sep="\t",dtype={header[0]:str},index_col=0)
    if not d.index.is_unique or d.index.hasnans:
        raise ValueError(f"Missing or duplicate row keys in {path.name}")
    return d

def write_mat(d,path):
    d.to_csv(path,sep="\t",index_label=d.index.name or "GeneSymbol",na_rep="NA",float_format="%.12g",lineterminator="\n")

def load_cohort():
    for name in FILES:
        verify_input_digest(HOME/"data"/name)
    expr,labs=[read_mat(HOME/"data"/n) for n in list(FILES)[:2]]
    cross=pd.read_csv(HOME/"data"/list(FILES)[2],sep="\t",dtype=str).set_index("sample",verify_integrity=True)
    evaluable=cross[cross.source_response.isin(["CR","PR","SD","PD"])]
    expected=["observed"]+[f"permutation_{i:03}" for i in range(1,200)]
    if not (len(cross)==348 and cross.patient.nunique()==347 and len(evaluable)==298
            and evaluable.patient.is_unique and set(expr.columns)==set(evaluable.index)==set(labs.index)
            and list(labs.columns)==expected):
        raise ValueError("Cohort, identity or permutation key mismatch")
    labs=labs.loc[expr.columns]
    if not (np.isin(labs,[0,1]).all() and labs.sum().eq(68).all() and not labs.T.duplicated().any()
            and np.array_equal(labs.observed,evaluable.loc[labs.index].source_response.isin(["CR","PR"]))
            and evaluable.source_response.equals(evaluable.portal_response)):
        raise ValueError("Outcome labels or class sizes changed")
    x=expr.to_numpy()
    if not np.isfinite(x).all() or x.min()<0 or not set(P15+P6)<=set(expr.index):
        raise ValueError("Invalid linear expression data or target coverage")
    return expr,labs,cross

def key(s):
    return re.sub(r"[^a-z0-9]","",str(s).casefold())

def read_lm(path,expr,chosen):
    lm=read_mat(path)
    if lm.shape[1]!=10 or len(set(map(key,lm.columns)))!=10:
        raise ValueError("LM10 must have ten distinct, named cell types")
    if not np.isfinite(lm.to_numpy(dtype=float)).all() or lm.min().min()<0 or not (lm.sum()>0).all():
        raise ValueError("Expected finite nonnegative linear LM10 values")
    if chosen=="auto":
        hits=[c for c in lm if "neutro" in key(c)]
        if len(hits)!=1:raise ValueError("Set neutrophil_column in settings.json to the exact LM10 header")
        chosen=hits[0]
    if chosen not in lm:raise ValueError("Specified neutrophil column absent from LM10")
    overlap=lm.index.intersection(expr.index)
    if len(overlap)<10 or np.linalg.matrix_rank(lm.loc[overlap].values)<10:
        raise ValueError("Shared signature matrix cannot distinguish ten columns")
    return lm,chosen,len(overlap)

def settings():
    c=json.loads((HOME/"settings.json").read_text("utf-8-sig"))
    for k in ["threads","group_subsamples","simulated_NR","simulated_R","simulation_seed"]:
        if type(c[k]) is not int or c[k]<1:raise ValueError("Invalid setting: "+k)
    if c["group_mean_file"] not in ["filtered","unfiltered"] or c["fraction_scope"] not in ["cohort","per_group"]:
        raise ValueError("Unsupported profile or fraction scope")
    for k in ["quantile_normalization","gsva_log2p1"]:
        if type(c[k]) is not bool:raise ValueError("Expected a boolean for "+k)
    return c
