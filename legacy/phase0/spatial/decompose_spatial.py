"""Post hoc audit of lineage assignment effects, retaining the original frozen contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

import analyze_spatial as s

HERE = s.HERE
OUT = s.OUT
PANEL = s.PANEL["CRC"]
order = s.RUNS.sort_values(["patient","tissue","run"]).drop_duplicates(["patient","tissue"])
earliest = set(order.loc[order.tissue.eq("c"),"sample_id"])
author = s.crc_annotations()
results = []
audit = []
for f in sorted(list((s.RAW/"CRC").rglob("*cell_feature_matrix.h5")) + list((s.RAW/"CRC").rglob("matrix.mtx.gz"))):
    region = f.parent.name if f.suffix==".h5" else f.parent.parent.name
    if not set(s.RUNS.loc[s.RUNS.region.eq(region),"sample_id"]) & earliest:
        continue
    df,_=s.read_small(f)
    for name,patient,tissue,run,d in s.tissue_splits(f,df,"CRC"):
        if name not in earliest:
            continue
        labs,ep=s.gate(d,"CRC")
        au=author.reindex(d.index).astype("string").fillna("Unlinked").to_numpy(dtype=str)
        x=d[["x_centroid","y_centroid"]].to_numpy()
        depth=d.depth.to_numpy()
        tgt=d[PANEL].to_numpy(float)
        valid=(depth>=5)&np.isfinite(x).all(axis=1)
        pm=d[["CEACAM8","CXCR1","CXCR2"]].to_numpy()>0
        pattern=np.array(["none","CEACAM8","CXCR1","CEACAM8+CXCR1","CXCR2","CEACAM8+CXCR2","CXCR1+CXCR2","all_three"])[pm@np.array([1,2,4])]
        for label in ["N","M","T"]:
            v=pd.DataFrame({"author":au,"epithelial":ep,"lineage":labs,"pattern":(pattern if label=="N" else "-"),
                            "depth":depth,"ifn_transcripts":tgt.sum(axis=1)})
            ag=v[valid & (labs==label)].groupby(["author","epithelial","lineage","pattern"]).agg(
                cells=("depth","size"),depth=("depth","sum"),ifn_transcripts=("ifn_transcripts","sum")).reset_index()
            ag.insert(0,"patient",patient)
            audit.append(ag)
        for group,text in [("M","Macrophage"),("T","T cell")]:
            baseN=valid&(labs=="N"); baseC=valid&(labs==group)
            nsets={"gate":baseN, "depleted":baseN&~ep, "author":valid&(au=="Neutrophil")}
            csets={"gate":baseC, "depleted":baseC&~ep,"author":valid&(au==text)}
            for test in ["depleted","author"]:
                for ng,cg in [("gate","gate"),(test,"gate"),("gate",test),(test,test)]:
                    nn=np.flatnonzero(nsets[ng]); cc=np.flatnonzero(csets[cg])
                    a,b,dist=s.local_pairs(x,nn,cc)
                    sn=s.score(tgt[a].sum(axis=0),depth[a].sum())
                    sc=s.score(tgt[b].sum(axis=0),depth[b].sum())
                    results.append(dict(patient=patient,sample=name,other=group,alternative=test,
                        neut_rule=ng,control_rule=cg,n_neut=len(a),n_control=len(b),
                        neut_score=sn,control_score=sc,delta=sn-sc,eligible=len(a)>=25 and len(b)>=25))
df=pd.DataFrame(results)
df.to_csv(OUT/"CRC_identity_factorial_all.tsv",sep="\t",index=False)
pd.concat(audit).to_csv(OUT/"CRC_gate_composition.tsv",sep="\t",index=False)
rows=[]
for (other,alt,person),g in df.groupby(["other","alternative","patient"]):
    g=g.set_index(["neut_rule","control_rule"])
    aa=g.loc["gate","gate"]; bb=g.loc[alt,alt]; ab=g.loc["gate",alt]; ba=g.loc[alt,"gate"]
    if not (aa.eligible and bb.eligible):
        continue
    row=dict(other=other,alternative=alt,patient=person,base_delta=aa.delta,alternative_delta=bb.delta,
             change_delta=bb.delta-aa.delta,neut_score_change=bb.neut_score-aa.neut_score,
             control_score_change=bb.control_score-aa.control_score,
             common_four_rule_eligible=bool(ab.eligible and ba.eligible),
             base_n_neut=aa.n_neut,alternative_n_neut=bb.n_neut,
             base_n_control=aa.n_control,alternative_n_control=bb.n_control)
    # Symmetric two-factor attribution includes changes to the set of neighboring
    # controls when focal neutrophils change, and the reverse for control selection.
    row["switch_N_rule"] = .5*(ba.delta-aa.delta+bb.delta-ab.delta)
    row["switch_other_rule"] = .5*(ab.delta-aa.delta+bb.delta-ba.delta)
    assert np.isclose(row["switch_N_rule"]+row["switch_other_rule"],row["change_delta"])
    rows.append(row)
d=pd.DataFrame(rows)
d.to_csv(OUT/"CRC_paired_identity_change.tsv",sep="\t",index=False)
sums=[]
for (other,alt),g in d.groupby(["other","alternative"]):
    for common_four,gg in [(False,g),(True,g[g.common_four_rule_eligible])]:
        ss={k:gg[k].median() for k in ["base_delta","alternative_delta","change_delta",
                  "neut_score_change","control_score_change","switch_N_rule","switch_other_rule"]}
        pos=int((gg.change_delta>0).sum());nn=len(gg)
        sums.append(dict(other=other,alternative=alt,all_four_rules=common_four,n=nn,
                         positive_change=pos, sign_p=binomtest(pos,nn).pvalue if nn else np.nan,**ss))
pd.DataFrame(sums).to_csv(OUT/"CRC_paired_identity_summary.tsv",sep="\t",index=False)
print(pd.DataFrame(sums).to_string(index=False))
