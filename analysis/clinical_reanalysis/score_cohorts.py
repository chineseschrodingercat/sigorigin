"""Compare published NeutIFN-15 grouped-profile AUCs with measured tumor GSVA."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import gseapy
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/clinical_reanalysis"
RAW = OUT / "raw"
SETS = {"Neut_IFN15": "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split(),
        "IFNg_6": "IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG".split()}
# Benguigui et al. Fig 7A denominators and Fig S10 signed AUC, PRE and POST shown separately.
PUBLISHED = [
    ("Mariathasan","PRE","BLCA",348,.9681,.5011),
    ("Zhao","PRE","GBM",34,.9993,.5791),
    ("OAK","PRE","NSCLC",318,.8203,.6944),
    ("POPLAR","PRE","NSCLC",87,.4715,.5688),
    ("Braun","PRE","RCC",144,.9997,.6161),
    ("Gide","PRE","SKCM",58,1.,.7784),
    ("Liu","PRE","SKCM",90,.9164,.5724),
    ("Hugo","PRE","SKCM",26,.7914,.5703),
    ("Kim","PRE","STAD",45,1.,.7438),
    ("Van Allen","PRE","SKCM",36,1.,.7705),
    ("Van Allen","POST","SKCM",152,.9834,.4829),
    ("Riaz","PRE","SKCM",51,.9974,.6212),
    ("Riaz","POST","SKCM",51,.5752,.5707)]
TIGER = {"Zhao":"GBM-PRJNA482620","Hugo":"Melanoma-GSE78220","Gide":"Melanoma-PRJEB23709",
         "Braun":"RCC-Braun_2020","Riaz":"Melanoma-GSE91061","Kim":"STAD-PRJEB25780"}

def tab(name, **kwargs):
    return pd.read_csv(RAW/name, sep="\t", **kwargs)

def tiger_input(study, timepoint):
    if study == "Braun":
        snapshot=np.load(RAW/"Braun_author_expression.npz")
        x=pd.DataFrame(snapshot["matrix"],index=snapshot["genes"],columns=snapshot["samples"])
        d=tab("Braun_author_clinical.tsv").rename(columns={"SUBJID":"patient","RNA_ID":"sample"})
        d["response_class"] = d.ORR.map({"CRPR":1,"CR":1,"PR":1,"SD":0,"PD":0})
        d["reason"] = np.where(d.Arm.eq("NIVOLUMAB"),"eligible","everolimus control")
        return x,d
    key = TIGER[study]
    x = tab(f"{key}.expression.tsv").set_index("GENE_SYMBOL").astype(float)
    d = tab(f"{key}.clinical.tsv").rename(columns={"sample_id":"sample","patient_name":"patient"})
    d["sample"] = d["sample"].astype(str)
    d["response_class"] = d.response_NR.map({"N":0,"R":1})
    d["reason"] = "eligible"
    if study == "Zhao":
        truth = pd.read_csv(OUT/"Zhao_timing.tsv",sep="\t",dtype={"patient":str}).rename(columns={"patient":"surgery_patient"})
        d=d.merge(truth[["run_accession","surgery_patient","timepoint","days_to_dose","response"]].rename(columns={"response":"primary_response"}),left_on="sample",right_on="run_accession",validate="one_to_one")
        assert d.patient.str.removeprefix("Pt").eq(d.surgery_patient).all()
        d["response_class"] = d.primary_response.str.lower().map({"yes":1,"no":0})
        d.loc[d.timepoint.ne("PRE"),"reason"]="collected on or after first anti-PD1 dose"
        pre=d.reason.eq("eligible")
        nearest=d.loc[pre].groupby("patient").days_to_dose.transform("max")
        d.loc[nearest.index[nearest.ne(d.loc[pre,"days_to_dose"])],"reason"]="earlier resection before the same patient's closest baseline resection"
    elif study == "Kim":
        ena=tab("PRJEB25780_ena.tsv").set_index("run_accession")
        names=d["sample"].map(ena.sample_title)
        assert names.notna().all() and names.str.endswith("-N").equals(d.Treatment.eq("Normal"))
        d.loc[d.Treatment.eq("Normal"),"reason"]="ENA normal-tissue specimen"
        assert names.loc[d.reason.eq("eligible")].str.fullmatch(r"PB-16-\d+").all()
    else:
        keep_time="ON" if timepoint=="POST" else "PRE"
        d.loc[d.Treatment.ne(keep_time),"reason"]="different sampling time"
        if study=="Hugo":
            # GSE78220 identifies Pt27A/B as synchronous biopsies from patient 27.
            d["patient"] = d.patient.replace({"Pt27A":"Pt27","Pt27B":"Pt27"})
    return x,d

def cbio_input(study):
    key="mel_dfci_2019" if study=="Liu" else "skcm_dfci_2015"
    d=tab(key+"_data_clinical_sample.txt",comment="#").merge(tab(key+"_data_clinical_patient.txt",comment="#"),on="PATIENT_ID",validate="many_to_one")
    d=d.rename(columns={"PATIENT_ID":"patient","SAMPLE_ID":"sample"})
    d["reason"]="eligible"
    if study=="Liu":
        d["response_class"]=d.BR.map({"Complete Response":1,"Partial Response":1,"Stable Disease":0,"Progressive Disease":0})
        d.loc[d.BIOPSY_CONTEXT.ne("Pre-PD1"),"reason"]="outside explicitly annotated pre-PD1 biopsy context"
        x=tab(key+"_data_mrna_seq_tpm.txt").drop(columns="Entrez_Gene_Id").set_index("Hugo_Symbol")
    else:
        d["response_class"]=d.DURABLE_CLINICAL_BENEFIT.map({"CR":1,"PR":1,"SD":0,"PD":0})
        x=tab(key+"_data_mrna_seq_rpkm.txt").set_index("Entrez_Gene_Id")
        hgnc=tab("panel_entrez.tsv").set_index("entrez").symbol
        x.index=[hgnc.get(i,f"Entrez{i}") for i in x.index]
    return x,d

def prepared_scores(study, timepoint, sensitivity=False):
    if study=="Mariathasan":
        d=tab("IMvigor_348_observed_GSVA.tsv",dtype={"patient":str})
        d["response_class"]=d.source_response.map({"CR":1,"PR":1,"SD":0,"PD":0})
        d["reason"]=np.where(d.response_class.isna(),"unevaluable outcome","eligible")
        d["gsva_input"]=True
        d["sample_keys"]=d["sample"]
        return d.loc[d.response_class.notna()].copy(),d,348,None
    x,d=tiger_input(study,timepoint) if study in TIGER else cbio_input(study)
    assert x.columns.is_unique and d["sample"].is_unique
    d.loc[~d["sample"].isin(x.columns),"reason"]="no measured expression"
    d["gsva_input"]=d.reason.eq("eligible")
    m=d.loc[d.gsva_input].copy()
    assert m.patient.notna().all()
    assert m.groupby("patient").response_class.nunique(dropna=False).max()==1
    # Average technical or same-visit tissue replicates on their linear scale before transforming.
    y=x[m["sample"]].copy()
    y.columns=m.patient.astype(str)
    y=y.T.groupby(level=0,sort=False).mean().T
    y=y.loc[y.index.notna()].groupby(level=0,sort=False).mean()
    y=y.dropna().loc[lambda a:a.max(axis=1)>a.min(axis=1)]
    assert (y.min(axis=1)>=0).all() and set(sum(SETS.values(),[])).issubset(y.index)
    # Braun et al. released log2-transformed, ComBat-adjusted upper-quartile-normalized TPMs.
    # Other sources provide nonnegative expression on linear FPKM, TPM or RPKM scales.
    use_log = (study != "Braun") != sensitivity
    gs=gseapy.gsva(data=np.log2(1+y) if use_log else y,gene_sets=SETS,kcdf="Gaussian",weight=1,
                    mx_diff=True,abs_rnk=False,min_size=1,max_size=500,threads=2,outdir=None,verbose=False)
    result=gs.res2d.pivot(index="Name",columns="Term",values="ES").astype(float)
    keys=m.groupby("patient").agg(response_class=("response_class","first"),sample_keys=("sample","|".join))
    keys.index=keys.index.astype(str)
    assert set(keys.index)==set(result.index)
    r=result.join(keys,validate="one_to_one").rename_axis("patient").reset_index()
    d.loc[d.gsva_input & d.response_class.isna(),"reason"]="unevaluable outcome; expression included in unsupervised score"
    return r.loc[r.response_class.notna()].copy(),d,len(y.columns),len(y)

def auc_ci(y,s,seed):
    # Percentile bootstrap within response strata; patient is the independent unit.
    pos=s[y==1]; neg=s[y==0]
    pair=(pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)
    score=pair.mean()
    assert abs(score-roc_auc_score(y,s))<1e-12
    rng=np.random.default_rng(seed)
    a=rng.multinomial(len(pos),np.full(len(pos),1/len(pos)),size=5000)
    b=rng.multinomial(len(neg),np.full(len(neg),1/len(neg)),size=5000)
    boots=np.sum((a@pair)*b,axis=1)/(len(pos)*len(neg))
    return [score,*np.quantile(boots,[.025,.975])]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--available-only",action="store_true",help="Partial inventory while inputs download")
    args=ap.parse_args()
    tables=[];scores=[];flow=[]
    for i,(study,tp,cancer,n,panel,gamma) in enumerate(PUBLISHED):
        result=dict(study=study,timepoint=tp,cancer=cancer,fig7_n=n,published_Neut_IFN15=panel,published_IFNg_6=gamma)
        if study in {"OAK","POPLAR"}:
            result["status"]="controlled-access full transcriptome; publicly released reduced matrix contains 2/15 panel genes"
        elif (study,tp)==("Van Allen","POST"):
            result["status"]="no independently verified post-treatment cohort matching n=152"
        else:
            try:
                r,d,nfit,ngenes=prepared_scores(study,tp)
                if study!="Mariathasan":
                    alt,_,_,_=prepared_scores(study,tp,sensitivity=True)
                    assert list(alt.patient)==list(r.patient)
            except FileNotFoundError:
                if not args.available_only: raise
                result["status"]="not yet downloaded"
            else:
                r["study"]=study;r["timepoint"]=tp
                scores.append(r[["study","timepoint","patient","sample_keys","response_class",*SETS]])
                d["study"]=study;d["analysis_timepoint"]=tp
                flow.append(d[["study","analysis_timepoint","sample","patient","gsva_input","response_class","reason"]])
                y=r.response_class.to_numpy(int)
                assert r.patient.is_unique and set(y)=={0,1}
                result.update(status="scored",n_patients=len(r),responders=y.sum(),nonresponders=len(r)-y.sum(),n_gsva_profiles=nfit,variable_genes=ngenes)
                for j,name in enumerate(SETS):
                    auc,lo,hi=auc_ci(y,r[name].to_numpy(float),20261129+i)
                    if study!="Mariathasan":
                        result[f"alternate_scale_{name}"]=roc_auc_score(y,alt[name].to_numpy(float))
                    result.update({f"measured_{name}":auc,f"ci_low_{name}":lo,f"ci_high_{name}":hi})
        tables.append(result)
    for name,d in [("published_vs_measured",pd.DataFrame(tables)),("patient_scores",pd.concat(scores)),("specimen_flow",pd.concat(flow))]:
        d.to_csv(OUT/(name+".tsv"),sep="\t",index=False,float_format="%.10g")
    print(pd.DataFrame(tables)[["study","timepoint","n_patients","responders","measured_Neut_IFN15","ci_low_Neut_IFN15","ci_high_Neut_IFN15","measured_IFNg_6"]].to_string(index=False),flush=True)
    (OUT/"software.json").write_text(json.dumps({"python":platform.python_version(),"gseapy":gseapy.__version__,"pandas":pd.__version__,"numpy":np.__version__},indent=2))

if __name__=="__main__":
    main()
