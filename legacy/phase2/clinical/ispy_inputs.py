"""Prepare I-SPY2 scores before linking pCR and audit independent public clinical tables."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import zipfile

from lxml import etree
import numpy as np
import pandas as pd
import requests
from scipy.stats import rankdata


HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
PH0=PROJECT/"phase0"/"clinical"
DATA=PH0/"inputs"/"ISPY2"
OUT=HERE/"results"
SRC=HERE/"sources"
NAMES=["NeutIFN15","IFNalpha","IFNg6","NeuAbundance"]
TREAT="Paclitaxel + Pembrolizumab"
CTRL="Paclitaxel"
WOLF="https://ars.els-cdn.com/content/image/1-s2.0-S1535610822002161-mmc3.xlsx"
TCIA="https://www.cancerimagingarchive.net/wp-content/uploads/ISPY2-Imaging-Cohort-1-Clinical-Data.xlsx"


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def external(name,url):
    f=SRC/name
    if not f.exists():
        r=requests.get(url,timeout=40)
        r.raise_for_status();f.write_bytes(r.content)
    return f


def metadata():
    parts=[]
    for f in sorted(DATA.glob("*series_matrix.txt.gz")):
        fields={}
        with gzip.open(f,"rt",encoding="utf8") as fh:
            for line in fh:
                if line.startswith("!series_matrix_table_begin"):break
                if line.startswith("!Sample_characteristics_ch1"):
                    pieces=next(csv.reader([line],delimiter="\t"))[1:]
                    key=pieces[0].split(": ",1)[0]
                    fields[key]=[v.split(": ",1)[1] if ": " in v else None for v in pieces]
                if line.startswith("!Sample_geo_accession"):
                    fields["GSM"]=next(csv.reader([line],delimiter="\t"))[1:]
        parts.append(pd.DataFrame(fields).assign(platform=f.name.split("-")[1].split("_")[0]))
    return pd.concat(parts,ignore_index=True).rename(columns={"patient id":"ID","adjustment method":"batch_adjustment"})


def alias(symbol,observed):
    docs_dir=SRC/"hgnc"
    docs_dir.mkdir(exist_ok=True)
    def get(kind,term):
        public_cache=PROJECT/"phase1"/"clinical"/"hgnc"/(("approved_" if kind=="symbol" else "previous_")+term+".json")
        p=docs_dir/(kind+"_"+term+".json")
        if public_cache.exists(): p=public_cache
        if not p.exists():
            r=requests.get(f"https://rest.genenames.org/fetch/{kind}/{term}",headers={"Accept":"application/json"},timeout=25)
            r.raise_for_status();p.write_text(json.dumps(r.json())+"\n",encoding="utf8")
        return json.loads(p.read_text("utf8"))["response"]["docs"]
    a=get("symbol",symbol)
    if len(a)!=1:return None
    candidates=set(a[0].get("prev_symbol",[]))&observed
    if len(candidates)!=1:return None
    v=candidates.pop();b=get("prev_symbol",v)
    return v if len(b)==1 and b[0]["hgnc_id"]==a[0]["hgnc_id"] else None


def clinical_source_audit(cohort):
    wf=external("Wolf_2022_TableS2.xlsx",WOLF)
    tc=external("TCIA_ISPY2_Clinical.xlsx",TCIA)
    with zipfile.ZipFile(wf) as z:
        strings=["".join(t.itertext()) for t in etree.fromstring(z.read("xl/sharedStrings.xml"))]
        rows=etree.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row")
        def vals(row):
            d={}
            for cell in row:
                key="".join(c for c in cell.get("r") if c.isalpha())
                raw=cell.findtext("{*}v")
                if raw is not None:d[key]=strings[int(raw)] if cell.get("t")=="s" else raw
            return d
        cols=vals(rows[1]); records=[{cols[letter]:v for letter,v in vals(row).items() if letter in cols} for row in rows[2:]]
        wolf=pd.DataFrame(records).rename(columns={"Patient Identifier":"ID","Arm":"arm","pCR":"pcr","HR":"hr","HER2":"her2","MP2":"mp"})
    tcia=pd.read_excel(tc,dtype=str).rename(columns={"Patient_ID":"ID","Arm":"arm","pCR":"pcr","HR":"hr","HER2":"her2","MP":"mp"})
    data={}
    for name,other,source,local in [("Wolf_2022_S2",wolf,WOLF,wf),("TCIA",tcia,TCIA,tc)]:
        assert other.ID.is_unique
        required=["ID","arm","pcr","hr","her2","mp"]
        a=cohort[required].merge(other[required],on="ID",validate="one_to_one",suffixes=("_geo","_other"))
        data[name]={"source":source,"sha256":sha(local),"rows":len(other),"matched_to_GEO_248":len(a),
              "disagreements":{key:int((a[key+"_geo"]!=a[key+"_other"]).sum()) for key in required[1:]},
              "column_names":other.columns.tolist()}
    save("concurrency_source_audit.json",data)


def main():
    OUT.mkdir(exist_ok=True);SRC.mkdir(exist_ok=True)
    md=metadata()
    cohort=md[md.arm.isin([CTRL,TREAT]) & md.her2.eq("0")].copy()
    assert len(cohort)==248 and cohort.ID.is_unique
    assert cohort.tissue.str.contains("pre-treatment",regex=False).all()
    assay=next(DATA.glob("*meanCol_geneLevel_n988.txt.gz"))
    source_manifest=json.loads((PH0/"inputs"/"download_manifest.json").read_text("utf8"))
    for f in DATA.iterdir():
        rec=next(x for x in source_manifest["files"] if x["local"].endswith(f.name))
        assert rec["sha256"]==sha(f)
    mat=pd.read_csv(assay,sep="\t",index_col=0,keep_default_na=False,na_values=["","NA"])
    assert mat.shape[1]==988
    available={k:[c for c in mat.columns if c.split("-",1)[0]==k] for k in cohort.ID}
    cols=[]
    for sid,platform in zip(cohort.ID,cohort.platform):
        choices=available[sid]
        if len(choices)>1:
            suffix=platform if platform=="GPL20078" else "GPL16233"
            choices=[c for c in choices if c.endswith(suffix)]
        assert len(choices)==1
        cols.append(choices[0])
    raw=mat[cols].copy(); raw.columns=cohort.ID.tolist()
    duplicate=int(raw.index.duplicated().sum())
    raw=raw.loc[raw.index.notna()].groupby(level=0,sort=False).mean()
    observed=set(raw.index)
    lib=pd.read_csv(PH0/"results"/"signature_gene_coverage.csv")[["signature","gene"]]
    mapping={g:(g if g in observed else alias(g,observed)) for g in lib.gene.unique()}
    targets=sorted({g for g in mapping.values() if g}); idx=raw.index.get_indexer(targets)
    rank_cols={}
    background={}
    for sid in raw:
        values=raw[sid].to_numpy(dtype=float)
        mask=np.isfinite(values);background[sid]=int(mask.sum())
        ranks=np.full(len(values),np.nan)
        ranks[mask]=rankdata(values[mask],method="average")/mask.sum()
        rank_cols[sid]=ranks[idx]
    ranks=pd.DataFrame(rank_cols,index=targets)
    cov=[]
    sc=pd.DataFrame(index=raw.columns)
    for name,sub in lib.groupby("signature"):
        wanted=sub.gene.tolist()
        present=[mapping[g] for g in wanted if mapping[g] is not None]
        assert len(present)==len(set(present))
        nr=ranks.loc[present].count()
        sc[name]=ranks.loc[present].mean().where(nr>=math.ceil(.8*len(wanted)))
        sc[name+"_measured"]=nr
        for gene in wanted:
            observed_name=mapping[gene];cov.append({"signature":name,"gene":gene,"observed":observed_name,
                "match":"exact" if observed_name==gene else ("HGNC_previous" if observed_name else "missing"),
                "finite_patients":int(ranks.loc[observed_name].count()) if observed_name else 0})
    sc["finite_background_genes"]=pd.Series(background);sc.index.name="ID"
    sc.to_csv(OUT/"scores_before_outcome_join.csv",float_format="%.15g")
    pd.DataFrame(cov).to_csv(OUT/"signature_coverage.csv",index=False)
    sc[NAMES].corr(method="spearman").to_csv(OUT/"score_spearman.csv")
    save("score_audit.json",{"all_GEO_profiles":len(md),"all_GEO_unique_patients":md.ID.nunique(),"selected_HER2neg":len(cohort),
             "selected_duplicates":int(cohort.ID.duplicated().sum()),"raw_expression_rows":mat.shape[0],"unique_observed_symbols":len(raw),
             "duplicate_expression_gene_rows":duplicate,"finite_background_min":min(background.values()),"finite_background_max":max(background.values()),
             "coverage":[{"name":n,"defined":len(lib[lib.signature==n]),"min_genes":int(sc[n+"_measured"].min()),"max_genes":int(sc[n+"_measured"].max()),"valid_patients":int(sc[n].count())} for n in NAMES],
             "VIF":dict(zip(NAMES,np.diag(np.linalg.inv(sc[NAMES].corr().to_numpy()))))})
    # Only now join outcomes.
    d=cohort.merge(sc,on="ID",validate="one_to_one")
    d["treatment"]=d.arm.eq(TREAT).astype(int)
    assert d.pcr.isin(["0","1"]).all() and d.hr.isin(["0","1"]).all() and d.mp.isin(["0","1"]).all()
    d.to_csv(OUT/"GSE194040_linked_248.csv",index=False,float_format="%.15g")
    d.groupby(["arm","platform","batch_adjustment","hr","mp"]).agg(n=("ID","size")).reset_index().to_csv(OUT/"support_table.csv",index=False)
    clinical_source_audit(cohort)
    print(len(d),d.groupby(["arm","platform","batch_adjustment"]).size().to_dict(),flush=True)


if __name__=="__main__":main()
