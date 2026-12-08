"""Reanalyze matched human cancer and stromal cell transcriptomes."""
import csv
import gzip
import json
import re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
panel_table=pd.read_csv(P/"frozen_gene_sets.tsv",sep="\t")
SETS=panel_table.groupby("panel",sort=False).symbol.apply(list).to_dict()
IFN=SETS["NeutIFN15"]
assert len(IFN)==15 and len(SETS["Alpha88"])==88 and not set(IFN).intersection(SETS["Alpha88"])
TARGETS=list(dict.fromkeys(g for members in SETS.values() for g in members))


def series_metadata(study):
    with gzip.open(P/f"{study}_meta.txt.gz","rt",encoding="utf8") as f:
        rows=[row for row in csv.reader(f,delimiter="\t") if row and row[0].startswith("!Sample_")]
    mandatory={"GSM":"geo_accession","title":"title"}
    m=pd.DataFrame({key:next(r[1:] for r in rows if r[0]=="!Sample_"+label) for key,label in mandatory.items()})
    for row in rows:
        if row[0]=="!Sample_characteristics_ch1":
            for idx,value in enumerate(row[1:]):
                if ": " in value:
                    key,_,val=value.partition(": ")
                    if key=="genotype":key="genotypes"
                    m.at[idx,key]=val
        if row[0]=="!Sample_description":m["description"]=row[1:]
    return m


def melanoma():
    m=series_metadata("GSE154996")
    data=pd.read_csv(P/"GSE154996_Raw_Gene_Counts_Matrix.txt.gz",sep="\t",keep_default_na=False)
    data=data.set_index("GeneId").filter(regex=r"\.Counts$")
    data.columns=data.columns.str.replace(r"\.Counts$","",regex=True)
    assert set(data.columns)==set(m.description)
    # GEO reuses the parental cell-line ID and wild-type genotype field for three
    # acquired-resistance derivatives. Their official library labels distinguish them.
    m=m.loc[m["tissue/cell type"].eq("Melanoma")&m["genotypes"].eq("wild type")&~m.description.str.contains(r"\.AR\.",regex=True)].copy()
    m["source"]=m["cell line"];m["sample"]=m.description
    m["stim"]=m.treatment.map({"IFNG Control":"control","IFNG 6hr":"IFNg"})
    m["hours"]=6
    assert len(m)==88 and not m.duplicated(["source","stim"]).any()
    return data[m["sample"]],m


def renal():
    soft=(P/"GSE199107_gsm_original.soft").read_text(encoding="utf8").replace("\r","")
    info=[]
    for block in soft.split("^SAMPLE = ")[1:]:
        rows=block.splitlines()
        ann={r.split(" = ",1)[1].split(": ",1)[0]:r.split(" = ",1)[1].split(": ",1)[1] for r in rows if r.startswith("!Sample_characteristics_ch1 =")}
        if ann["sirna"]!="Control scrambled siRNA":continue
        info.append({"GSM":rows[0],"source":ann["cell line"],"stim":"control" if ann["treatment"]=="None" else "IFNg",
                     "sample":next(r.split(" = ",1)[1] for r in rows if r.startswith("!Sample_description =")),"hours":24,
                     "reported_treatment":ann["treatment"]})
    m=pd.DataFrame(info)
    assert len(m)==12 and (m.groupby(["source","stim"]).size()==3).all()
    dat=pd.read_csv(P/"GSE199107_Raw_gene_counts_matrix.txt.gz",sep="\t",index_col=0)
    dat.index=dat.index.str.replace(r"\.\d+$","",regex=True)
    ref=pd.read_csv(P/"target_hgnc_map.tsv",sep="\t").dropna(subset=["ensembl_gene_id","symbol"])
    names=ref.loc[ref.symbol.isin(TARGETS),["ensembl_gene_id","symbol"]].set_index("ensembl_gene_id").symbol
    assert names.index.is_unique
    dat=dat.rename(index=names)
    return dat[m["sample"]],m


def fibroblast():
    m=series_metadata("GSE237690")
    m=m.loc[m["disease state"].eq("Control")&m["treatment"].isin(["NoStim","IFNA","IFNG"])].copy()
    m["source"]=m["patient"].astype(str);m["sample"]=m.title
    m["stim"]=m.treatment.map({"IFNA":"IFNa","IFNG":"IFNg","NoStim":"control"})
    m["hours"]=6
    assert not m.duplicated(["source","stim"]).any()
    dat=pd.read_csv(P/"GSE237690_readcount.txt.gz",sep="\t",index_col=0,keep_default_na=False)
    assert set(m["sample"]).issubset(dat)
    return dat[m["sample"]],m


def hct():
    with ZipFile(P/"HCT116_CD8_coculture.zip") as z:
        fn,=[x for x in z.namelist() if x.startswith("In vitro cell line/") and x.endswith("gene_counts.tsv")]
        with z.open(fn) as stream:
            dat=pd.read_csv(stream,sep="\t",keep_default_na=False)
    dat=dat.set_index("gene_name").filter(regex="^HCT116_")
    m=pd.DataFrame({"GSM":"","source":"HCT116","sample":dat.columns.to_list(),"hours":48})
    m["stim"]=m["sample"].map(lambda x: "CD8 coculture" if "_EpiT_" in x else "control")
    return dat,m


def score(study, dat, m):
    assert dat.columns.is_unique and m["sample"].is_unique and not m.stim.isna().any()
    assert not dat.isna().any().any() and (dat.min()>=0).all()
    # Collapse multiple genes with the same symbol without changing library totals.
    dat=dat.loc[~dat.index.astype(str).str.startswith("__")].groupby(level=0,sort=False).sum()
    aliases={"FAM46A":"TENT5A","WARS":"WARS1","FTSJD2":"CMTR1"}
    for old,new in aliases.items():
        if new not in dat.index and old in dat.index:dat.rename(index={old:new},inplace=True)
    cv={name:{"found":len(set(mem)&set(dat.index)),"total":len(mem),"missing":sorted(set(mem)-set(dat.index))} for name,mem in SETS.items()}
    assert cv["NeutIFN15"]["found"]==15
    present=[g for g in TARGETS if g in dat.index]
    totals=dat.sum()
    assert (totals>0).all()
    def score_cols(counts,depth):
        logcpm=np.log2(1+1e6*counts.div(depth,axis=1))
        out=pd.DataFrame({name:logcpm.reindex([g for g in members if g in logcpm.index]).mean() for name,members in SETS.items()})
        return out,logcpm
    counts=dat.loc[present].T.reindex(m["sample"])
    counts.index=m.index
    m["study"]=study
    sample_scores,_=score_cols(dat.loc[present,m["sample"]],totals.reindex(m["sample"]))
    scores=m.merge(sample_scores.rename_axis("sample").reset_index(),on="sample",validate="one_to_one")
    counts["library_size"]=m["sample"].map(totals)
    pooled=counts.groupby([m.source,m.stim,m.hours]).sum()
    depth=pooled.pop("library_size")
    pooled_scores, pooled_log=score_cols(pooled.T,depth)
    pooled_scores=pooled_scores.reset_index()
    cols=["source","hours"]
    ctrl=pooled_scores[pooled_scores.stim.eq("control")].drop(columns=["stim"])
    linked=pooled_scores[~pooled_scores.stim.eq("control")].merge(ctrl,on=cols,how="left",suffixes=("","_control"),validate="many_to_one",indicator=True)
    dropped=linked.loc[linked._merge.eq("left_only"),["source","stim","hours"]].to_dict("records")
    linked=linked[linked._merge.eq("both")].drop(columns="_merge")
    for name in SETS:linked[name+"_delta"]=linked[name]-linked[name+"_control"]
    linked["study"]=study
    genes=[]
    for _,row in linked.iterrows():
        after=(row.source,row.stim,row.hours);before=(row.source,"control",row.hours)
        delta=pooled_log.loc[IFN,after]-pooled_log.loc[IFN,before]
        for gene,v in delta.items():genes.append({"study":study,"source":row.source,"stim":row.stim,"hours":row.hours,"gene":gene,"delta":v})
    means=scores.groupby(["source","hours","stim"])[list(SETS)].mean().reset_index()
    control_means=means[means.stim.eq("control")].drop(columns="stim")
    sensitivity=means[~means.stim.eq("control")].merge(control_means,on=["source","hours"],suffixes=("","_ctrl"))
    sensitivity["delta_mean_replicate_scores"]=sensitivity.NeutIFN15-sensitivity.NeutIFN15_ctrl
    linked=linked.merge(sensitivity[["source","hours","stim","delta_mean_replicate_scores"]],on=["source","hours","stim"],validate="one_to_one")
    return scores,linked,genes,{"target_gene_coverage":cv,"sample_count":len(m),"all_gene_rows_after_symbol_collapse":len(dat),
                              "unmatched_stimulated":dropped,"cells_or_donors_with_pairs":linked.source.nunique()}


def main():
    sample_tables=[];pairs=[];gene_rows=[];audits={}
    for study,fn in [("GSE154996",melanoma),("GSE199107",renal),("GSE237690",fibroblast),("HCT116_CD8",hct)]:
        m,l,g,q=score(study,*fn());sample_tables.append(m);pairs.append(l);gene_rows.extend(g);audits[study]=q
    s=pd.concat(sample_tables,ignore_index=True);p=pd.concat(pairs,ignore_index=True);g=pd.DataFrame(gene_rows)
    s.to_csv(P/"sample_scores.tsv",sep="\t",index=False);p.to_csv(P/"paired_response.tsv",sep="\t",index=False)
    g.to_csv(P/"per_gene_changes.tsv",sep="\t",index=False)
    d=p.groupby(["study","stim"]).agg(units=("source","nunique"),positive=("NeutIFN15_delta",lambda a:a.gt(0).sum()),
                   med_delta=("NeutIFN15_delta","median"),min_delta=("NeutIFN15_delta","min"),max_delta=("NeutIFN15_delta","max"),
                   baseline_median=("NeutIFN15_control","median"),post_median=("NeutIFN15","median"),
                   alpha88_median_delta=("Alpha88_delta","median"),ifng6_median_delta=("IFNg6_delta","median"))
    d["genes_with_positive_median"]=g.groupby(["study","stim","gene"]).delta.median().gt(0).groupby(level=[0,1]).sum()
    d["rho_delta15_vs_alpha88"]=p.groupby(["study","stim"]).apply(lambda s:s.NeutIFN15_delta.corr(s.Alpha88_delta,method="spearman") if len(s)>2 else np.nan,include_groups=False)
    d.to_csv(P/"results_by_source.tsv",sep="\t")
    (P/"input_audit.json").write_text(json.dumps(audits,indent=2,ensure_ascii=False,default=int)+"\n",encoding="utf8")
    print(d.round(3).to_string());print(p.loc[p.study.eq("GSE199107"),["source","NeutIFN15_delta","delta_mean_replicate_scores"]].round(3).to_string(index=False))
    print({k:v["target_gene_coverage"] for k,v in audits.items()})


if __name__=="__main__":
    main()
