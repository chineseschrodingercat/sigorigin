"""Score healthy, purified myeloid cell transcriptomes by verified donor ID."""
import csv
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

OUT = Path(__file__).resolve().parent
IFN15 = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
IFNG6 = "IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG".split()
FILES = {
    "GSE131990_norm.txt.gz": ("GSE131990","suppl/GSE131990_normalizedCounts.txt.gz"),
    "GSE131990_matrix.txt.gz": ("GSE131990","matrix/GSE131990_series_matrix.txt.gz"),
    "GSE288312_counts.csv.gz": ("GSE288312","suppl/GSE288312_Gene_counts_Wright_2025.csv.gz"),
    "GSE288312_matrix.txt.gz": ("GSE288312","matrix/GSE288312_series_matrix.txt.gz"),
}


def collect_sources():
    manifest=[]
    for filename,(acc,suffix) in FILES.items():
        url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{acc[:-3]}nnn/{acc}/{suffix}"
        path=OUT/filename
        if not path.exists():
            response=requests.get(url,timeout=60)
            response.raise_for_status()
            assert response.content[:2] == b"\x1f\x8b"
            path.write_bytes(response.content)
        manifest.append({"file":filename,"url":url,"bytes":path.stat().st_size,
                         "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    pd.DataFrame(manifest).to_csv(OUT/"data_sources.tsv",sep="\t",index=False)


def metadata(acc):
    with gzip.open(OUT/f"{acc}_matrix.txt.gz","rt",encoding="utf8") as src:
        rows=[r for r in csv.reader(src,delimiter="\t") if r and r[0].startswith("!Sample")]
    def select(key,prefix=None):
        candidates=[r[1:] for r in rows if r[0]=="!Sample_"+key and (prefix is None or all(x.startswith(prefix) for x in r[1:]))]
        assert len(candidates)==1,(key,prefix)
        return [x.removeprefix(prefix or "") for x in candidates[0]]
    table=pd.DataFrame({"GSM":select("geo_accession"),"study":acc})
    if acc=="GSE131990":
        table["sample"]=select("title")
        table["donor"]=select("characteristics_ch1","donor: ")
        table["cell"]=select("characteristics_ch1","cell type: ")
        table["stim"]=select("characteristics_ch1","stimulation: ")
        table["hours"]=4
        assert all("4 hours" in x for x in select("treatment_protocol_ch1"))
        assert all(t.startswith(d+"_"+c+"_") for t,d,c in table[["sample","donor","cell"]].to_numpy())
        table["stim"]=table.stim.replace({"IFN-B1a":"IFNb","IFN-y":"IFNg","IFN-lambda2":"IFNl","Buffer":"control",
                                        "IL-4":"IL4","IL-10":"IL10","IL-13":"IL13"})
    else:
        table["sample"]=select("description","Library name: ")
        table["donor"]=["Donor_"+x for x in select("description","Donor_")]
        table["cell"]="PMNs"
        treatment=select("characteristics_ch1","treatment: ")
        assert all(x.startswith("1h ") for x in treatment)
        table["hours"]=1
        table["stim"]=[x.partition("_")[0] for x in table["sample"]]
        table["stim"]=table["stim"].replace({"UT":"control","IFNG":"IFNg","IFNA":"IFNa"})
    assert table.GSM.is_unique and table["sample"].is_unique
    assert not table.duplicated(["donor","cell","hours","stim"]).any()
    return table


def main():
    collect_sources()
    hallmark_path=OUT.parents[1]/"phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt"
    hallmark=next(l for l in hallmark_path.read_text().splitlines() if l.startswith("HALLMARK_INTERFERON_ALPHA_RESPONSE\t")).split("\t")[2:]
    alpha=[g for g in hallmark if g not in IFN15]
    assert len(alpha)==88 and len(set(alpha)&set(IFN15))==0
    sets={"NeutIFN15":IFN15,"Alpha88":alpha,"IFNg6":IFNG6}
    samples=[]; qc=[]; gene_deltas=[]
    for acc in ["GSE131990","GSE288312"]:
        meta=metadata(acc)
        if acc=="GSE131990":
            dat=pd.read_csv(OUT/"GSE131990_norm.txt.gz",sep="\t").set_index("Gene")
            unit="author DESeq2 normalized counts"
        else:
            dat=pd.read_csv(OUT/"GSE288312_counts.csv.gz").drop(columns=["Unnamed: 0"]).set_index("GeneID")
            assert (dat.to_numpy()>=0).all() and (dat.to_numpy()%1==0).all()
            dat=1e6*dat.div(dat.sum(axis=0),axis=1)
            unit="CPM from supplied raw gene counts"
        assert set(dat.columns)==set(meta["sample"])
        assert dat.index.notna().all() and dat.index.is_unique and not dat.isna().any().any()
        # HGNC:18345 and HGNC:12729 each have exactly one historical symbol in both inputs.
        for old, current in {"FAM46A":"TENT5A","WARS":"WARS1"}.items():
            if old in dat.index:
                assert current not in dat.index
                dat=dat.rename(index={old:current})
        print(acc,len(meta),"samples",dat.shape[0],"genes",sorted(meta.stim.unique()))
        dat=np.log2(1+dat)
        for name,genes in sets.items():
            covered=[g for g in genes if g in dat.index]
            qc.append({"study":acc,"gene_set":name,"unit":unit,"available":len(covered),
                       "total":len(genes),"missing":",".join(g for g in genes if g not in covered)})
            assert len(covered)==len(genes)
            meta[name]=meta["sample"].map(dat.loc[covered].mean(axis=0))
        samples.append(meta)
        for (_,cell,donor,hours), group in meta.groupby(["study","cell","donor","hours"]):
            control=group.loc[group.stim.eq("control"),"sample"]
            if control.empty:continue
            for _,r in group.loc[~group.stim.eq("control")].iterrows():
                delta=(dat.loc[IFN15,r["sample"]] - dat.loc[IFN15,control.item()]).rename("log_difference")
                for gene,value in delta.items():
                    gene_deltas.append({"study":acc,"cell":cell,"donor":donor,"stim":r["stim"],
                                        "hours":hours,"gene":gene,"log_difference":value})
    meta=pd.concat(samples,ignore_index=True)
    qc=pd.DataFrame(qc)
    qc.to_csv(OUT/"gene_coverage.tsv",sep="\t",index=False)
    meta.to_csv(OUT/"sample_scores.tsv",sep="\t",index=False)
    keys=["study","donor","cell","hours"]
    controls=meta[meta.stim.eq("control")][keys+["GSM",*sets]]
    paired=meta[~meta.stim.eq("control")].merge(controls,on=keys,suffixes=("","_control"),how="left",validate="many_to_one",indicator=True)
    paired.loc[paired._merge.eq("left_only")].to_csv(OUT/"unpaired.tsv",sep="\t",index=False)
    paired=paired.loc[paired._merge.eq("both")].drop(columns="_merge").copy()
    for name in sets:
        paired[name+"_delta"]=paired[name]-paired[name+"_control"]
    paired.to_csv(OUT/"paired_responses.tsv",sep="\t",index=False)
    grouping=["study","cell","stim"]
    summary=paired.groupby(grouping).agg(n=("donor","nunique"),median_baseline=("NeutIFN15_control","median"),
                median_treated=("NeutIFN15","median"),median_delta=("NeutIFN15_delta","median"),
                min_delta=("NeutIFN15_delta","min"),max_delta=("NeutIFN15_delta","max"),
                positive=("NeutIFN15_delta",lambda v:v.gt(0).sum()),
                median_alpha88_delta=("Alpha88_delta","median"),median_g6_delta=("IFNg6_delta","median"))
    gd=pd.DataFrame(gene_deltas)
    gd.to_csv(OUT/"gene_paired_responses.tsv",sep="\t",index=False)
    positive=gd.groupby(grouping+["gene"]).log_difference.min().gt(0)
    summary["genes_positive_in_every_paired_donor"]=positive.groupby(level=grouping).sum()
    summary.to_csv(OUT/"response_by_study_cell_stimulus.tsv",sep="\t")
    d=paired[paired.study.eq("GSE131990")]
    diffs=[]
    for name in sets:
        mat=d.pivot(index=["donor","stim"],columns="cell",values=name+"_delta")
        for ref in ["Monos","Macs","DCs"]:
            contrast=(mat.PMNs-mat[ref]).rename("N_change_minus_other_change").reset_index()
            contrast["other"]=ref;contrast["score"]=name;diffs.append(contrast)
    comparisons=pd.concat(diffs,ignore_index=True)
    comparisons.to_csv(OUT/"donor_paired_lineage_interactions.tsv",sep="\t",index=False)
    print(qc.to_string(index=False))
    print(summary.round(2).to_string())
    print(comparisons.loc[comparisons.score.eq("NeutIFN15") & comparisons.stim.isin(["IFNb","IFNg"])].groupby(["stim","other"]).N_change_minus_other_change.agg(["min","median","max"]).round(2))


if __name__=="__main__":
    main()
