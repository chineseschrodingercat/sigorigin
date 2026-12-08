"""Independent donor-matched IFN-only perturbations in iPSC-derived macrophages."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cytokine_response import IFN15, IFNG6

ROOT=Path(__file__).resolve().parent
COUNT_FILE="MacroMap_raw_expression.txt.gz"
COUNT_URL="https://zenodo.org/api/records/11563707/files/MacroMap_raw_expression.txt.gz/content"
COUNT_MD5="3e585dfeb097368db7eaab9889f76f58"


def fetch_matrix():
    path=ROOT/COUNT_FILE
    if not path.is_file():
        with requests.get(COUNT_URL,stream=True,timeout=(15,120)) as response:
            response.raise_for_status()
            partial=path.with_suffix(".download")
            with partial.open("wb") as target:
                for chunk in response.iter_content(1024*1024):
                    target.write(chunk)
            with partial.open("rb") as handle:
                assert hashlib.file_digest(handle,"md5").hexdigest()==COUNT_MD5
            partial.replace(path)
    with path.open("rb") as handle:
        assert hashlib.file_digest(handle,"md5").hexdigest()==COUNT_MD5
    return path


def main():
    path=fetch_matrix()
    meta=pd.read_csv(ROOT/"MacroMap_sample_metadata.tsv",sep="\t",dtype={"Hours":str})
    with gzip.open(path,"rt") as handle:
        header=handle.readline().rstrip().split("\t")
    assert len(header)==len(set(header)) and set(header[6:])==set(meta.SampleID_RunID)
    m=meta.loc[meta.Stimulus.isin(["Ctrl","IFNB","IFNG"]) & meta.Hours.isin(["6","24"])].copy()
    # The authors corrected swaps using genotype. Read the study Line field explicitly;
    # the library-name stem can disagree with it. Keep source clones paired first.
    assert m.groupby("Donor").Line.nunique().eq(1).all()
    m["original_stem_agrees_with_Line"]=m.Donor.str.split("_").str[0].eq(m.Line)
    assert not m.duplicated(["Donor","Stimulus","Hours"]).any()
    use=m.SampleID_RunID.tolist()
    hallmark_path=ROOT.parents[1]/"phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt"
    hallmark=next(row.split("\t")[2:] for row in hallmark_path.read_text().splitlines() if row.startswith("HALLMARK_INTERFERON_ALPHA_RESPONSE\t"))
    groups={"NeutIFN15":IFN15,"Alpha88":[x for x in hallmark if x not in IFN15],"IFNg6":IFNG6}
    targets=set(g for genes in groups.values() for g in genes)
    hgnc=pd.read_csv(ROOT/"hgnc_symbol_map.tsv",sep="\t")
    annot=hgnc.loc[hgnc.symbol.isin(targets)&hgnc.ensembl_gene_id.notna(),["ensembl_gene_id","symbol"]]
    assert annot.symbol.nunique()==len(targets) and annot.ensembl_gene_id.is_unique
    id_to_symbol=annot.set_index("ensembl_gene_id").symbol
    sums=pd.Series(0,index=use,dtype=np.int64)
    picked=[]
    # Read only the three pure cytokine/control conditions, retaining the full count denominator.
    n_genes=0
    for part in pd.read_csv(path,sep="\t",usecols=["Geneid",*use],chunksize=384, dtype={name:np.int64 for name in use}):
        n_genes+=len(part)
        x=part.set_index("Geneid")
        assert x.min().min()>=0
        sums=sums.add(x.sum(axis=0),fill_value=0)
        x.index=x.index.str.replace(r"\.\d+$","",regex=True)
        hit=x[x.index.isin(id_to_symbol.index)].copy()
        if len(hit):
            hit.index=hit.index.map(id_to_symbol)
            picked.append(hit)
    selected=pd.concat(picked)
    assert not selected.index.duplicated().any()
    assert set(IFN15).issubset(selected.index) and sums.gt(0).all()
    logcpm=np.log2(1+selected.div(sums,axis=1)*1e6)
    m["total_fragments"]=m.SampleID_RunID.map(sums)
    coverage={}
    for key,genes in groups.items():
        available=[g for g in genes if g in logcpm.index]
        coverage[key]={"available":len(available),"total":len(genes),"missing":sorted(set(genes)-set(available))}
        m[key]=m.SampleID_RunID.map(logcpm.loc[available].mean(axis=0))
    m.to_csv(ROOT/"macromap_sample_scores.tsv",sep="\t",index=False)
    join=["Line","Donor","Hours"]
    ctl=m.loc[m.Stimulus.eq("Ctrl"),join+["SampleID_RunID",*groups]]
    pairs=m.loc[~m.Stimulus.eq("Ctrl")].merge(ctl,on=join,suffixes=("","_control"),how="left",validate="many_to_one",indicator=True)
    missing=pairs.loc[pairs._merge.eq("left_only"),["SampleID_RunID","Line","Donor","Stimulus","Hours"]]
    missing.to_csv(ROOT/"macromap_unpaired_samples.tsv",sep="\t",index=False)
    pairs=pairs.loc[pairs._merge.eq("both")].drop(columns="_merge")
    for key in groups:pairs[key+"_delta"]=pairs[key]-pairs[key+"_control"]
    pairs.to_csv(ROOT/"macromap_clone_matched_scores.tsv",sep="\t",index=False)
    measures=[*groups,*(name+tail for name in groups for tail in ["_control","_delta"])]
    donor=pairs.groupby(["Stimulus","Hours","Line"])[measures].mean().reset_index()
    donor.to_csv(ROOT/"macromap_donor_responses.tsv",sep="\t",index=False)
    ref=logcpm.loc[IFN15,pairs.SampleID_RunID].copy()
    ref.loc[:,:]=ref.to_numpy()-logcpm.loc[IFN15,pairs.SampleID_RunID_control].to_numpy()
    per_gene=pairs[["Stimulus","Hours","Line","Donor","SampleID_RunID"]].merge(ref.T.rename_axis("SampleID_RunID").reset_index(),on="SampleID_RunID",validate="one_to_one")
    per_gene=per_gene.groupby(["Stimulus","Hours","Line"])[IFN15].mean()
    per_gene.to_csv(ROOT/"macromap_gene_donor_changes.tsv",sep="\t")
    rng=np.random.default_rng(20261122)
    summary=[]
    for (stim,hour), d in donor.groupby(["Stimulus","Hours"]):
        z=d.NeutIFN15_delta.to_numpy(); boot=np.median(rng.choice(z,(10000,len(z)),replace=True),axis=1)
        med=np.median(z); bounds=np.quantile(boot,[.025,.975]);gene_block=per_gene.loc[(stim,hour)]
        row={"stim":stim,"hours":int(hour),"people":len(z),"matched_clones":int(((pairs.Stimulus==stim)&(pairs.Hours==hour)).sum()),
             "increased":int(np.sum(z>0)),"baseline_median":d.NeutIFN15_control.median(),"stimulated_median":d.NeutIFN15.median(),
             "median_delta":med,"q25":np.quantile(z,.25),"q75":np.quantile(z,.75),"min":z.min(),"max":z.max(),
             "median_ci025":bounds[0],"median_ci975":bounds[1],"median_alpha_delta":d.Alpha88_delta.median(),
             "median_g6_delta":d.IFNg6_delta.median(),"genes_with_positive_median":int((gene_block.median()>0).sum()),
             "delta_neut_vs_alpha_spearman":d.NeutIFN15_delta.corr(d.Alpha88_delta,method="spearman")}
        agrees=pairs.loc[pairs.Stimulus.eq(stim)&pairs.Hours.eq(hour)&pairs.original_stem_agrees_with_Line]
        reduced=agrees.groupby("Line").NeutIFN15_delta.mean()
        row["stem_concordant_people"]=len(reduced)
        row["stem_concordant_increased"]=int(reduced.gt(0).sum())
        row["stem_concordant_median_delta"]=reduced.median()
        summary.append(row)
    pd.DataFrame(summary).to_csv(ROOT/"macromap_summary.tsv",sep="\t",index=False)
    audit={"source_index":"https://zenodo.org/records/11563707","counts_url":COUNT_URL,"counts_md5":COUNT_MD5,
           "annotation_url":"https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt",
           "metadata_url":"https://raw.githubusercontent.com/andersonlab/macromap_eqtl/main/Data/covariates_macromap_fds.rds",
           "n_input_genes":n_genes,"all_published_samples":len(meta),"selected_samples":len(m),
           "selected_clones":int(m.Donor.nunique()),"selected_person_ids":int(m.Line.nunique()),
           "unpaired_stimulated_samples":len(missing),"coverage":coverage}
    (ROOT/"macromap_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf8")
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
