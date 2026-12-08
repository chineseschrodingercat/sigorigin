"""Replicate and decompose the blood-to-tumor change in captured neutrophil IFN source."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import tarfile

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import binomtest, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
from lineages import IFN, NEU, SRC, one_library

PANEL4 = ["MX1", "ISG15", "IFIT3", "IFIT2"]
PANELS = {"IFN15": IFN, "spatial4": PANEL4, "other11": [g for g in IFN if g not in PANEL4], "identity": NEU}
VALUES = ["total_umi", *NEU, *IFN]


def read_lung():
    metadata = pd.read_csv(SRC / "GSE127465_human_cell_metadata_54773x25.tsv.gz", sep="\t")
    b = metadata.loc[metadata.Tissue.eq("blood"), ["Patient","Major cell type","Library","Barcode","Total counts"]]
    assert not b.duplicated(["Library","Barcode"]).any()
    with tarfile.open(SRC / "GSE127465_RAW.tar") as archive:
        names = archive.getnames()
    tasks = []
    for library, group in b.groupby("Library"):
        member, = [n for n in names if re.search(f"_human_{library}_raw_counts.tsv.gz$", n)]
        tasks.append((member, library, group))
    with ThreadPoolExecutor(max_workers=4) as pool:
        libraries = list(pool.map(one_library, tasks))
    raw = pd.concat([d for d, _ in libraries], ignore_index=True)
    assert len(raw) == len(b) == 14411
    pd.DataFrame(q for _, q in libraries).to_csv(HERE / "nsclc_blood_join_qc.tsv", sep="\t", index=False)
    groups = raw.groupby(["Patient","Major cell type"], observed=True, dropna=False)
    blood = groups[["Total counts", *NEU, *IFN]].sum().assign(cells=groups.size()).reset_index()
    tumor = pd.read_csv(ROOT / "pilot/patient_lineages.tsv", sep="\t")
    cols = ["Patient","Major cell type","Total counts",*NEU,*IFN,"cells"]
    out = pd.concat([blood[cols].assign(tissue="blood"), tumor[cols].assign(tissue="tumor")], ignore_index=True)
    out = out.rename(columns={"Patient":"patient","Major cell type":"original_lineage","Total counts":"total_umi"})
    labels = out.original_lineage.fillna("Unassigned")
    out["lineage"] = labels.replace({"bNeutrophils":"Neutrophil","tNeutrophils":"Neutrophil",
          "tMoMacDC":"Other myeloid","tpDC":"Other myeloid","bMonocytes":"Other myeloid","bpDC":"Other myeloid",
          "bT cells":"T lineage","tT cells":"T lineage","bNK cells":"NK cell","tNK cells":"NK cell",
          "bB cells":"B lineage","tB cells":"B lineage","bPlasma cells":"B lineage","tPlasma cells":"B lineage"})
    out.loc[labels.str.fullmatch(r"Patient\d+-specific"),"lineage"] = "Patient-specific"
    return out.assign(cohort="NSCLC")


def read_crc():
    file = ROOT / "phase0/single_cell/patient_tissue_lineage.tsv"
    d = pd.read_csv(file, sep="\t").rename(columns={"patient_id":"patient","sample_type":"tissue","lineage":"original_lineage"})
    labels = d.original_lineage
    d["lineage"] = labels.replace({"MMD":"Other myeloid","T cell CD4":"T lineage","T cell CD8":"T lineage",
        "Treg":"T lineage","gamma-delta":"T lineage","B cell":"B lineage","GC B cell":"B lineage",
        "Plasma IgA":"B lineage","Plasma IgG":"B lineage"})
    return d[["patient","tissue","lineage","original_lineage","cells",*VALUES]].assign(cohort="CRC")


def expression(counts, total):
    return np.log2(1 + 1e6 * np.asarray(counts,dtype=float) / float(total)).mean()


def sample_outputs(lineages):
    sample, sources = [], []
    for (cohort, patient, tissue), seq in lineages.groupby(["cohort","patient","tissue"],sort=True):
        by = seq.groupby("lineage")[["cells",*VALUES]].sum()
        if not {"Neutrophil","Other myeloid"} <= set(by.index):
            continue
        total = by.sum()
        neut = by.loc["Neutrophil"]
        other = by.loc["Other myeloid"]
        record = dict(cohort=cohort,patient=patient,tissue=tissue,all_cells=int(total.cells),
                      neut_cells=int(neut.cells),mmd_cells=int(other.cells),neut_cell_fraction=neut.cells/total.cells,
                      neut_umi_fraction=neut.total_umi/total.total_umi,all_umi=int(total.total_umi),neut_umi=int(neut.total_umi),
                      neut_other_per_cell_umi_ratio=(neut.total_umi/neut.cells)/((total.total_umi-neut.total_umi)/(total.cells-neut.cells)))
        for name, genes in PANELS.items():
            mass = total[genes].sum()
            n = neut[genes].sum()
            record[f"{name}_neut_umi_fraction"] = n/mass if mass else np.nan
            record[f"{name}_neut_vs_other_density"] = (n/neut.total_umi)/((mass-n)/(total.total_umi-neut.total_umi)) if n>0 and mass>n else np.nan
            record[f"{name}_whole_score"] = expression(total[genes],total.total_umi)
            record[f"{name}_neut_score"] = expression(neut[genes],neut.total_umi)
            record[f"{name}_removed_score"] = expression((total-neut)[genes],total.total_umi-neut.total_umi)
            for lineage, row in by.iterrows():
                sources.append(dict(cohort=cohort,patient=patient,tissue=tissue,lineage=lineage,panel=name,
                                    panel_umi=int(row[genes].sum()),panel_umi_share=row[genes].sum()/mass if mass else np.nan,
                                    all_umi_share=row.total_umi/total.total_umi))
        sample.append(record)
    return pd.DataFrame(sample),pd.DataFrame(sources)


def rho(x, y):
    return float(spearmanr(x,y).statistic) if len(x)>=3 and x.nunique()>1 and y.nunique()>1 else None


def summarize(data, seed=20261121):
    x=np.asarray(data.dropna(),dtype=float)
    if len(x)==0:
        return None
    rng=np.random.default_rng(seed)
    resamples=np.median(rng.choice(x,(20000,len(x)),replace=True),axis=1)
    different=x[x!=0]
    return {"n":len(x),"median":float(np.median(x)),"positive":int((x>0).sum()),"negative":int((x<0).sum()),
            "range":[float(x.min()),float(x.max())],"median_95_bootstrap":np.quantile(resamples,[.025,.975]).tolist(),
            "sign_test_two_sided":float(binomtest(int((different>0).sum()),len(different)).pvalue) if len(different)>=3 else None}


def paired_summary(samples, lineages):
    with_pairs=samples[samples.tissue.isin(["blood","tumor"])].set_index(["cohort","patient","tissue"]).unstack()
    a=with_pairs[("neut_umi_fraction","blood")]
    b=with_pairs[("neut_umi_fraction","tumor")]
    fa=with_pairs[("IFN15_neut_umi_fraction","blood")]
    fb=with_pairs[("IFN15_neut_umi_fraction","tumor")]
    r_b=np.log(with_pairs[("IFN15_neut_vs_other_density","blood")])
    r_t=np.log(with_pairs[("IFN15_neut_vs_other_density","tumor")])
    alpha_average=(logit(a)+logit(b))/2
    paired=pd.DataFrame(index=with_pairs.index)
    paired["blood_IFN15_share"]=fa
    paired["tumor_IFN15_share"]=fb
    paired["IFN15_share_blood_minus_tumor"]=fa-fb
    paired["IFN15_share_blood_minus_tumor_equal_RNA_fraction"]=expit(alpha_average+r_b)-expit(alpha_average+r_t)
    paired["log2_panel_odds_blood_minus_tumor"]=(logit(fa)-logit(fb))/np.log(2)
    paired["log2_neut_RNA_odds_contribution"]=(logit(a)-logit(b))/np.log(2)
    pts=with_pairs["neut_cell_fraction"]
    paired["log2_neut_cell_odds_contribution"]=(logit(pts.blood)-logit(pts.tumor))/np.log(2)
    umi_ratio=with_pairs["neut_other_per_cell_umi_ratio"]
    paired["log2_UMI_per_cell_contribution"]=np.log2(umi_ratio.blood/umi_ratio.tumor)
    paired["log2_density_contribution"]=(r_b-r_t)/np.log(2)
    for tissue in ["blood","tumor"]:
        for key in ["neut_cells","mmd_cells","neut_cell_fraction","neut_umi_fraction","IFN15_neut_score","IFN15_whole_score",
                    "IFN15_removed_score","spatial4_neut_umi_fraction","other11_neut_umi_fraction","identity_neut_umi_fraction"]:
            paired[f"{tissue}_{key}"]=with_pairs[(key,tissue)]
    observed=paired.dropna(subset="log2_panel_odds_blood_minus_tumor")
    assert np.allclose(observed.log2_panel_odds_blood_minus_tumor,
                       observed.log2_neut_RNA_odds_contribution+observed.log2_density_contribution,atol=1e-9)
    assert np.allclose(observed.log2_neut_RNA_odds_contribution,
                       observed.log2_neut_cell_odds_contribution+observed.log2_UMI_per_cell_contribution,atol=1e-9)
    for (cohort,patient), related in lineages.groupby(["cohort","patient"]):
        if {"blood","tumor"} - set(related.tissue):
            continue
        only=related.set_index("tissue")
        blood=only.loc[["blood"]].query("lineage=='Neutrophil'")[VALUES].sum()
        t_neut=only.loc[["tumor"]].query("lineage=='Neutrophil'")[VALUES].sum()
        t_all=only.loc[["tumor"],VALUES].sum()
        expected=t_all[IFN]-t_neut[IFN]+blood[IFN]/blood.total_umi*t_neut.total_umi
        paired.loc[(cohort,patient),"tumor_whole_score_blood_neut_profile"]=expression(expected,t_all.total_umi)
    report={}
    for cohort,frame in paired.groupby(level="cohort"):
        only=frame.reset_index(level=0,drop=True)
        report[cohort]={}
        for cutoff in (10,25,50):
            keep=only[only[["blood_neut_cells","tumor_neut_cells","blood_mmd_cells","tumor_mmd_cells"]].min(axis=1,skipna=False)>=cutoff]
            if keep.empty:
                report[cohort][str(cutoff)]={"n":0}
                continue
            x=keep
            report[cohort][str(cutoff)]={"n":len(x),"patients":list(x.index),
                "median_blood_IFN15_share":float(x.blood_IFN15_share.median()),
                "median_tumor_IFN15_share":float(x.tumor_IFN15_share.median()),
                "panel_share_difference":summarize(x.IFN15_share_blood_minus_tumor),
                "panel_share_difference_equal_RNA_fraction":summarize(x.IFN15_share_blood_minus_tumor_equal_RNA_fraction),
                "log2_panel_odds_difference":summarize(x.log2_panel_odds_blood_minus_tumor),
                "log2_RNA_fraction_contribution":summarize(x.log2_neut_RNA_odds_contribution),
                "log2_cell_fraction_contribution":summarize(x.log2_neut_cell_odds_contribution),
                "log2_UMI_per_cell_contribution":summarize(x.log2_UMI_per_cell_contribution),
                "log2_relative_density_contribution":summarize(x.log2_density_contribution),
                "median_spatial4_share_blood":float(x.blood_spatial4_neut_umi_fraction.median()),
                "median_spatial4_share_tumor":float(x.tumor_spatial4_neut_umi_fraction.median()),
                "median_other11_share_blood":float(x.blood_other11_neut_umi_fraction.median()),
                "median_other11_share_tumor":float(x.tumor_other11_neut_umi_fraction.median()),
                "blood_vs_tumor_neut_score_rho":rho(x.blood_IFN15_neut_score,x.tumor_IFN15_neut_score),
                "tumor_whole_vs_neut_score_rho":rho(x.tumor_IFN15_whole_score,x.tumor_IFN15_neut_score),
                "tumor_whole_vs_no_neut_rho":rho(x.tumor_IFN15_whole_score,x.tumor_IFN15_removed_score),
                "tumor_whole_vs_with_blood_neut_rho":rho(x.tumor_IFN15_whole_score,x.tumor_whole_score_blood_neut_profile)}
    paired.to_csv(HERE/"paired_patients.tsv",sep="\t")
    return report


if __name__=="__main__":
    lineages=pd.concat([read_lung(),read_crc()],ignore_index=True)
    lineages.to_csv(HERE/"lineage_counts.tsv",sep="\t",index=False)
    samples,sources=sample_outputs(lineages)
    samples.to_csv(HERE/"sample_sources.tsv",sep="\t",index=False)
    sources.to_csv(HERE/"lineage_share.tsv",sep="\t",index=False)
    output=paired_summary(samples,lineages)
    (HERE/"summary.json").write_text(json.dumps(output,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({name:value["25"] for name,value in output.items()},indent=2))
