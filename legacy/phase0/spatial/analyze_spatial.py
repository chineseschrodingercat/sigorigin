"""Prespecified per-person lineage contrasts in two publicly deposited Xenium cohorts."""
from pathlib import Path
import gzip
import io
import json
import sys
import time

import h5py
from matplotlib.path import Path as Polygon
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from scipy.io import mmread
from scipy.spatial import cKDTree
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / "lanes" / "metastasis"
RAW = HERE / "raw"
OUT = HERE / "results"
NMARK = ["CSF3R", "FCGR3B", "CEACAM8", "CXCR1", "CXCR2", "ELANE", "MPO"]
TMARK = ["CD3D", "CD3E", "TRAT1", "LCK", "CD2"]
MMARK = ["CSF1R", "CD163", "C1QB", "MARCO", "CD68"]
EMARK = ["EPCAM", "CDX2", "SOX9", "KRT19", "KRT8", "KRT18"]
PANEL = {"CRC": ["MX1", "ISG15", "IFIT3", "IFIT2"],
         "NSCLC": ["IFIT1", "MX1", "IFIT3", "RSAD2", "GBP1", "IFIT2", "IRF7", "APOL6"]}
COMMON = ["MX1", "IFIT3", "IFIT2"]
ALL_MARKERS = sorted(set(NMARK + TMARK + MMARK + EMARK + PANEL["CRC"] + PANEL["NSCLC"]))
RUNS = pd.read_csv(PREV / "Marteau_xenium_patients_by_region.tsv", sep="\t")
CROSS = pd.read_csv(PREV / "Marteau_sc_spatial_count_joint.tsv", sep="\t")


def read_small(path):
    folder = path.parent if path.suffix == ".h5" else path.parent.parent
    meta = next(p for p in folder.iterdir() if p.name.endswith(("cells.parquet", "cells.parquet.gz")))
    if meta.suffix == ".gz":
        with gzip.open(meta, "rb") as f:
            cell = pd.read_parquet(io.BytesIO(f.read()))
    else:
        cell = pd.read_parquet(meta)
    if path.suffix == ".h5":
        with h5py.File(path) as h:
            g = h["matrix"]
            ids = g["barcodes"].asstr()[()]
            names = g["features/name"].asstr()[()]
            types = g["features/feature_type"].asstr()[()]
            shape = tuple(g["shape"][()])
            mat = csc_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape).T
    else:
        ids = pd.read_csv(path.parent/"barcodes.tsv.gz",header=None)[0].to_numpy()
        features = pd.read_csv(path.parent/"features.tsv.gz",header=None,sep="\t")
        names,types = features[1].to_numpy(),features[2].to_numpy()
        mat = mmread(path).T.tocsr()
    cell = cell.set_index("cell_id", verify_integrity=True)
    if len(cell) != len(ids) or not pd.Index(ids).isin(cell.index).all():
        raise ValueError(f"Cells and annotation keys differ at {path}")
    cell = cell.loc[ids].copy()
    features = np.flatnonzero(types == "Gene Expression")
    total = np.asarray(mat[:, features].sum(axis=1)).ravel().astype(np.int32)
    if not np.array_equal(cell.transcript_counts.to_numpy(), total):
        raise ValueError(f"Gene expression sum and transcript_counts disagree at {path}")
    found = {name: i for i, name in enumerate(names) if types[i] == "Gene Expression"}
    take = [v for v in ALL_MARKERS if v in found]
    counts = mat[:, [found[v] for v in take]].toarray().astype(np.int32)
    for col in ALL_MARKERS:
        cell[col] = counts[:,take.index(col)] if col in take else 0
    cell["depth"] = total
    return cell, take


def tissue_splits(path, cells, cohort):
    if cohort == "NSCLC":
        name = path.parent.name
        yield name, name, "c", 1, cells
        return
    region = path.parent.name if path.suffix == ".h5" else path.parent.parent.name
    rows = RUNS[RUNS.region.eq(region)].copy()
    if rows.empty:
        raise ValueError("Unmapped region " + region)
    if region.startswith("run2"):
        assert len(rows) == 1
        a = rows.iloc[0]
        yield a.sample_id, a.patient, a.tissue, int(a.run), cells
        return
    points = cells[["x_centroid", "y_centroid"]].to_numpy()
    polygons = pd.read_csv(PREV / f"Marteau_{region}_coordinates.csv", skiprows=2)
    inside_any = np.zeros(len(cells), dtype=bool)
    for a in rows.itertuples():
        xy = polygons.loc[polygons.Selection.eq(a.sample_id), ["X","Y"]].to_numpy()
        mask = Polygon(xy).contains_points(points)
        if (inside_any & mask).any():
            raise ValueError(f"Spatial sample polygons overlap at {region}")
        inside_any |= mask
        yield a.sample_id, a.patient, a.tissue, int(a.run), cells[mask]


def gate(df, cohort):
    pos = df[ALL_MARKERS].to_numpy() > 0
    def n(markers):
        return pos[:, [ALL_MARKERS.index(g) for g in markers]].sum(axis=1)
    neu = n(["CEACAM8","CXCR1","CXCR2"]) >= 2 if cohort == "CRC" else (
        (n(NMARK)>=2) & (n(["CSF3R","FCGR3B","CEACAM8"])>=1))
    mono = (n(MMARK[:4])>=1) & (n(MMARK)>=2)
    tcell = (n(TMARK[:2])>=1) & (n(TMARK)>=2)
    mixed = neu.astype(int)+mono.astype(int)+tcell.astype(int) > 1
    epithelial_mixed = (n(["EPCAM"]) >= 1) & (n(EMARK)>=2)
    labels = np.select([mixed,neu,mono,tcell],["Mixed","N","M","T"],default="Other")
    return labels, epithelial_mixed


def score(counts, depth):
    if depth <= 0:
        return np.nan
    return float(np.mean(np.log2(1.0+1e6*counts/depth)))


def depth_matched(ix1, ix2, targets, depth):
    bins = np.array([5,10,20,40,80,160])
    b1 = np.digitize(depth[ix1]-targets[ix1].sum(axis=1), bins)
    b2 = np.digitize(depth[ix2]-targets[ix2].sum(axis=1), bins)
    cnts = np.zeros((2, targets.shape[1]))
    dsum = np.zeros(2)
    effective = 0
    for b in set(b1) & set(b2):
        ga, gb = ix1[b1==b], ix2[b2==b]
        w = min(len(ga),len(gb))
        effective += w
        for j, subset in enumerate([ga,gb]):
            cnts[j] += w * targets[subset].mean(axis=0)
            dsum[j] += w * depth[subset].mean()
    return effective, score(cnts[0],dsum[0])-score(cnts[1],dsum[1])


def local_pairs(xy, ia, ib):
    if len(ia)==0 or len(ib)==0:
        return ia[:0],ib[:0],np.empty(0)
    dd, pos = cKDTree(xy[ib]).query(xy[ia],k=1,distance_upper_bound=50)
    valid = np.isfinite(dd)
    return ia[valid],np.unique(ib[pos[valid]]),dd[valid]


def crc_annotations():
    author = pd.read_csv(RAW/"CRC"/"processed"/"xenium_explorer_annotations.csv",dtype={"group":"category"})
    assert author.cell_id.is_unique
    # The published label file has bare barcodes. A few raw barcodes occur in
    # more than one scan, so a unique published assignment alone is insufficient.
    scan_ids = pd.concat((pd.read_parquet(f, columns=["cell_id"]).cell_id for f in
                          (RAW/"CRC").rglob("cells.parquet")), ignore_index=True)
    dup = scan_ids[scan_ids.duplicated(keep=False)].unique()
    anno = author.set_index("cell_id").group
    return anno[~anno.index.isin(dup)]


def analyze_sample(df, info, cohort):
    labels, epi = gate(df, cohort)
    depth = df.depth.to_numpy()
    xy = df[["x_centroid","y_centroid"]].to_numpy()
    finite = np.isfinite(xy).all(axis=1)
    area = df.cell_area.to_numpy()
    nucleus = df.nucleus_area.to_numpy()
    sizeok = (nucleus>0) & (area>0) & (area<=4*nucleus)
    seg_method = df.get("segmentation_method", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    boundary = np.asarray(["interior" in v.lower() or "boundary" in v.lower() for v in seg_method])
    targets = df[PANEL[cohort]].to_numpy(dtype=np.float64)
    valid = finite & (depth>=5)
    totals = []
    cross_labels = []
    counts = []
    delta = []
    for label in ["N","M","T","Mixed","Other","All"]:
        mask = np.ones(len(df),dtype=bool) if label=="All" else labels==label
        keep = mask & valid
        cnt = targets[keep].sum(axis=0)
        totals.append(dict(**info,lineage=label,cells_all=int(mask.sum()),cells_depth5=int(keep.sum()),
                           cells_depth20=int((keep&(depth>=20)).sum()),depth_sum=int(depth[keep].sum()),
                           depth_median=float(np.median(depth[keep])) if keep.any() else np.nan,
                           area_qc_cells=int((keep&sizeok).sum()),stain_seg_cells=int((keep&boundary).sum()),
                           any_ifn_cells=int((targets[keep].sum(axis=1)>0).sum()),
                           target_transcripts=int(cnt.sum()),score=score(cnt,depth[keep].sum())))
        for i,name in enumerate(PANEL[cohort]):
            counts.append(dict(**info,lineage=label,gene=name,cells=int(keep.sum()),
                               positive=int((targets[keep,i]>0).sum()),molecules=int(cnt[i])))
    if "author" in df:
        cross = pd.DataFrame({"marker_rule":labels[valid], "author":df.author.to_numpy()[valid]})
        vals = cross.groupby(["marker_rule","author"], observed=True,dropna=False).size()
        cross_labels = [dict(**info,marker_rule=k1,author=k2,cells=int(v))
                        for (k1,k2),v in vals.items()]
    conditions = {"primary": valid,"depth20":valid&(depth>=20),"area":valid&sizeok,
                  "epithelial_excluded":valid&~epi}
    if boundary.any():
        conditions["stain_segmentation"] = valid&boundary
    if "author" in df:
        conditions["author_annotations"] = valid
    all_idx = np.flatnonzero(valid)
    ns = np.flatnonzero(valid&(labels=="N"))
    n50 = cKDTree(xy[all_idx]).query_ball_point(xy[ns],r=50,return_length=True)-1 if len(ns) else []
    totals[0]["median_cells_in_50um"] = float(np.median(n50)) if len(ns) else np.nan
    for sensitivity,good in conditions.items():
        if sensitivity == "author_annotations":
            lab = df.author.map({"Neutrophil":"N","Macrophage":"M","T cell":"T"}).to_numpy()
        else:
            lab = labels
        neut = np.flatnonzero(good & (lab=="N"))
        for other in ["M","T"]:
            ctl = np.flatnonzero(good & (lab==other))
            a,b,distance = local_pairs(xy,neut,ctl)
            for pname, cols in (("cohort",range(targets.shape[1])),("shared3",[PANEL[cohort].index(g) for g in COMMON])):
                vals = targets[:,cols]
                sn = score(vals[a].sum(axis=0),depth[a].sum())
                so = score(vals[b].sum(axis=0),depth[b].sum())
                n_eff=0; adjusted=np.nan
                if len(a)>0 and sensitivity=="primary":
                    n_eff,adjusted = depth_matched(a,b,vals,depth)
                delta.append(dict(**info,sensitivity=sensitivity,panel=pname,other=other,
                                  neut_total=len(neut),other_total=len(ctl),neut_local=len(a),other_unique=len(b),
                                  median_distance_um=float(np.median(distance)) if len(distance) else np.nan,
                                  score_neut=sn,score_other=so,delta=sn-so,
                                  depth_match_effective_cells=n_eff,depth_matched_delta=adjusted))
    return totals,counts,delta,cross_labels


def main():
    OUT.mkdir(exist_ok=True)
    lineage=[]; probes=[]; contrasts=[]; coverage=[]; annotated=[]
    author = crc_annotations()
    for cohort in ["CRC","NSCLC"]:
        files = sorted(list((RAW/cohort).rglob("*cell_feature_matrix.h5")) + list((RAW/cohort).rglob("matrix.mtx.gz")))
        expected=19 if cohort=="CRC" else 6
        assert len(files)==expected,(cohort,len(files))
        for path in files:
            cells, genes = read_small(path)
            if cohort=="CRC":
                cells["author"] = author.reindex(cells.index).to_numpy()
            for name,patient,tissue,run,d in tissue_splits(path,cells,cohort):
                info=dict(cohort=cohort,patient=patient,tissue=tissue,sample=name,run=run)
                a,b,c,h=analyze_sample(d,info,cohort)
                lineage.extend(a);probes.extend(b);contrasts.extend(c);annotated.extend(h)
                coverage.append(dict(**info,n_raw=len(d),marker_genes_present=",".join(genes)))
            print(cohort,path.parent.name,len(cells),flush=True)
            del cells
    for rows,filename in [(lineage,"lineages"),(probes,"probes"),(contrasts,"local_contrasts"),
                          (coverage,"sample_coverage"),(annotated,"CRC_annotation_concordance")]:
        pd.DataFrame(rows).to_csv(OUT/(filename+".tsv"),sep="\t",index=False)
    first = pd.DataFrame(coverage).sort_values(["cohort","patient","tissue","run"]).drop_duplicates(["cohort","patient","tissue"])
    core = first.loc[first.tissue.eq("c"), ["cohort","patient","sample"]]
    matched = set(CROSS.loc[CROSS.tumor_blood_min25.eq(True),"spatial_patient_id"])
    pt = core.merge(pd.DataFrame(contrasts),on=["cohort","patient","sample"],validate="one_to_many")
    pt["same_patient_BD_QC25"] = pt.cohort.eq("CRC") & pt.patient.isin(matched)
    pt.to_csv(OUT/"patient_core_contrasts.tsv",sep="\t",index=False)
    summaries=[]
    for (cohort,sens,panel,other), g in pt.groupby(["cohort","sensitivity","panel","other"]):
        for target,gp in [("all",g),("same_BD_QC25",g[g.same_patient_BD_QC25])]:
            if target=="same_BD_QC25" and cohort!="CRC":
                continue
            for cutoff in (10,25,50):
                k=gp[(gp.neut_local>=cutoff)&(gp.other_unique>=cutoff)]
                for field in (["delta","depth_matched_delta"] if sens=="primary" else ["delta"]):
                    if field=="depth_matched_delta":
                        k=k[k.depth_match_effective_cells>=cutoff]
                    v=k[field].dropna().to_numpy()
                    nonzero=v[v!=0]
                    summaries.append(dict(cohort=cohort,group=target,sensitivity=sens,panel=panel,other=other,
                        minimum_cells=cutoff,estimate=field,n=len(v),positive=int((v>0).sum()),negative=int((v<0).sum()),
                        median=np.median(v) if len(v) else np.nan,
                        minimum=v.min() if len(v) else np.nan,maximum=v.max() if len(v) else np.nan,
                        sign_test_two_sided=(binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue if len(nonzero) else np.nan)))
    pd.DataFrame(summaries).to_csv(OUT/"patient_summary.tsv",sep="\t",index=False)
    print("Saved",len(coverage),"samples",len(core),"unique tumor cores")


if __name__=="__main__":
    main()
