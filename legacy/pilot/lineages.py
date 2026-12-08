"""Patient-paired exploratory cell-source audit, using the authors' annotations without reclustering."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
import re
import tarfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "sources"
IFN = "IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6".split()
NEU = "FCGR3B CSF3R CEACAM8".split()
GENES = IFN + NEU
OTHER = "tMoMacDC"
TARGET = "tNeutrophils"

def one_library(info):
    member, library, annotation = info
    with tarfile.open(SRC/"GSE127465_RAW.tar") as archive:
        compressed = archive.extractfile(member).read()
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as handle:
        raw_header = handle.readline().decode().strip().split("\t")
        rows_checked = 0
        counts_by_id = annotation.set_index("Barcode")["Total counts"]
        for line in handle:
            key, vals = line.rstrip().split(b"\t", 1)
            key = key.decode().strip('"')
            if key not in counts_by_id:
                continue
            raw_total = np.fromstring(vals.decode(),dtype=float, sep="\t").sum()
            if raw_total != counts_by_id.at[key]:
                raise ValueError(f"Depth mismatch at {library}/{key}: {raw_total} versus {counts_by_id.at[key]}")
            rows_checked += 1
            if rows_checked == 3:
                break
    data = pd.read_csv(io.BytesIO(compressed),compression="gzip",sep="\t",usecols=["barcode",*GENES])
    joined = annotation.merge(data, left_on="Barcode", right_on="barcode", how="left", validate="one_to_one")
    if joined[GENES].isna().any().any():
        raise ValueError("Annotated barcode unaccounted for in "+library)
    print(library,len(joined),flush=True)
    return joined, {"library":library,"annotated":len(joined),"raw_barcodes":len(data),
                    "raw_columns":len(raw_header),"raw_depth_rows_checked":rows_checked}

def score(table, genes):
    cpm=table[genes].div(table["Total counts"],axis=0)*1e6
    return np.log2(1+cpm).mean(axis=1)

def main():
    meta = pd.read_csv(next(SRC.glob("*metadata*")),sep="\t")
    tum = meta.loc[meta.Tissue.eq("tumor"),["Patient","Major cell type","Minor subset","Library","Barcode","Total counts"]].copy()
    assert not tum.duplicated(["Library","Barcode"]).any()
    with tarfile.open(SRC/"GSE127465_RAW.tar") as archive:
        names = archive.getnames()
    tasks=[]
    for library, group in tum.groupby("Library"):
        member, = [n for n in names if re.search(f"_human_{library}_raw_counts.tsv.gz$",n)]
        tasks.append((member,library,group))
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(one_library,tasks))
    combined=pd.concat([x[0] for x in outputs], ignore_index=True)
    assert len(combined)==len(tum)==40362
    label=["Patient","Major cell type"]
    agg=combined.groupby(label,sort=True)[["Total counts",*GENES]].sum()
    agg["cells"]=combined.groupby(label).size()
    agg["IFN15"]=score(agg,IFN)
    agg["lineage_control"]=score(agg,NEU)
    agg["IFN15_UMI"]=agg[IFN].sum(axis=1)
    agg["fraction_observed_IFN15_UMI"]=agg["IFN15_UMI"]/agg.groupby(level=0)["IFN15_UMI"].transform("sum")
    agg["cell_fraction"]=agg.cells/agg.groupby(level=0).cells.transform("sum")
    agg.to_csv(ROOT/"patient_lineages.tsv",sep="\t")
    # Follow-up diagnostic after the first lineage comparison; the published tN2
    # annotation itself used ISGs. Treat it as an internal descriptive label.
    subgroup=combined[combined["Major cell type"].eq(TARGET)].groupby(["Patient","Minor subset"])
    details=subgroup[["Total counts",*GENES]].sum()
    details["cells"]=subgroup.size()
    details["IFN15"]=score(details,IFN)
    details["IFN15_UMI"]=details[IFN].sum(axis=1)
    details.to_csv(ROOT/"neutrophil_subsets.tsv",sep="\t")
    all_counts=agg[["Total counts",*GENES]].groupby(level=0).sum()
    neu_counts=agg.xs(TARGET,level=1)[["Total counts",*GENES]]
    removal=pd.DataFrame({"all_cells_IFN15":score(all_counts,IFN),
                          "without_neutrophils_IFN15":score(all_counts-neu_counts,IFN),
                          "all_cells_identity_markers":score(all_counts,NEU),
                          "without_neutrophils_identity_markers":score(all_counts-neu_counts,NEU)})
    removal.to_csv(ROOT/"removal_diagnostic.tsv",sep="\t")
    pd.DataFrame(x[1] for x in outputs).to_csv(ROOT/"library_join_qc.tsv",sep="\t",index=False)
    key=agg.reset_index().pivot(index="Patient",columns="Major cell type")
    pair=pd.DataFrame(index=key.index)
    for col in ["cells","IFN15","lineage_control","fraction_observed_IFN15_UMI","cell_fraction"]:
        for name in [TARGET,OTHER,"tT cells"]:
            pair[f"{name}_{col}"]=key[col,name]
    pair["IFN15_neut_minus_mono_mac_dc"]=key["IFN15",TARGET]-key["IFN15",OTHER]
    pair["IFN15_neut_minus_T"]=key["IFN15",TARGET]-key["IFN15","tT cells"]
    pair["lineage_control_neut_minus_mono_mac_dc"]=key["lineage_control",TARGET]-key["lineage_control",OTHER]
    pair.to_csv(ROOT/"paired_patients.tsv",sep="\t")
    checks = {}
    for cutoff in (10,25,50):
        sel=pair[(key["cells",TARGET]>=cutoff)&(key["cells",OTHER]>=cutoff)]
        diff=sel.IFN15_neut_minus_mono_mac_dc
        checks[str(cutoff)]={"patients":list(sel.index),"n":len(sel),"neut_higher":int((diff>0).sum()),
                              "median_difference":float(diff.median()),"range":[float(diff.min()),float(diff.max())],
                              "lineage_control_neut_higher":int((sel.lineage_control_neut_minus_mono_mac_dc>0).sum())}
    report={"n_patients":int(tum.Patient.nunique()),"n_tumor_cells":len(tum),"n_neutrophils":int((tum['Major cell type']==TARGET).sum()),
            "n_libraries":len(tasks),"genes":IFN,"sensitivity":checks,
            "median_fraction_observed_IFN15_UMI_in_neutrophils":float(key["fraction_observed_IFN15_UMI",TARGET].median()),
            "median_neutrophil_cell_fraction":float(key["cell_fraction",TARGET].median()),
            "software":{"pandas":pd.__version__,"numpy":np.__version__}}
    (ROOT/"lineage_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
