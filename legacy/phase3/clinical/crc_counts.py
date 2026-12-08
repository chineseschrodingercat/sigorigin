"""Aggregate the original 1.31-billion-entry matrix without materializing cells × genes."""
import gzip
import json
from pathlib import Path

from numba import njit
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
SRC=HERE/'sources'
OUT=HERE/'results'
GROUPS=['Neutrophil','Other_myeloid','T','B','ILC','Epi','Stromal']


@njit(nogil=True,cache=True)
def consume(records, columns, counts, total_umis):
    value=0; field=0; gene=0; cell=0; rows=0
    for byte in records:
        if byte>=48 and byte<=57:
            value=value*10+(byte-48)
        elif byte==32:
            if field==0: gene=value-1
            else: cell=value-1
            value=0;field+=1
        elif byte==10:
            if field!=2 or value<1 or cell<0 or gene<0 or cell>=len(columns) or gene>=counts.shape[1]:
                raise ValueError('Malformed Matrix Market row')
            dst=columns[cell];total_umis[cell]+=value
            if dst>=0:counts[dst,gene]+=value
            value=0;field=0;rows+=1
        elif byte!=13:raise ValueError('Invalid byte')
    return rows


def main():
    m=pd.read_csv(SRC/'GSE236581_CRC-ICB_metadata.txt.gz',sep=' ',index_col=0)
    barcodes=pd.read_csv(SRC/'GSE236581_barcodes.tsv.gz',sep='\t',header=None)[0]
    feat=pd.read_csv(SRC/'GSE236581_features.tsv.gz',sep='\t',header=None,keep_default_na=False)
    assert barcodes.is_unique and m.index.is_unique and set(barcodes)==set(m.index)
    m=m.loc[barcodes].copy(); m.index.name='barcode'
    assert feat[1].is_unique and feat[2].eq('Gene Expression').all()
    selected=m.Tissue.eq('Tumor')&m.Treatment.eq('I')
    patients=sorted(m.loc[selected,'Patient'].unique());assert len(patients)==22
    clinical_samples=pd.read_excel(SRC/'GSE236581_CancerCell_mmc2.xlsx',sheet_name=1,header=1)
    valid_sources=clinical_samples.query('`Treatment Stage`=="Pre" and `Biopsy Site`=="Tumor"')
    assert set(valid_sources['Patient ID'])==set(patients) and valid_sources['Patient ID'].is_unique
    for patient,group in m[selected].groupby('Patient'):
        sample=valid_sources.loc[valid_sources['Patient ID'].eq(patient),'Sample ID'].item()
        assert group.Ident.nunique()==1 and group.Ident.iloc[0].replace('CRC','P',1)==sample
    label=m.MajorCellType.replace({'Mye':'Other_myeloid'}).where(m.SubCellType.ne('c53_Neu_CXCR2'),'Neutrophil')
    assert set(label.unique())==set(GROUPS)
    columns=np.full(len(m),-1,dtype=np.int16)
    columns[selected]=(pd.Categorical(m.loc[selected,'Patient'],categories=patients).codes.astype(np.int16)*len(GROUPS)+pd.Categorical(label[selected],categories=GROUPS).codes)
    counts=np.zeros((len(patients)*len(GROUPS),len(feat)),dtype=np.int64)
    total_umis=np.zeros(len(m),dtype=np.int64)
    # A compressed read + full-line tail ends on a newline, so parsing is memory bounded.
    steps=0;rows=0
    with gzip.open(SRC/'GSE236581_counts.mtx.gz','rb') as f:
        assert f.readline().strip()==b'%%MatrixMarket matrix coordinate integer general'
        dims=list(map(int,f.readline().split()));assert dims==[len(feat),len(m),1310816895]
        while True:
            buf=f.read(24*1024*1024)
            if not buf:break
            if not buf.endswith(b'\n'):buf+=f.readline()
            rows+=consume(np.frombuffer(buf,dtype=np.uint8),columns,counts,total_umis)
            steps+=1
            if steps%90==0:print('matrix entries',rows,'/',dims[2],flush=True)
    assert rows==dims[2]
    assert int(counts.sum())==int(total_umis[selected].sum())
    per_group=np.bincount(columns[selected],minlength=len(patients)*len(GROUPS)).reshape(len(patients),len(GROUPS))
    counts=counts.reshape(len(patients),len(GROUPS),len(feat))
    np.savez_compressed(OUT/'CRC_baseline_lineage_counts.npz',counts=counts,patients=np.array(patients),
                        groups=np.array(GROUPS),symbols=feat[1].to_numpy(str),cells=per_group)
    declared=m.nCount_RNA.to_numpy();errs=declared-total_umis
    audit={'matrix_genes':dims[0],'matrix_barcodes':dims[1],'matrix_nonzero_entries':rows,
           'exact_barcode_matches':len(m),'baseline_tumor_barcodes':int(selected.sum()),
           'baseline_unique_patients':len(patients),'scRNA_to_S1_patient_and_baseline_timepoint_exact':len(patients),
           'author_UMI_totals_equal_matrix_all':int(np.count_nonzero(errs==0)),
           'author_UMI_totals_equal_matrix_baseline':int(np.count_nonzero(errs[selected]==0)),
           'max_abs_author_minus_matrix_UMI':int(np.max(np.abs(errs))),
           'spearman_cell_UMI_author_vs_matrix':float(pd.Series(declared).corr(pd.Series(total_umis),method='spearman')),
           'total_UMI_all':int(total_umis.sum()),'total_UMI_baseline_tumors':int(counts.sum())}
    (OUT/'CRC_matrix_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(audit,flush=True)


if __name__=='__main__':main()
