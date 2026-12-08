"""Audit all captured panel counts in author-annotated 8-um tissue bins and cancer tissue IHC."""
from pathlib import Path
import gzip
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix
from fetch import RAW, PANEL, SAMPLES

RESULTS = RAW.parent / 'results'
RESULTS.mkdir(exist_ok=True)
XENIUM = ['MX1','ISG15','IFIT3','IFIT2']
EPITHELIAL = {'Tumor I','Tumor II','Tumor III','Tumor IV','Tumor V','Epithelial',
              'Enterocyte','Goblet','Neuroendocrine','Tuft'}
MYELOID = {'Macrophage','Proliferating Macrophages','cDC I','mRegDC','pDC','Mast'}

def read_counts(file):
    with h5py.File(file) as f:
        m = f['matrix']
        features = m['features/name'].asstr()[:]
        idx = [np.flatnonzero(features==g) for g in PANEL]
        assert all(len(v)==1 for v in idx), 'target missing or duplicated'
        gi = np.array([v[0] for v in idx])
        barcodes = m['barcodes'].asstr()[:]
        indptr = m['indptr'][:].astype('int64')
        counts = np.zeros((len(barcodes),len(PANEL)),dtype='int32')
        library = np.zeros(len(barcodes),dtype='int64')
        for start in range(0,len(barcodes),8192):
            stop = min(start+8192,len(barcodes))
            sl = slice(indptr[start],indptr[stop])
            sparse = csc_matrix((m['data'][sl],m['indices'][sl],indptr[start:stop+1]-indptr[start]),
                                shape=(len(features),stop-start))
            counts[start:stop] = sparse[gi,:].T.toarray()
            library[start:stop] = np.asarray(sparse.sum(axis=0)).ravel()
        assert (counts.sum(axis=0)>0).all() and np.all(counts.sum(axis=1)<=library)
    return barcodes,counts,library

def analyze(patient, gsm):
    barcodes,counts,library = read_counts(RAW/f'{gsm}_{patient}_filtered_feature_bc_matrix.h5')
    meta = pd.read_parquet(gzip.open(RAW/f'{gsm}_{patient}_Metadata.parquet.gz','rb'))
    assert meta.barcode.is_unique and pd.Index(barcodes).is_unique
    tissue = meta.loc[meta.tissue.astype(int).eq(1)].set_index('barcode')
    assert len(tissue.index.difference(barcodes)) == len(pd.Index(barcodes).difference(tissue.index)) == 0
    meta = tissue.loc[barcodes]
    classes = meta.DeconvolutionClass.fillna('unclassified').astype(str)
    singlet = classes.eq('singlet')
    label = meta.DeconvolutionLabel1.fillna('unclassified')
    epithelial = label.isin(EPITHELIAL)
    broad = np.select([~singlet,epithelial,label.eq('Neutrophil'),label.isin(MYELOID)],
                      [classes,'epithelial','neutrophil','other myeloid'], default='other singlets')
    broad = pd.Series(broad,index=meta.index)
    annotated = pd.DataFrame(counts,columns=PANEL,index=meta.index)
    annotated['panel15'] = counts.sum(axis=1)
    annotated['xenium4'] = annotated[XENIUM].sum(axis=1)
    annotated['other11'] = annotated.panel15 - annotated.xenium4
    annotated['library'] = library
    annotated['bins'] = 1
    assert annotated.panel15.sum()==annotated[PANEL].sum().sum()
    def aggregate(by):
        t = annotated.groupby(by,observed=True).sum().rename_axis('group').reset_index()
        t.insert(0,'patient',patient)
        return t
    detailed = aggregate(classes + ' / ' + label.where(singlet,'unsplit'))
    by_class = aggregate(broad)
    unsupervised_ep = meta.UnsupervisedL1.isin(['Tumor','Intestinal Epithelial'])
    denom = annotated.panel15.sum()
    conditions = {'epithelial singlet':singlet&epithelial,'neutrophil singlet':singlet&label.eq('Neutrophil'),
                  'all singlets':singlet,'non-singlet or unclassified':~singlet,
                  'epithelial unsupervised cluster':unsupervised_ep,
                  'epithelial by both annotations':unsupervised_ep&singlet&epithelial,
                  'tumor singlet':singlet&label.str.startswith('Tumor ')}
    metrics = []
    for name, condition in conditions.items():
        sub = annotated.loc[condition]
        metrics.append({'patient':patient,'category':name,'all_bins':len(meta),'category_bins':len(sub),
                        'all_panel_counts':denom,'counts':sub.panel15.sum(),
                        'share_panel15':sub.panel15.sum()/denom,
                        'share_xenium4':sub.xenium4.sum()/annotated.xenium4.sum(),
                        'share_other11':sub.other11.sum()/annotated.other11.sum(),
                        'share_library':sub.library.sum()/library.sum()})
    return detailed, by_class, pd.DataFrame(metrics)

def ihc():
    pathology=pd.read_csv(RAW/'cancer_data.tsv.zip',sep='\t')
    tissues=['colorectal cancer','urothelial cancer','renal cancer','lung cancer','melanoma']
    sub=pathology.loc[pathology['Gene name'].isin(PANEL)&pathology.Cancer.isin(tissues)].copy()
    sub['N']=sub[['High','Medium','Low','Not detected']].sum(axis=1)
    sub['Medium_or_high']=sub['Medium']+sub['High']
    grid=pd.MultiIndex.from_product([tissues,PANEL],names=['Cancer','Gene name'])
    sub=sub.set_index(['Cancer','Gene name']).reindex(grid).reset_index()
    sub['has_IHC_record']=sub.N.notna()
    sub.to_csv(RESULTS/'tissue_ihc.tsv',sep='\t',index=False)

if __name__ == '__main__':
    tables=[analyze(patient,gsm) for patient,gsm in SAMPLES.items()]
    for name,frames in zip(['visium_8um_counts_by_label','visium_8um_counts_by_group','visium_section_summary'],zip(*tables)):
        pd.concat(frames,ignore_index=True).to_csv(RESULTS/(name+'.tsv'),sep='\t',index=False)
    ihc()
