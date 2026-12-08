"""Aggregate untransformed counts in author-labelled cells from preserved whole blood."""
from pathlib import Path
import gzip
import json
import re
import tarfile

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
genes = 'IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
ref = pd.read_csv(root/'human_reference_target_gene_ids.csv').set_index('gene').loc[genes]
cell_file = root/'Combes_raw_targets_by_cell.csv.gz'

if not cell_file.exists():
    cells = pd.read_csv(root/'GSE163668_author_cells.tsv',sep='\t',low_memory=False)
    assert cells.index.is_unique
    meta = cells[['LIBRARY','SAMPLE.by.SNPs','coarse_annotations','nCount_RNA']].copy()
    meta.columns = ['library','sample','lineage','author_nUMI']
    meta.index.name = 'author_cell'
    meta['barcode'] = meta.index.str[:16]
    assert not meta.duplicated(['library','barcode']).any()
    audit = []
    with tarfile.open(root/'GSE163668_RAW.tar','r:') as arch:
        headers = {f.split('_',1)[1][:-len('_matrix.mtx.gz')]:f[:-len('_matrix.mtx.gz')]
                   for f in arch.getnames() if f.endswith('_matrix.mtx.gz')}
        assert set(headers) == set(meta.library)
        def table(filename):
            with gzip.GzipFile(fileobj=arch.extractfile(filename)) as z:
                return pd.read_csv(z,sep='\t',header=None)
        for i,(lib,prefix) in enumerate(sorted(headers.items())):
            sub = meta.loc[meta.library.eq(lib)]
            feat = table(prefix+'_features.tsv.gz')
            raw_bars = table(prefix+'_barcodes.tsv.gz')[0].str[:16]
            assert raw_bars.is_unique
            cols = pd.Index(raw_bars).get_indexer(sub.barcode)
            assert min(cols)>=0
            isgene = feat[2].eq('Gene Expression') if 2 in feat else pd.Series(True,index=feat.index)
            pos = []
            for gene in genes:
                available = feat.index[isgene & feat[0].eq(ref.loc[gene,'ensembl'])]
                assert len(available)==1 and feat.loc[available[0],1]==gene,(lib,gene)
                pos.append(available[0])
            with gzip.GzipFile(fileobj=arch.extractfile(prefix+'_matrix.mtx.gz')) as z:
                with threadpool_limits(limits=2):
                    raw = mmread(z).tocsc()
            assert raw.shape==(len(feat),len(raw_bars))
            in_study = raw[:,cols]
            del raw
            totals = np.asarray(in_study[isgene.values,:].sum(axis=0)).ravel()
            target = in_study[pos,:].toarray().T
            assert np.issubdtype(target.dtype,np.integer) and (target>=0).all()
            meta.loc[sub.index,'raw_gene_umi'] = totals
            meta.loc[sub.index,genes] = target
            matched = totals==sub.author_nUMI.values
            audit.append(dict(library=lib,gsm=prefix.split('_')[0],n_capture_barcodes=len(raw_bars),
                              n_cell_barcodes_matched=len(cols),n_available_features=len(feat),
                              n_gene_features=int(isgene.sum()),raw_umi_matches_author=int(matched.sum()),
                              median_ratio_raw_to_author_nUMI=np.median(totals/sub.author_nUMI)))
            print(i+1,len(headers),lib,len(sub),int(matched.sum()),flush=True)
    pd.DataFrame(audit).to_csv(root/'Combes_38_library_QC.tsv',sep='\t',index=False)
    meta['IFN15'] = meta[genes].sum(axis=1)
    ints = ['author_nUMI','raw_gene_umi','IFN15']+genes
    assert not meta[ints].isna().any().any()
    meta[ints] = meta[ints].astype(np.int64)
    meta.to_csv(cell_file)

cells = pd.read_csv(cell_file)
clin = pd.read_csv(root/'Combes_COMET_10X_CLINICAL_SCORES_PAPER.csv').rename(columns={
        'Master_record_ID':'patient','SAMPLE.by.SNPs':'sample','covid_status':'group',
        'Neutrophil count (ANC)':'anc','White blood cell count':'wbc'})
assert clin.patient.is_unique and clin['sample'].is_unique and set(clin['sample'])==set(cells['sample'])
lineage = cells.groupby(['sample','lineage'],as_index=False).agg(cells=('author_cell','size'),
             raw_gene_UMI=('raw_gene_umi','sum'),IFN15=('IFN15','sum'),
             **{g:(g,'sum') for g in genes})
lineage = lineage.merge(clin[['sample','patient','group']],on='sample',validate='m:1')
lineage.to_csv(root/'Combes_donor_lineages.tsv',sep='\t',index=False)
patients = clin[['patient','sample','group','anc','wbc']].set_index('sample').copy()
for col in ['cells','raw_gene_UMI','IFN15']:
    w = lineage.pivot(index='sample',columns='lineage',values=col).fillna(0)
    patients['total_'+col] = w.sum(axis=1)
    patients['neut_'+col] = w.neuts
    patients['mono_dc_'+col] = w.monodc
    patients['neut_frac_'+col] = w.neuts/w.sum(axis=1)
    leuk = w.drop(columns=['RBC','platelets'])
    patients['neut_frac_leuk_'+col] = w.neuts/leuk.sum(axis=1)
    if col == 'IFN15':
        patients['largest_IFN15_lineage'] = w.idxmax(axis=1)
patients['cbc_neut_fraction'] = patients.anc/patients.wbc
assert patients.cbc_neut_fraction.dropna().between(0,1).all()
patients.to_csv(root/'Combes_donor_summary.tsv',sep='\t')
rng = np.random.default_rng(20261122)
results = []
for cut in [10,25,50]:
    for group,sub in [('all',patients)]+list(patients.groupby('group')):
        d=sub.loc[(sub.neut_cells>=cut)&(sub.mono_dc_cells>=cut)]
        if d.empty: continue
        frac=d.neut_frac_IFN15.to_numpy()
        ix=rng.integers(0,len(d),(10000,len(d)))
        ci=np.quantile(np.median(frac[ix],axis=1),[.025,.975])
        q=d.dropna(subset=['cbc_neut_fraction'])
        def rho(x,y): return float(spearmanr(x,y).statistic) if len(x)>=4 else None
        def med(x): return float(np.median(x)) if len(x) else None
        results.append(dict(cut=cut,group=group,n=len(d),neu_IFN_median=float(np.median(frac)),
                            neu_IFN_q25=float(np.quantile(frac,.25)),neu_IFN_q75=float(np.quantile(frac,.75)),
                            neu_IFN_median_boot_L=ci[0],neu_IFN_median_boot_U=ci[1],
                            neu_IFN_majority=int((frac>.5).sum()),neu_IFN_plurality=int(d.largest_IFN15_lineage.eq('neuts').sum()),
                            neu_UMI_median=d.neut_frac_raw_gene_UMI.median(),neu_cells_median=d.neut_frac_cells.median(),
                            n_CBC=len(q),cbc_neut_fraction_median=med(q.cbc_neut_fraction),
                            capture_neut_frac_WBC_matched_median=med(q.neut_frac_leuk_cells),
                            capture_minus_cbc_matched_median=med(q.neut_frac_leuk_cells-q.cbc_neut_fraction),
                            rho_CBC_vs_neut_frac_captured_WBC=rho(q.cbc_neut_fraction,q.neut_frac_leuk_cells),
                            rho_neut_cell_fraction_vs_neut_IFN_fraction=rho(d.neut_frac_cells,d.neut_frac_IFN15)))
result = pd.DataFrame(results)
result.to_csv(root/'Combes_donor_group_results.tsv',sep='\t',index=False)
print(result[result.cut==25].to_string(index=False),flush=True)
