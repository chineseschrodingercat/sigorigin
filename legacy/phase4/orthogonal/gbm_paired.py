"""Patient-level predeclared GBM comparisons using three public assays."""
from pathlib import Path
import gzip, io, math, re, tarfile
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, binomtest

B=Path(__file__).resolve().parent
S,O=B/'sources',B/'results'
IFN='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
IFN4='MX1 ISG15 IFIT3 IFIT2'.split()
GAMMA='CXCL9 CXCL10 IDO1 STAT1 HLA-DRA IFNG'.split()
ANCHORS='CEACAM8 FCGR3B MPO ELANE PTPRC CD74 HLA-DRA PTPRC'.split()

def summarize(d,group):
    rows=[]
    for names,g in d.groupby(group):
        if not isinstance(names,tuple):names=(names,)
        v=g.delta_log2.dropna(); k=int((v>0).sum()); n=int((v!=0).sum())
        rows.append(dict(**dict(zip(group,names)),eligible=len(v),positive=k,negative=int((v<0).sum()),
                         median_log2=v.median(),p_sign=binomtest(k,n).pvalue if n else np.nan))
    return pd.DataFrame(rows)

def protein():
    e=pd.read_excel(S/'41467_2025_67367_MOESM3_ESM.xlsx','mini_bulk_iBAQ')
    direct=pd.read_csv(S/'20241206_144402_gbm_minibulk_full_fasta_19.4_Report.tsv',sep='\t')
    sd=pd.read_csv(S/'gbm_mini_bulk.sdrf.tsv',sep='\t').set_index('comment[data file]')
    columns=[x for x in e if x.startswith('ibaq.')]
    assert len(columns)==30
    # Recover acquisition identities by measured, IFN-independent protein fingerprints.
    # Within-protein centering removes any protein-specific iBAQ scaling.
    e0=e.drop_duplicates('Genes',keep=False).set_index('Genes')
    raw=direct.drop_duplicates('PG.Genes',keep=False).set_index('PG.Genes')
    raw_cols=[x for x in raw if x.endswith('.raw.PG.IBAQ')]
    common=e0.index.intersection(raw.index).difference(IFN).dropna()
    a=np.log2(e0.loc[common,columns].apply(pd.to_numeric,errors='coerce').where(lambda v:v>0))
    b=np.log2(raw.loc[common,raw_cols].apply(pd.to_numeric,errors='coerce').where(lambda v:v>0))
    a=a.subtract(a.median(axis=1),axis=0);b=b.subtract(b.median(axis=1),axis=0)
    a=a.loc[:,a.count()>=1000]
    partitions=[common,common[::2],common[1::2]]
    scores=[]
    for part in partitions:
        mat=np.empty((a.shape[1],b.shape[1]))
        aa,bb=a.loc[part],b.loc[part]
        for j,k in enumerate(aa):
            for l,m in enumerate(bb):
                ok=aa[k].notna()&bb[m].notna()
                mat[j,l]=spearmanr(aa.loc[ok,k],bb.loc[ok,m]).statistic
        scores.append(mat)
    score=scores[0]
    ix,jx=linear_sum_assignment(-score)
    mapped={};links=[]
    for i,j in zip(ix,jx):
        lab=a.columns[i];rawcol=b.columns[j]
        f=re.search(r'\] (.+\.raw)\.PG\.IBAQ$',rawcol)[1]
        links.append(dict(author=lab,raw_file=f,sdrf_source=sd.loc[f,'source name'],rho=score[i,j],next_best=np.max(np.delete(score[i],j)),
                          mutual_best=score[:,j].argmax()==i,independent_halves_agree=all(v[i].argmax()==j for v in scores[1:])))
        mapped[rawcol]=lab
    links=pd.DataFrame(links)
    links.to_csv(O/'edinburgh_sdrf_verified.tsv',sep='\t',index=False)
    assert len(links)==29 and (links.rho>links.next_best).all() and links.mutual_best.all() and links.independent_halves_agree.all()
    pat=links[~links.author.str.contains('control')].copy()
    assert pat.sdrf_source.notna().all()
    pat['ordinal']=pat.author.str.extract(r'\.(\d+)$')[0]
    assert pat.groupby('ordinal').sdrf_source.nunique().eq(1).all() and pat.groupby('sdrf_source').author.count().eq(4).all()
    allpanels=[]
    quantity_cols=[c.replace('.raw.PG.IBAQ','.raw.PG.Quantity') for c in raw_cols]
    quantity_names={q:mapped[c] for c,q in zip(raw_cols,quantity_cols)}
    for mode,source,idx,src_cols,aliases in [('author_riBAQ',e,'Genes',columns,{x:x for x in columns}),('PRIDE_IBAQ',direct,'PG.Genes',raw_cols,mapped),('PRIDE_intensity',direct,'PG.Genes',quantity_cols,quantity_names)]:
        nums=source[src_cols].apply(pd.to_numeric,errors='coerce').where(lambda z:z>0)
        full=nums.div(nums.sum(axis=0),axis=1).rename(columns=aliases)
        ident={}
        for gene in IFN+ANCHORS:
            rows=source.index[source[idx].fillna('').apply(lambda g:set(str(g).split(';'))=={gene})]
            if len(rows):
                rid=sorted(rows,key=lambda k:(-full.loc[k].count(),k))[0]
                ident[gene]=full.loc[rid]
        matrix=pd.DataFrame(ident).T
        matrix.index.name='gene'
        matrix.to_csv(O/f'edinburgh_{mode}_relative.tsv',sep='\t')
        primary=[col for col in matrix if col.startswith(('ibaq.GBM.neut.','ibaq.blood.NDN.CD10+'))]
        avail=[g for g in IFN if g in matrix.index and matrix.loc[g,primary].notna().any()]
        shared=[g for g in avail if matrix.loc[g,primary].notna().all()]
        for patient in range(1,7):
            tan=f'ibaq.GBM.neut.{patient}'
            for gate in ['NDN.CD10+','LDN.CD10+','LDN.CD10-']:
                pb=f'ibaq.blood.{gate}.{patient}'
                lfc=np.log2(matrix[tan]/matrix[pb])
                sets={'IFN_available':(avail,max(1,math.ceil(len(avail)/2))),'all_12_samples_observed':(shared,1),'CRC4':(IFN4,2)}
                for g in avail+list(dict.fromkeys(ANCHORS)):sets[g]=([g],1)
                for group,(gs,threshold) in sets.items():
                    v=lfc.reindex(gs).dropna()
                    allpanels.append(dict(assay=mode,patient=patient,sdrf_patient=pat.loc[pat.ordinal==str(patient),'sdrf_source'].iloc[0],
                                            comparison='TAN_vs_'+gate,endpoint=group,n_target=len(gs),n_common=len(v),
                                            genes=','.join(v.index),delta_log2=v.mean() if len(v)>=threshold else np.nan))
    out=pd.DataFrame(allpanels)
    out.to_csv(O/'edinburgh_each_patient.tsv',sep='\t',index=False)
    summarize(out,['assay','comparison','endpoint']).to_csv(O/'edinburgh_summary.tsv',sep='\t',index=False)
    print('verified raw/author independently matched',links.rho.min(),links.rho.max())

def nanostring():
    info=pd.read_excel(S/'UCSF_mmc2.xlsx',header=2)
    assert set(info[info.iloc[:,4].astype(str).str.contains('Myeloid Nanostring',case=False)].iloc[:,0])=={5,6,7}
    d=pd.read_excel(S/'UCSF_mmc3.xlsx',header=3).set_index('Probe Name')
    rows=[]
    for rep in (1,2,3):
        b=d[f'Patient {rep}\nPBNs'];t=d[f'Patient {rep}\nTANs']
        l=np.log2(t.where(t>0)/b.where(b>0))
        for score,gs in {'IFN15':IFN,'CRC4':IFN4,'IFNG6':GAMMA,**{g:[g] for g in set(IFN+GAMMA+ANCHORS)}}.items():
            available=[g for g in gs if g in d.index];v=l.reindex(available).dropna()
            rows.append(dict(pair_id=rep,score=score,available=','.join(available),n_common=len(v),delta_log2=v.mean() if len(v) and len(v)>=math.ceil(len(available)/2) else np.nan))
    rr=pd.DataFrame(rows);rr.to_csv(O/'ucsf_nanostring_patient.tsv',sep='\t',index=False)
    summarize(rr,['score']).to_csv(O/'ucsf_nanostring_summary.tsv',sep='\t',index=False)
    cols=[c for c in d if c.startswith('Patient')]
    d.loc[d.index.isin(set(IFN+GAMMA+ANCHORS)),cols].to_csv(O/'ucsf_nanostring_normalized.tsv',sep='\t')

def single_patient():
    pt=pd.read_excel(S/'UCSF_mmc2.xlsx',header=2)
    assert set(pt[pt.iloc[:,4].astype(str).str.contains('TAN/PBN scRNA-seq',case=False)].iloc[:,0])=={12}
    outputs=[]
    with tarfile.open(S/'GSE271618_RAW.tar') as t:
        for side,gsm in [('PBN','GSM8380727'),('TAN','GSM8380728')]:
            def fetch(ending):
                fits=[n for n in t.getnames() if gsm in n and n.endswith(ending)]
                assert len(fits)==1
                return gzip.GzipFile(fileobj=t.extractfile(fits[0]))
            ge=pd.read_csv(fetch('_features.tsv.gz'),sep='\t',header=None)[1].astype(str)
            a=mmread(fetch('_matrix.mtx.gz')).tocsc()
            assert (a.data>0).all()
            total=np.asarray(a.sum(axis=0)).ravel()
            nf=np.diff(a.indptr)
            mito=np.divide(np.asarray(a[ge.str.startswith('MT-').to_numpy()].sum(axis=0)).ravel(),total,out=np.zeros(len(total)),where=total>0)
            qc=(nf>=200)&(mito<=.2)
            # Conservative exact QC only. Authors' final cluster-removal barcodes were not provided.
            for name,mask in [('all_forced_barcodes',np.ones(len(total),dtype=bool)),('author_numeric_QC',qc)]:
                den=int(total[mask].sum());counts=np.asarray(a[:,mask].sum(axis=1)).ravel()
                vals=pd.Series(counts,index=ge).groupby(level=0).sum()
                for score,gs in {'IFN15':IFN,'CRC4':IFN4,'IFNG6':GAMMA,**{g:[g] for g in set(IFN+GAMMA+ANCHORS)}}.items():
                    v=vals.reindex(gs).dropna()
                    outputs.append(dict(patient=12,side=side,selection=name,score=score,genes=','.join(v.index),cells=int(mask.sum()),total_umi=den,
                                        program_UMI=int(v.sum()),program_per_million=1e6*v.sum()/den,
                                        mean_log2_cpm=np.log2(1+1e6*v/den).mean()))
    q=pd.DataFrame(outputs);q.to_csv(O/'ucsf_single_patient_counts.tsv',sep='\t',index=False)
    w=q.pivot(index=['selection','score'],columns='side',values='mean_log2_cpm')
    w['delta_TAN_minus_PBN']=w.TAN-w.PBN
    w.to_csv(O/'ucsf_single_patient_results.tsv',sep='\t')

if __name__=='__main__':
    protein();nanostring();single_patient()
