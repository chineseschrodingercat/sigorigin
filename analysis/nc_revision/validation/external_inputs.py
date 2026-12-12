"""Aggregate author-annotated single-cell UMI matrices, retaining all tumor cells and tracking unmatched keys."""
from pathlib import Path
import sys,time,gzip
import pandas as pd,numpy as np
import os,sys
REPO=Path(__file__).resolve().parents[3]
if 'SIGORIGIN_WORK' not in os.environ:raise RuntimeError('Run replay.py first, then set SIGORIGIN_WORK to its output directory.')
W=Path(os.environ['SIGORIGIN_WORK']).resolve()
ROOT=Path(os.environ.get('SIGORIGIN_PROJECT',W)).resolve()
D=W/'evidence'
O=W/'results'
Q=W/'qa'
SOURCE=W/'source'
S=SOURCE/'pan_literature_audit'
P=W/'packet'
sys.path.insert(0,str(REPO/'tools/sigorigin'))
LIN=['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
def metadata(tag):
    dr=D/tag
    if tag=='GSE149614':
        md=pd.read_csv(next(dr.glob('*metadata*gz')),sep='\t').set_index('Cell')
        filt=(md.site=='Tumor')
        mp={'T/NK':'T_NK','Hepatocyte':'epithelial','Myeloid':'myeloid','B':'B','Endothelial':'stroma','Fibroblast':'stroma'}
        info=md.assign(donor=md.patient,lin=md.celltype.map(mp),label=md.celltype)
        f=next(dr.glob('*count*gz'))
    elif tag=='GSE144735':
        md=pd.read_csv(next(dr.glob('*annot*gz')),sep='\t').set_index('Index')
        filt=(md.Class=='Tumor')
        mp={'Epithelial cells':'epithelial','Stromal cells':'stroma','Myeloids':'myeloid','T cells':'T_NK','B cells':'B','Mast cells':'other'}
        info=md.assign(donor=md.Patient,lin=md.Cell_type.map(mp),label=md.Cell_type)
        f=next(dr.glob('*UMI*gz'))
    elif tag=='GSE131907':
        md=pd.read_csv(next(dr.glob('*annot*gz')),sep='\t').set_index('Index')
        filt=(md.Sample_Origin=='tLung')
        mp={'Epithelial cells':'epithelial','Endothelial cells':'stroma','Fibroblasts':'stroma','Myeloid cells':'myeloid','T lymphocytes':'T_NK','NK cells':'T_NK','B lymphocytes':'B','MAST cells':'other','Oligodendrocytes':'other','Undetermined':'other'}
        info=md.assign(donor=md.Sample,lin=md.Cell_type.map(mp),label=md.Cell_type)
        f=next(dr.glob('*UMI*gz'))
    else:raise KeyError(tag)
    assert info.index.is_unique and info.loc[filt,'lin'].notna().all()
    assert info.loc[filt].groupby('donor')[('sample' if tag=='GSE149614' else 'Sample')].nunique().max()==1
    print(tag,'annot',len(md),'used',sum(filt),flush=True)
    return info.loc[filt],f
def build(tag):
    start=time.time()
    info,f=metadata(tag)
    donors=sorted(info.donor.unique())
    with gzip.open(f,'rb') as fh:
        hdr=fh.readline().decode().strip('\r\n').replace('"','').split('\t')
        if hdr[0] in ('Index','','Gene','gene','GeneSymbol'):hdr=hdr[1:]
        ix=pd.Index(hdr)
        assert ix.is_unique and info.index.isin(ix).all(),(hdr[:2],info[~info.index.isin(ix)].head(2))
        print(tag,len(hdr),len(donors),'donors',flush=True)
        info.groupby(['donor','lin','label']).size().rename('cells').reset_index().to_csv(O/f'{tag}_mapping.tsv',sep='\t',index=False)
        nu=len(donors)*7
        key=(7*info.donor.map(donors.index)+info.lin.map(LIN.index)).reindex(ix,fill_value=nu).to_numpy(dtype=np.intp)
        genes=[];values=[]
        for i,line in enumerate(fh):
            name,rest=line.split(b'\t',1)
            cnt=np.fromstring(rest,dtype=np.int32,sep='\t')
            if len(cnt)!=len(key) or cnt.min()<0:raise ValueError((name,len(cnt),len(key),rest[:80]))
            pooled=np.bincount(key,weights=cnt,minlength=nu+1)
            if i%1000==0:assert pooled.sum()==cnt.sum()
            genes.append(name.decode().strip('"'))
            values.append(pooled[:nu])
            if i%5000==0:print(tag,i,round(time.time()-start,1),flush=True)
    m=pd.DataFrame(values,index=genes).groupby(level=0,sort=False).sum()
    final=m.to_numpy().T.reshape(len(donors),7,-1).astype(np.int64)
    assert (final.sum((1,2))>0).all()
    np.savez_compressed(O/f'{tag}_umi.npz',mat=final,genes=m.index.to_numpy(dtype=str),donors=donors,lin=LIN)
    print(tag,'counts',final.shape,final.sum(),'collapsed',len(genes)-len(m),'sec',time.time()-start,flush=True)
if __name__=='__main__':
    for t in sys.argv[1:]:build(t)
