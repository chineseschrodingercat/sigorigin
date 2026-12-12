"""Reconstruct reference from the submitted version, use intact mixtures in all branches."""
from atlas import *
import sys
sys.path.insert(0,str(REPO/'tools/sigorigin'))
from sigorigin import ReferenceAtlas
atlas=ReferenceAtlas()
BPD=D/'matched_bp'; idir=BPD/'bp_inputs'
BULK=ROOT/'data/pan_literature_20261209/oa_sc_downloads/GSE176078_Wu_etal_2021_bulkRNAseq_raw_counts.txt.gz'
def loadbr():
    if not BULK.is_file():return pd.read_table(SOURCE/'validation/bp_inputs/BRCA24_mixture.tsv',index_col=0).T
    b=pd.read_table(BULK,index_col=0)
    if not b.index.is_unique:b=b.groupby(level=0).sum()
    return b
def prep():
    idir.mkdir(exist_ok=True,parents=True)
    data=read_atlas(False)
    rows=[]
    for tag,exc in [('CRC','CRC'),('NSCLC_Salcher','NSCLC'),('BRCA24','Breast')]:
        co='BRCA_Wu' if tag=='BRCA24' else tag
        genes,mm=data[co]
        if tag=='BRCA24':
            bulk=loadbr()
            pats=sorted(set(bulk.columns)&set(mm))
            common=pd.Index(sorted(set(bulk.index)&set(genes)&set(atlas.genes)))
            all_count=np.nan_to_num(bulk.loc[common,pats].to_numpy(float).T,nan=0.)
        else:
            pats=sorted(mm); common=pd.Index(sorted(set(genes)&set(atlas.genes)))
            all_count=np.stack([mm[p].sum(axis=0)[genes.get_indexer(common)] for p in pats]).astype(float)
        ix=atlas.genes.get_indexer(common)
        state=[]; ref=[]
        for ci,c in enumerate(atlas.cancers):
            if c==exc:continue
            for j,l in enumerate(LIN[:6]):
                if l=='Neutrophil' and c not in atlas.gran_cancers:continue
                v=np.nan_to_num(atlas.cancer_cpm[ci,j,ix],nan=0.)
                if v.sum()==0: continue
                ref.append(v*1e6/v.sum());state.append({'cell_state':c+'__'+l,'cell_type':l})
        ref=np.stack(ref);state=pd.DataFrame(state)
        keep=(ref.sum(0)>0)&((all_count.sum(0)>0)|common.isin(set(g for gl in members for g in gl)))
        g=common[keep];r=ref[:,keep]
        f=pd.DataFrame(r*1e6/r.sum(axis=1,keepdims=True),columns=g,index=state.cell_state.to_list())
        mix=pd.DataFrame(all_count[:,keep],columns=g,index=pats)
        for label,X in [('ref_gep',f),('mixture',mix),('ref_meta',state)]:
            nm=tag+'_'+label+'.tsv'
            X.to_csv(idir/nm,sep='\t',index=label!='ref_meta')
if __name__=='__main__':prep()
