"""Reconcile a processed baseline/exposure panel with an explicitly labelled reanalysis of that cohort."""
from ifn_response import *
from scipy.optimize import linear_sum_assignment
import hashlib
def run():
    folder=D/'EMTAB5919'
    info=json.loads((folder/'reannotation_repo.json').read_bytes())
    for row in info['tree']:
        if row['path'].split('/')[-1] in ('homo_vs_mus_countData_Hagai.txt','homo_vs_mus_tpmData_Hagai.txt','small_metaData_Hagai_homo_vs_mus.txt'):
            b=(folder/row['path'].split('/')[-1]).read_bytes()
            assert row['sha']==hashlib.sha1(b'blob '+str(len(b)).encode()+bytes(1)+b).hexdigest()
    mg=pd.read_table(folder/'small_metaData_Hagai_homo_vs_mus.txt')
    mg=mg[(mg.species=='Homo_sapiens')&mg.treatment.isin(['IFNB','UNST'])].copy().set_index('run_accession')
    assert (mg.index==mg['run_accession.1']).all() and len(mg)==12 and mg.index.is_unique
    d=pd.DataFrame(dict(condition=mg.treatment.map({'IFNB':'stim','UNST':'ctrl'}),donor=mg.individual.astype(str),group='Fibroblast'))
    print(d.groupby('condition').donor.nunique())
    count=pd.read_table(folder/'homo_vs_mus_countData_Hagai.txt',index_col=0).loc[:,d.index]
    tpm=pd.read_table(folder/'homo_vs_mus_tpmData_Hagai.txt',index_col=0).loc[:,d.index]
    V=pd.read_csv(folder/'human_IFNB_unst.txt',sep=r'\s+',index_col=0)
    assert V.shape[1]==12
    sdrf=pd.read_table(folder/'E-MTAB-5919.sdrf.txt')
    eligible=sdrf[sdrf['Derived Array Data File'].eq('human_IFNB_unst.txt')]
    assert len(eligible)==24 and eligible['Source Name'].nunique()==12 and eligible['Characteristics[individual]'].nunique()==6
    assert (eligible.groupby('Characteristics[individual]')['Comment[stimulus]'].nunique()==2).all()
    ann=pd.read_table(ROOT/'data/original_inputs/phase4/clinical/sources/HGNC_complete.tsv',usecols=['symbol','status','ensembl_gene_id'])
    ann=ann[(ann.status=='Approved')&ann.ensembl_gene_id.notna()];ann=ann[~ann.ensembl_gene_id.duplicated(False)].set_index('ensembl_gene_id').symbol
    allpanels=set.union(*[set(g) for g in members])
    allpanels.update(a for r in PAIRS.itertuples() for s in [r.within_genes,r.cross_genes,r.ref_state_top100] for a in s.split(';'))
    def mapped(v):
        v=v.groupby(level=0).sum()
        assert v.notna().all().all()
        return v.rename(index=ann.to_dict()).groupby(level=0).sum()
    u,v,t=map(mapped,[V,count,tpm])
    print('genes',len(u),len(v),len(t))
    common=u.index.intersection(v.index).intersection(ann.values).difference(list(allpanels))
    b1=u.loc[common];b2=v.loc[common]
    keep=(b1.median(axis=1)>1)&(b2.median(axis=1)>1)
    b1,b2=[np.log2(1+q[keep]) for q in [b1,b2]]
    b1,b2=[q.sub(q.mean(axis=1),axis=0) for q in [b1,b2]]
    s=np.corrcoef(b1.T,b2.T)[:12,12:]
    ij=s.argmax(axis=1);ji=s.argmax(axis=0)
    maxv=s[np.arange(12),ij];second=np.sort(s,axis=1)[:,-2]
    mp=pd.DataFrame(dict(original=u.columns,nearest=v.columns[ij],r=maxv,runner=second,reciprocal=ji[ij]==np.arange(12),used_genes=len(b1)))
    save(mp,'EMTAB5919_crosswalk')
    save(pd.DataFrame(s,index=u.columns,columns=v.columns).reset_index(),'EMTAB5919_correlation')
    print(mp.to_string(index=False))
    data={'2025_count':v, '2025_TPM':t}
    if mp.reciprocal.all() and min(maxv)>.75 and min(maxv-second)>.05:
        data['2018_count']=u.rename(columns=dict(zip(mp.original,mp.nearest))).loc[:,d.index]
    sm=[];pt=[];gene=[]
    for f,e in data.items():
        z,p=score_exp(e,d,'E-MTAB-5919_'+f)
        sm.append(z);pt.append(p)
        for nm,ls in defined(8).items():
            gene.append(dict(file=f,list=nm,measured=len(e.index.intersection(ls)),unmatched=';'.join(sorted(set(ls)-set(e.index)))))
    z=pd.concat(sm);save(z,'EMTAB5919_paired_summary');save(pd.concat(pt),'EMTAB5919_paired');save(pd.DataFrame(gene),'EMTAB5919_coverage')
    print(z[['tag','method','genes_within','genes_cross','endpoint','n','n_positive','n_negative','median','boot_lo','boot_hi']].round(4).to_string(index=False))
if __name__=='__main__':run()
