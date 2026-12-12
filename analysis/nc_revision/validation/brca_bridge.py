"""Paired patient bootstrap in 24 physically matched breast tumors. Scores fixed, no re-labelling."""
from common import *
from bp_inputs import loadbr
from external_inputs import LIN
import warnings
def spearman_matrix(x,y):
    # B x n donors x p signatures, finite inputs, per-column Spearman
    a=rankdata(x,axis=1);b=rankdata(y,axis=1)
    a-=np.mean(a,axis=1,keepdims=True);b-=np.mean(b,axis=1,keepdims=True)
    with np.errstate(all='ignore'):
        return np.sum(a*b,axis=1)/np.sqrt(np.sum(a*a,axis=1)*np.sum(b*b,axis=1))
def process():
    z=np.load(ROOT/'data/pan_literature_20261209/atlas_pseudobulks/BRCA_Wu.npz',allow_pickle=True)
    b=loadbr();ids=pd.Index(z['keys'][:,1]);ps=sorted(set(ids)&set(b.columns));genes=pd.Index(z['genes'])
    common=sorted(set(genes)&set(b.index))
    mat=z['counts'][ids.get_indexer(ps)][:,:,genes.get_indexer(common)]
    assert len(ps)==24 and not pd.Index(common).has_duplicates
    bulk=b.loc[common,ps].to_numpy().T
    rb=rankdata(bulk,axis=1)/len(common);rc=rankdata(mat,axis=2)/len(common)
    tot=mat.sum(2);frac=tot/tot.sum(1)[:,None]
    tr=tab('brca24_matched_bulk_vs_sc').set_index('signature')
    li=meta.query('named_parent!="epithelial"')
    rows=[];st=[]
    for s,v in li.iterrows():
        k=LIN.index(v.named_parent)
        g=pd.Index(common).get_indexer(members[s]);g=np.unique(g[g>=0])
        assert len(g)==tr.loc[s,'n_genes']
        bs=rb[:,g].mean(1);ci=rc[:,k,:][:,g].mean(1)
        pf=frac[:,k];ms=mat[:,:,g].sum(2);sh=ms[:,k]/np.maximum(ms.sum(1),1.)
        present=tot[:,k]>0
        ri=rho(bs[present],ci[present]) if sum(present)>=8 else np.nan
        rf=rho(bs,pf);rn=rho(bs[present],pf[present]) if sum(present)>=8 else np.nan
        act=np.array([np.median(sh),ri,rf])
        sub=tr.loc[s,['brca_sc_par_mol_share','rho_bulk_vs_parent_intrinsic','rho_bulk_vs_parent_frac']].to_numpy(dtype=float)
        np.testing.assert_allclose(act,sub,atol=1e-11,rtol=0,equal_nan=True,err_msg=s)
        rows.append(dict(signature=s,par=v.named_parent,group=v.design_type,total_genes=len(g),n_present=sum(present),med_share=act[0],published_rho_amount=rf,rho_amount=rn,rho_intrinsic=ri))
        st.append(np.stack([bs,ci,pf,sh,tot[:,k]],axis=1))
    des=pd.DataFrame(rows);m=np.stack(st,axis=1)
    save(des,'brca_bridge_list')
    psrows=[]
    for j,p in enumerate(ps):
        for jj,s in enumerate(des.signature):
            psrows.append(dict(patient=p,signature=s,bulk=m[j,jj,0],intrinsic=m[j,jj,1],fraction=m[j,jj,2],mol_share=m[j,jj,3],lineage_umi=m[j,jj,4]))
    save(pd.DataFrame(psrows),'brca_bridge_patient')
    print('replicated all',len(des),'published correlations',rho(des.med_share,des.published_rho_amount),rho(des.med_share,des.rho_intrinsic))
    print(des.groupby('par').n_present.agg(['min','max','size']))
    # Use identical donors within each signature. Resample patient IDs once per bootstrap for every list.
    # Use complete all-donor panels as a second, fully common-mask sensitivity.
    rng=np.random.default_rng(20261211); idx=rng.integers(0,24,size=(5000,24));out=[]
    for low in (1,500):
        k=m[:,:,4]>=low;ok=(k.sum(0)>=8)&des.par.ne('Neutrophil').to_numpy()
        for label,mask in [('non_neut',ok),('all_24',k.all(0)&ok)]:
            q=m[:,mask];defs=des[mask].copy()
            if len(defs)<3:continue
            print(low,label,'n',len(defs),flush=True)
            corr1=[];corr2=[];xms=[]
            for i,grp in defs.groupby('par'):
                gi=np.flatnonzero(defs.par==i)
                df=q[:,gi]
                good=df[:,0,4]>=low
                assert np.all((df[:,:,4]>=low)==good[:,None])
                out1=np.full((5001,len(gi)),np.nan);out2=out1.copy();out3=out1.copy()
                allidx=np.vstack([np.arange(24)[None,:],idx])
                sizes=good[allidx].sum(1)
                for n in np.unique(sizes):
                    if n<8:continue
                    u=np.where(sizes==n)[0]
                    for v in np.array_split(u,1+len(u)//250):
                        order=allidx[v];order=order[good[order]].reshape(len(v),n)
                        bb=df[order,:,0];ii=df[order,:,1];ff=df[order,:,2];sh=df[order,:,3]
                        out1[v]=spearman_matrix(bb,ff);out2[v]=spearman_matrix(bb,ii);out3[v]=np.median(sh,axis=1)
                corr1.append(out1);corr2.append(out2);xms.append(out3)
            cols=[np.column_stack(x) for x in [corr1,corr2,xms]]
            dh=np.isfinite(cols[0])&np.isfinite(cols[1])&np.isfinite(cols[2])
            for x in cols:x[~dh]=np.nan
            def crows(x,y):
                u=rankdata(x,axis=1,nan_policy='omit');v=rankdata(y,axis=1,nan_policy='omit')
                u-=np.nanmean(u,axis=1)[:,None];v-=np.nanmean(v,axis=1)[:,None]
                return np.nansum(u*v,axis=1)/np.sqrt(np.nansum(u*u,axis=1)*np.nansum(v*v,axis=1))
            amt=crows(cols[0],cols[2]);intr=crows(cols[1],cols[2])
            for metric,val in [('amount',amt),('intrinsic',intr),('difference',amt-intr)]:
                lo,hi=np.nanpercentile(val[1:],[2.5,97.5])
                out.append(dict(set=label,minimum_umi=low,n_lists=len(defs),n_effective=dh[0].sum(),measure=metric,rho=val[0],boot_lo=lo,boot_hi=hi,n_boot=np.isfinite(val[1:]).sum()))
    save(pd.DataFrame(out),'brca_bridge_uncertainty');print(pd.DataFrame(out).round(4).to_string(index=False))
if __name__=='__main__':process()
