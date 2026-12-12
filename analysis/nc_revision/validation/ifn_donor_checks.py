"""Audit contribution concentration in annotated strata of previously analyzed public libraries."""
from hiris import *
from scipy.stats import rankdata
def rates(h):
    t=pd.read_table(O/'HIRIS_design.tsv');t=t[t.matched]
    pp=pd.read_table(O/'pair_rules.tsv');rr=[];alo=[];c0=[];comp=[]
    for x in t.itertuples():
        with h5py.File(F/x.Name) as ff:
            lib=ff['matrix'];lab=lib['observations']['celltype.l1'].asstr()[:]
            g=lib['features']['name'].asstr()[:];uni,imap=np.unique(g,return_inverse=True)
            X=csc_matrix((lib['data'][:],lib['indices'][:].astype('int32'),lib['indptr'][:].astype('int32')),shape=tuple(lib['shape'][:])).astype(np.int64)
            a=np.asarray(X.sum(axis=0)).ravel()
            assert a.min()>0
            # Collapse duplicate symbols before quantification.
            remap=csc_matrix((np.ones(len(g),dtype=np.int64),(imap,np.arange(len(g)))),shape=(len(uni),len(g)))
            A=(remap@X).tocsc()
            assert (np.asarray(A.sum(0)).ravel()==a).all()
            gates={x.gate:np.isin(lab,GATES[x.gate])}
            if x.gate=='Tcell':gates.update({'CD4':lab=='CD4 T','CD8':lab=='CD8 T'})
            elif x.gate=='Monocyte':assert GATES[x.gate]==['Mono']
            pair=7 if x.gate=='Monocyte' else 6
            gl=pp[pp.pair==pair].set_index('method').genes.str.split(';').to_dict()
            gl={'within':gl['within'],'cross':gl['cross'],'NeutIFN15':members['NeutIFN-15']}
            for gname,labs in gates.items():
                assert labs.sum()>20
                n=labs.sum();tot=a[labs]
                orig=A[:,labs].tocsr()
                allg=np.asarray(orig.sum(1)).ravel()
                ranks=rankdata(allg)/len(allg)
                cpm=np.log2(1+1e6*allg/tot.sum())
                for name,genes in gl.items():
                    ij=np.isin(uni,genes)
                    data=orig[ij,:].toarray()
                    vals=data.sum(0);hits=(data>0).sum(0)
                    keep=np.argsort(vals/tot,kind='stable')[:int(n*.95)]
                    v=np.asarray(orig.tocsc()[:,keep].sum(1)).ravel()
                    row=dict(donor=x.donor,sample=x.sample,gate=gname,treatment=x.treatment,n=int(n),panel=name,coverage=ij.sum())
                    rr.append(dict(**row,rank=ranks[ij].mean(),log=cpm[ij].mean(),detected_median=np.median(hits),UMI_fraction_median=np.median(vals/tot),frac_ge3=np.mean(hits>=3),trim_rank=rankdata(v)[ij].mean()/len(v),trim_log=np.log2(1+1e6*v[ij]/v.sum()).mean(),removed=n-len(keep)))
                    for idx in np.where(ij)[0]:
                        alo.append(dict(**row,gene=uni[idx],value=ranks[idx],leave_out=(ranks[ij].sum()-ranks[idx])/(ij.sum()-1)))
                    if gname==x.gate:
                        cur=h[(h.selection=='core_sum')&(h.gate==gname)&(h.donor==x.donor)&(h['list']==name)&(h.method=='rank')]
                        assert len(cur)==1
                        old=cur.iloc[0]['ctrl' if x.treatment=='none' else 'stim']
                        assert abs(old-ranks[ij].mean())<1e-12
        print(x.sample,x.gate,x.treatment,flush=True)
    return pd.DataFrame(rr),pd.DataFrame(alo)
def run():
    h=pd.read_table(O/'HIRIS_by_donor.tsv')
    r,oo=rates(h);save(r,'HIRIS_label_rates');save(oo,'HIRIS_loo_primary')
    ky=['gate','donor','panel']
    def delta(q,keys,nums):
        a=q[q.treatment.eq('none')].set_index(keys)[nums].sort_index()
        b=q[q.treatment.eq('IFNb')].set_index(keys)[nums].sort_index()
        assert a.index.equals(b.index) and a.index.is_unique
        return b-a,a,b
    endpoints=['rank','log','detected_median','UMI_fraction_median','frac_ge3','trim_rank','trim_log']
    dx,pre,post=delta(r,ky,endpoints);save(dx.reset_index(),'HIRIS_labels_paired')
    ag=[]
    for (gate,name),q in dx.reset_index().groupby(['gate','panel']):
        for m in endpoints:
            a=pre.xs((gate,name),level=['gate','panel'])[m];b=post.xs((gate,name),level=['gate','panel'])[m]
            ag.append(dict(gate=gate,panel=name,measure=m,control_median=a.median(),exposure_median=b.median(),**stats(q[m].to_numpy())))
    for gate,q in dx.reset_index().groupby('gate'):
        for m in endpoints:
            v=q.pivot(index='donor',columns='panel',values=m)
            ag.append(dict(gate=gate,panel='cross_minus_within',measure=m,control_median=np.nan,exposure_median=np.nan,**stats(v.cross-v.within)))
    d=pd.DataFrame(ag);save(d,'HIRIS_label_summary')
    gene,_,_=delta(oo,ky+['gene'],['value','leave_out'])
    rows=[]
    for gate,q in gene.reset_index().groupby('gate'):
        vals={l:x.pivot(index='donor',columns='gene',values='leave_out').sort_index() for l,x in q.groupby('panel')}
        for name,u in vals.items():
            raw=q[q.panel==name].pivot(index='donor',columns='gene',values='value')
            rows.append(dict(gate=gate,list=name,n=len(raw),genes=raw.shape[1],positive_median=raw.median().gt(0).sum(),genes_positive_in_every_donor=raw.gt(0).all().sum(),min_del=float(u.min().min()),max_del=float(u.max().max()),all_up=bool(u.gt(0).all().all())))
        # All combinations of one omitted gene per panel.
        contrast=vals['cross'].to_numpy()[:,:,None]-vals['within'].to_numpy()[:,None,:]
        rows.append(dict(gate=gate,list='cross_minus_within',n=len(contrast),genes=contrast.shape[1]*contrast.shape[2],min_del=float(contrast.min()),max_del=float(contrast.max()),all_up=bool((contrast>0).all())))
    out=pd.DataFrame(rows);save(out,'HIRIS_LOO_summary')
    print(d[(d.measure.isin(['rank','frac_ge3','trim_rank']))&(d.panel.isin(['cross_minus_within','NeutIFN15']))][['gate','panel','measure','control_median','exposure_median','n_positive','n_negative','median']].round(4).to_string(index=False))
    print(out.round(4).to_string(index=False))
if __name__=='__main__':run()
