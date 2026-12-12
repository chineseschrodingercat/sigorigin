"""Follow-up 08. Read raw sparse counts and compare fixed lists with deposited cell-state labels."""
from common import *
from prostate import read,csr_matrix,h5py,LIN
from scipy.stats import rankdata
def corr_boot(s1,s2,y,idx):
    a=corr_vec(s1[idx].T,y[idx].T)
    b=corr_vec(s2[idx].T,y[idx].T)
    return np.stack([a,b,b-a])
def cell_percent(x,ix):
    # Gene percentiles for selected signature genes with the exact whole-genome tied background.
    n,m=x.shape
    full=np.asarray(x[:,ix].toarray(),dtype=np.int64)
    out=np.zeros_like(full,dtype='float64')
    for i in range(n):
        sub=x.data[x.indptr[i]:x.indptr[i+1]].astype(np.int64)
        h=np.bincount(sub,minlength=max(1,int(full[i].max())+1))
        h[0]+=m-len(sub)
        out[i]=(np.cumsum(h)-0.5*h+0.5)[full[i]]/m
    for i in np.linspace(0,n-1,51,dtype=int):
        assert np.allclose(out[i],rankdata(x[i].toarray().ravel())[ix]/m)
    return out
def within_pos(xx,tx,ty,method):
    p=xx[ty];n=xx[~ty]
    if not len(n) or not len(p):return np.nan,0
    diff=p[:,None]-n[None,:]
    pair=(diff>1e-12)+0.5*(abs(diff)<=1e-12)
    if method=='depth':
        ratio=tx[~ty][None,:]/tx[ty][:,None]
        pair[(ratio<.8)|(ratio>1.25)]=np.nan
    good=np.isfinite(pair).any(axis=1)
    if not good.any():return np.nan,0
    return np.nanmean(pair[good],axis=1).mean(),int(good.sum())
def run():
    M={2:['NK_cells'],3:['Macrophages'],4:['Cycling_T-cells'],5:['Cycling_Myeloid'],6:['T-cells_IFN'],8:['CAFs_IFN','ECs_IFN','SMCs_IFN'],13:['CD4_Tregs'],14:['Plasma_cells'],15:['NK_cells'],16:['Cycling_T-cells'],17:['Cycling_Myeloid']}
    dl=tab('r1m2_derived_paired_signatures')
    with h5py.File(D/'cellxgene/prostate.h5ad','r') as f:
        d=pd.DataFrame({s:read(f,'obs/'+s) for s in ['donor_id','sample','type','celltype_minor_v2']})
        raw=f['raw/X'];x=csr_matrix((raw['data'][:],raw['indices'][:],raw['indptr'][:]),shape=raw.attrs['shape'])
        g=pd.Index(read(f,'raw/var/gene_name'))
    d=d[d.type=='cancer'].copy()
    x=x[d.index].astype('int64');d=d.reset_index(drop=True)
    d['umi']=np.asarray(x.sum(axis=1)).ravel();assert d.umi.min()>0 and g.is_unique
    mapd=pd.read_table(O/'PCa24_mapping.tsv')[['celltype_minor_v2','lin']].drop_duplicates().set_index('celltype_minor_v2').lin
    d['lin']=d.celltype_minor_v2.map(mapd);assert d.lin.notna().all()
    z=np.load(O/'PCa24_umi.npz');donors=z['donors'].tolist();mat=z['mat']
    assert np.array_equal(z['genes'],g.to_numpy())
    for j,p in enumerate(donors):
        for k,lin in enumerate(LIN):
            assert np.array_equal(np.asarray(x[(d.donor_id.eq(p)&d.lin.eq(lin)).to_numpy()].sum(axis=0)).ravel(),mat[j,k])
    keys=['within_genes','cross_genes']
    gsig=pd.Index(sorted(set(g)&{a for i in M for col in keys for a in dl.loc[i,col].split(';')}))
    ix=g.get_indexer(gsig)
    scores={'rank':cell_percent(x,ix),'log':np.log1p(x[:,ix].toarray()*1e4/d.umi.to_numpy()[:,None])}
    rng=np.random.default_rng(20261211);res=[];cm=[];by=[]
    for i,labels in M.items():
        r=dl.loc[i];li=LIN.index(r.parent_lineage)
        q=d[d.lin==r.parent_lineage].copy();q['label']=q.celltype_minor_v2.isin(labels)
        assert q.label.sum()>0 and q.label.sum()==d.celltype_minor_v2.isin(labels).sum()
        q['stateRNA']=q.umi*q.label
        gb=q.groupby('donor_id')
        tags=dict(pair=i,discovery=r.discovery_cancer,parent=r.parent_lineage,state=r.state_name,category='shared' if 'Shared' in r.state_class else 'subtype',labels=';'.join(labels))
        info=gb.agg(pos=('label','sum'),parent_count=('label','size'),cell_frac=('label','mean'),sum_state=('stateRNA','sum'),sum_parent=('umi','sum')).sort_index().reset_index()
        info['umi_frac']=info.sum_state/info.sum_parent
        info['donor_num']=info.donor_id.map(donors.index)
        k=info.donor_num.to_numpy()
        idx=rng.integers(0,len(k),size=(5000,len(k)))
        gs=[pd.Index(col.split(';')).intersection(gsig) for col in r[keys]]
        assert min(map(len,gs))>=10
        counts=dict(n_parent=len(q),n_pos=q.label.sum(),n_patients=len(info),n_positive_patients=int((info.pos>0).sum()),g1=len(gs[0]),g2=len(gs[1]))
        for method in scores:
            for inp,arr in [('parent',mat[k,li,:]),('pseudo',mat[k].sum(axis=1))]:
                score=rankdata(arr,axis=1)/len(g) if method=='rank' else np.log1p(1e4*arr/arr.sum(axis=1)[:,None])
                a,b=[score[:,g.get_indexer(t)].mean(axis=1) for t in gs]
                for marker in ['cell_frac','umi_frac']:
                    f=info[marker].to_numpy()
                    boot=corr_boot(a,b,f,idx)
                    zz=[rho(a,f),rho(b,f)]
                    zlo,zhi=ci(boot[2])
                    rec=dict(**tags,**counts,method=method,estimate='rho_'+marker,tissue=inp,within=zz[0],cross=zz[1],delta=zz[1]-zz[0],lo=zlo,hi=zhi,boot_evaluable=int(np.isfinite(boot[2]).sum()))
                    res.append(rec)
                by.append(info.assign(**tags,method=method,tissue=inp,within=a,cross=b))
            for mt in ('all','depth'):
                auc1,auc2=[scores[method][:,gsig.get_indexer(t)].mean(axis=1) for t in gs]
                pairs=[]
                for p,u in gb:
                    uu=u.umi.to_numpy();ty=u.label.to_numpy()
                    if not ty.any() or ty.all(): continue
                    (as1,n1),(as2,n2)=[within_pos(v[u.index],uu,ty,mt) for v in (auc1,auc2)]
                    assert n1==n2
                    cm.append(dict(**tags,method=method,donor=p,match=mt,positive=ty.sum(),matched_positive=n1,negative=(~ty).sum(),within=as1,cross=as2,delta=as2-as1))
                    if n1:pairs.append((as1,as2))
                pairs=np.asarray(pairs)
                if not len(pairs):continue
                dx=pairs[:,1]-pairs[:,0]
                rng2=np.random.default_rng(20261211)
                vals=np.median(rng2.choice(dx,(5000,len(dx))),axis=1)
                lo,hi=ci(vals);zz=np.median(pairs,axis=0)
                res.append(dict(**tags,**counts,method=method,estimate='donor_auc_'+mt,tissue='cells',n_evaluable=len(dx),within=zz[0],cross=zz[1],delta=np.median(dx),lo=lo,hi=hi,boot_evaluable=5000))
    v=pd.DataFrame(res);save(v,'PCa24_author_label_summary');save(pd.DataFrame(cm),'PCa24_author_label_auc');save(pd.concat(by),'PCa24_author_label_correlations')
    agg=v.groupby(['category','labels','method','estimate','tissue']).agg(n=('delta','size'),within=('within','mean'),cross=('cross','mean'),delta=('delta','mean')).reset_index()
    save(agg,'PCa24_author_label_balanced')
    print(v.query("method=='rank' and estimate in ('rho_cell_frac','donor_auc_all','donor_auc_depth') and tissue != 'pseudo'")[['pair','labels','n_pos','n_positive_patients','g1','g2','estimate','n_evaluable','within','cross','delta','lo','hi']].round(3).to_string(index=False))
    print(agg.groupby(['category','method','estimate','tissue'])[['within','cross','delta']].median().round(3))
if __name__=='__main__':run()
