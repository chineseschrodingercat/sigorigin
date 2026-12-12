"""Fixed foreground and background factors. Exact integer kernel for midrank changes."""
from atlas_depth import *
from numba import njit
@njit(cache=True)
def score_fixed(m,shared,gflat,sub,parents,M):
    g=m.shape[1];n=len(parents);tot=m.sum(0);q=tot.max()+1
    bins=np.bincount(tot)
    h=2*np.cumsum(bins)-bins
    bins2=np.bincount(tot[shared],minlength=q)
    h2=2*np.cumsum(bins2)-bins2
    out=np.full((n,2,3,9),np.nan)
    for i in range(n):
        ix=gflat[sub[i]:sub[i+1]];k=parents[i]
        full=np.sort(tot[ix]);com=np.sort(tot[ix][shared[ix]])
        binsZ=bins[0]-(full==0).sum()
        binsZ2=bins2[0]-(com==0).sum()
        inp=np.zeros((2,3,128))
        for idx in ix:
            if tot[idx]==0:continue
            v=np.zeros(128,dtype=np.int64)
            for j in range(7):
                for bit in range(1<<j):
                    v[(1<<j)+bit]=v[bit]+m[j,idx]
            for c in range(1,128):
                x=v[c]
                if x==0:continue
                a=h[x]-np.searchsorted(full,x,side='left')-np.searchsorted(full,x,side='right')-binsZ
                b=h2[x]-np.searchsorted(com,x,side='left')-np.searchsorted(com,x,side='right')-binsZ2
                for z in range(2):
                    if z==1 and not shared[idx]:continue
                    inp[z,0,c]+=a
                    inp[z,1,c]+=b
                    inp[z,2,c]+=a-binsZ
        for z in range(2):
            for j in range(3):
                if z==1 and len(com)<2:continue
                v=inp[z,j];inc=v[-1]
                if inc<=0:continue
                phi=M@v
                if abs(phi.sum()-420*inc)>0:raise ValueError('efficiency')
                out[i,z,j,0]=phi[k]/phi.sum()
                out[i,z,j,1]=np.argmax(phi)==k
                out[i,z,j,2]=2*phi[k]>phi.sum()
                out[i,z,j,3]=(phi==phi.max()).sum()>1
                out[i,z,j,4]=v[1<<k]/inc
                out[i,z,j,5]=v[127-(1<<k)]/inc
                out[i,z,j,6]=1-v[127-(1<<k)]/inc
                out[i,z,j,7]=v[127-(1<<k)]*2>inc
                out[i,z,j,8]=v[1<<k]*2>inc
    return out
root=['topshare','lead','majority','tie','alone','complement','removed','complement_half','alone_half']
def run():
    ds=read_atlas(False);common=set.intersection(*(set(g) for g,v in ds.values()))
    groups=patient_table().groupby('cohort').cancer.first().to_dict()
    rows=[]
    for co,(g,mm) in ds.items():
        gi=g.isin(common);a=panel(g)
        for p,m in mm.items():
            z=score_fixed(np.ascontiguousarray(m),gi,*a,np.rint(W7*420))
            for i,fg in enumerate(['all','common']):
                for j,bg in enumerate(['intact','common','detected']):
                    h=pd.DataFrame(z[:,i,j],columns=root)
                    rows.append(h.assign(cohort=co,patient=p,cancer=groups[co],signature=meta.index,targets=fg,background=bg))
        print(co,flush=True)
    x=pd.concat(rows)
    x.to_csv(O/'background_diagnostics.tsv.gz',sep='\t',index=False,compression={'method':'gzip','mtime':0})
    return x
def report(x):
    d=tab('loco_with_bulk_fhat_and_medratio').rename(columns={'held_out_cancer':'cancer'})
    allres=[];cr=[]
    for (fg,bg),v in x.groupby(['targets','background']):
        a=v.merge(d[['cancer','signature','tl_exact','eligible_granulocyte','design_type']],on=['cancer','signature'],validate='m:1')
        if (fg,bg) in [('all','intact'),('common','common'),('all','detected')]:
            ref=pd.read_table(O/('depth_atlas_'+('common' if fg=='common' else 'original')+'_unthinned.tsv.gz'),dtype={'patient':str})
            t=a.merge(ref,on=['cohort','patient','signature'],validate='1:1')
            truth=t.positive_parent if bg=='detected' else t.rank_parent
            print(fg,bg,'maxdiff',np.nanmax(abs(truth-t.topshare)), 'NaN difference',int((truth.isna()!=t.topshare.isna()).sum()),flush=True)
            assert np.allclose(truth,t.topshare,equal_nan=True,rtol=0,atol=1e-10)
        v2=a[a.eligible_granulocyte]
        s=v2.groupby('signature')[root].mean()
        for k,u in s.groupby(meta.design_type):
            cr.append(dict(targets=fg,background=bg,category=k,n=len(u),**u.median().to_dict()))
        for tier,y in a.groupby('tl_exact'):
            hh=y.groupby(['cancer','signature'])[root].mean()
            allres.append(dict(targets=fg,background=bg,tier=tier,n=len(hh),evaluable=hh.lead.count(),n_pat_pairs=y.lead.count(),tied=y.tie.sum(),n_lead=hh.lead.ge(.5).sum(),n_majority=hh.majority.ge(.5).sum(),n_complement_half=hh.complement_half.ge(.5).sum(),n_alone_half=hh.alone_half.ge(.5).sum(),median_alone=y.alone.median(),median_complement=y.complement.median(),median_removed=y.removed.median(),median_share=y.topshare.median()))
    a=pd.DataFrame(allres);save(a,'background_tier_summary');save(pd.DataFrame(cr),'background_categories')
    print(a[a.tier.eq('GREEN')].round(4).to_string(index=False))
if __name__=='__main__':report(run())
