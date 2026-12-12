"""Paired secondary analysis of public preprocessed immune cell matrices. No change to frozen disease panels."""
from common import *
import h5py,sys,hashlib
from scipy.sparse import csc_matrix
F=D/'GSE306664'
GATES={'Tcell':['CD4 T','CD8 T','other T'],'NK':['NK'],'Monocyte':['Mono']}
def loadlib(d):
    lib=F/d.Name
    assert lib.stat().st_size==d.Size
    stash=Q/'hiris_library_sums';stash.mkdir(exist_ok=True)
    work=stash/(d.sample+'.npz')
    if work.exists():
        with np.load(work,allow_pickle=False) as h:
            return {k:h[k] for k in h.files}
    with h5py.File(lib) as h:
        m=h['matrix'];o=m['observations'];ft=m['features'];n,p=map(int,m['shape'][:])
        ids=ft['id'].asstr()[:];g=ft['name'].asstr()[:]
        assert len(g)==len(ids)==n and len(np.unique(ids))==len(ids) and np.all(ft['feature_type'].asstr()[:]=='Gene Expression')
        assert len(m['barcodes'])==p and len(set(m['barcodes'][:]))==p
        assert np.all(o['pool_id'].asstr()[:]==d.pool)
        sam=np.unique(o['sampleID'].asstr()[:]);assert len(sam)==1 and '_'+sam[0]+'_' in d.Name,(d.Name,sam)
        assert np.all(o['batch_id'].asstr()[:]==d.pool)
        counts=csc_matrix((m['data'][:],m['indices'][:].astype('int32'),m['indptr'][:].astype('int32')),shape=(n,p))
        assert counts.min()>=0 and np.array_equal(counts.data,counts.data.astype('int64'))
        ct=np.asarray(counts.sum(axis=0,dtype=np.int64)).ravel()
        assert np.array_equal(ct,o['n_umis'][:].astype('int64'))
        lab=o['celltype.l1'].asstr()[:].astype(str);keep=np.isin(lab,GATES[d.gate]);num,q=np.unique(lab,return_counts=True)
        a=np.asarray(counts.sum(axis=1,dtype=np.int64)).ravel();b=np.asarray(counts[:,keep].sum(axis=1,dtype=np.int64)).ravel()
        assert ct.sum()==a.sum() and ct[keep].sum()==b.sum() and keep.sum()>0
        out=dict(g=g.astype(str),ids=ids.astype(str),n_all=p,n_core=int(keep.sum()),gate_sum=a,core_sum=b,levels=num,level_n=q,umi_total=int(ct.sum()))
    np.savez_compressed(work,**out)
    return out
def assemble(stage=False):
    design=pd.read_table(O/'HIRIS_design.tsv')
    d=design[design.matched].sort_values(['gate','donor','treatment']).copy();assert len(d)==30
    data={};kk=[];levels=[];common=None
    for x in d.itertuples():
        if not (F/x.Name).exists() and stage:continue
        z=loadlib(x)
        if common is None:common=pd.DataFrame(dict(g=z['g'],id=z['ids'])).set_index('id').g
        gg=pd.DataFrame(dict(g=z['g'],id=z['ids'])).set_index('id').g
        assert gg.reindex(common.index).equals(common)
        n=int(z['n_all']);c=int(z['n_core'])
        for l,r in zip(z['levels'],z['level_n']):
            levels.append(dict(sample=x.sample,gate=x.gate,condition=x.treatment,label=l,n_cells=r))
        kk.append(dict(sample=x.sample,gate=x.gate,condition=x.treatment,n=n,n_same_type=c,fraction_match=c/n,raw_genes=len(gg),unique_genes=gg.nunique(),umi=int(z['umi_total']),umi_same_type=int(z['core_sum'].sum())))
        a=pd.DataFrame({mode:z[mode] for mode in ('gate_sum','core_sum')},index=z['g']).groupby(level=0).sum()
        data[x.sample]=a
        print(x.sample,n,c,len(a),flush=True)
    if stage:
        print('QC only',len(kk),'of',len(d));return
    save(pd.DataFrame(kk),'HIRIS_QC');save(pd.DataFrame(levels),'HIRIS_celltypes')
    b=pd.concat(data,axis=1);assert b.notna().all().all() and len(kk)==30
    d=d.set_index('sample');assert d.index.is_unique
    return d,b
def run():
    t,b=assemble()
    pre=pd.read_table(O/'pair_rules.tsv')
    rec=[];ss=[];catalog=[]
    for ty in ['gate_sum','core_sum']:
        mat=b.xs(ty,level=1,axis=1)
        val={}
        for lab in GATES:
            q=t[t.gate==lab]
            z=mat[q.index];z.columns=pd.MultiIndex.from_frame(q[['donor','treatment']])
            assert not z.columns.duplicated().any()
            val[lab]=z
        val['artificial_T_NK']=val['Tcell']+val['NK']
        for lab,mm in val.items():
            assert mm.shape[1]==10 and not mm.isna().any().any()
            pair=7 if lab=='Monocyte' else 6
            gl=pre[pre.pair==pair].set_index('method').genes.str.split(';').to_dict()
            gl['NeutIFN15']=members['NeutIFN-15']
            heads={k:mm.index.intersection(ls) for k,ls in gl.items()}
            assert min(map(len,heads.values()))>=5
            for k,h in heads.items():catalog.append(dict(selection=ty,gate=lab,list=k,expected=len(gl[k]),observed=len(h),missing=';'.join(sorted(set(gl[k])-set(h))),positive_at_least_once=int((mm.loc[h].sum(1)>0).sum())))
            for met,y in [('rank',mm.rank(pct=True)),('logCPM',np.log2(1+1e6*mm.div(mm.sum())))]:
                delta={};adj={}
                for name,idx in heads.items():
                    a=y.loc[idx].mean().unstack('treatment')
                    assert a.shape==(5,2) and a.notna().all().all()
                    dx=a.IFNb-a['none'];delta[name]=dx
                    if met=='rank':adj[name]=dx/(1-a['none'])
                    for s in a.index:
                        rec.append(dict(selection=ty,gate=lab,pair=pair,list=name,method=met,donor=s,ctrl=a.loc[s,'none'],stim=a.loc[s,'IFNb'],delta=dx[s],coverage=len(idx),fraction_of_available_rank=adj[name][s] if met=='rank' else np.nan))
                pairs={'original':['within','cross'],'no_seeds':['clean_w','clean_c'],'balanced':['balanced_w','balanced_c'],'match_fc':['match_fc','cross'],'match_3':['match_fc_det','cross']}
                for endpoint,out in [('delta',delta)]+([('adjusted',adj)] if met=='rank' else []):
                    for label,(w,c) in pairs.items():
                        ash,bsh=out[w],out[c]
                        dd=bsh-ash
                        ss.append(dict(selection=ty,gate=lab,pair=pair,metric=met,endpoint=endpoint,contrast=label,n_first=len(heads[w]),n_second=len(heads[c]),first=ash.median(),second=bsh.median(),n_first_up=(ash>0).sum(),n_second_up=(bsh>0).sum(),**stats(dd)))
    save(pd.DataFrame(catalog),'HIRIS_gene_map');save(pd.DataFrame(rec),'HIRIS_by_donor')
    r=pd.DataFrame(ss);save(r,'HIRIS_summary')
    print(r.query("metric=='rank' and endpoint=='delta' and (contrast=='original' or gate=='Tcell')")[['selection','gate','contrast','n_first','n_second','first','second','n_positive','n_negative','median','boot_lo','boot_hi']].round(4).to_string(index=False))
    print(pd.read_table(O/'HIRIS_QC.tsv').groupby('gate')[['n','n_same_type','umi']].sum().to_string())
if __name__=='__main__':
    if '--stage' in sys.argv:assemble(True)
    else:run()
