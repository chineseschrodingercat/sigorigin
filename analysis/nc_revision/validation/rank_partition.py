"""Exact within- and between-patient rank accounting. Does not edit the submitted programs."""
from atlas import *
from math import comb
from concurrent.futures import ProcessPoolExecutor
import time,sys,itertools
def weights(n):
  # Rows are players, columns are coalitions.
  ix=np.arange(2**n)[:,None];a=((ix & (1<<np.arange(n)))!=0)
  Wt=np.zeros((n,2**n))
  for l in range(n):
    ids=np.flatnonzero(~a[:,l])
    w=np.array([1/(n*comb(n-1,int(k))) for k in a[ids].sum(axis=1)])
    Wt[l,ids]=-w;Wt[l,ids|(1<<l)]=w
  return a.astype(np.int64),Wt
A7,W7=weights(7);A8,W8=weights(8)
gran={'CRC','NSCLC','NSCLC_Salcher','PDAC_Steele','HNSCC_Bill'}
def values(bg,targets):
    k=targets.shape[-1];G=len(bg)+k
    L=np.searchsorted(bg,targets,side='left')
    U=np.searchsorted(bg,targets,side='right')
    return (k+1+(L+U).mean(axis=-1))/(2*G)
def between(half,tot,bg,i,j):
    # common integer denominator tot_i * tot_j enforces exact ties
    mix=half[i,::-1]*tot[j]+half[j]*tot[i]
    v=np.concatenate((values(bg[i]*tot[j],mix),values(bg[j]*tot[i],mix)))
    return W8@v, v[-1]-v[0]
def evaluate(task):
    co,gi,mm=task
    from scipy.stats import rankdata
    pats=sorted(mm);N=len(pats);n_genes=len(gi)
    mat=np.stack([mm[p] for p in pats])
    total=mat.sum(axis=(1,2));sums=mat.sum(axis=1)
    assert int(total.max())**2*2<2**63-1
    ranks=rankdata(sums,axis=1)/n_genes
    record=[];details=[];dev=0.;same=0.;flips=0.
    i1,j1=np.triu_indices(N,k=1)
    for s,v in meta.iterrows():
        ids=gi.get_indexer(members[s]);ids=np.unique(ids[ids>=0]);li=LIN.index(v.named_parent)
        if len(ids)<2:continue
        tgt=mat[:,:,ids];bg=np.sort(np.delete(sums,ids,axis=1),axis=1)
        half=A7@tgt
        Vs=np.stack([values(bg[i],half[i]) for i in range(N)])
        phi=Vs@W7.T;b=Vs[:,0];sc=Vs[:,-1];inc=sc-b
        dev=max(dev,np.max(np.abs(phi.sum(axis=1)-inc)))
        same=max(same,np.max(np.abs(sc-ranks[:,ids].mean(axis=1))))
        for i in range(N):
            if inc[i]<=0:continue
            details.append(dict(cohort=co,patient=pats[i],signature=s,raw= sc[i],baseline=b[i],increment=inc[i],phi=phi[i,li],norm=phi[i,li]/inc[i],winner=LIN[phi[i].argmax()],molecular=tgt[i,li].sum()/tgt[i].sum()))
        if v.named_parent=='Neutrophil' and co not in gran:continue
        if (mat[:,li].sum(axis=1)>0).sum()<5:continue
        if sc.std()<=1e-12:continue
        contrib=np.column_stack((phi,b))
        sc0=sc-sc.mean()
        basecov=sc0@contrib/(sc0@sc0)
        ic=inc-inc.mean()
        inccov=ic@phi/(ic@ic) if ic@ic>1e-15 else np.full(7,np.nan)
        lin=tgt/total[:,None,None]*1e6
        sd=lin.sum(axis=1).std(axis=0,ddof=1)
        ok=sd>1e-12
        lc=(lin[:,:,ok]/sd[ok]).mean(axis=2);ls=lc.sum(axis=1);ls-=ls.mean()
        linear=ls@lc/(ls@ls)
        pair=np.empty((len(i1),8))
        delta=sc[j1]-sc[i1]
        for it,(i,j) in enumerate(zip(i1,j1)):
            pair[it],dd=between(half,total,bg,i,j)
            if it==0:
                rev,dr=between(half,total,bg,j,i)
                flips=max(flips,abs(dr+dd),np.max(abs(rev+pair[it])))
        dev=max(dev,np.max(abs(pair.sum(axis=1)-delta)))
        pc=delta@pair/(delta@delta)
        for block in [pc,basecov,linear]:
            assert abs(block.sum()-1.)<1e-8,(co,s,block)
        record.append(dict(cohort=co,signature=s,patients=N,genes=len(ids),degenerate=int((inc<=1e-12).sum()),n_pairs=len(delta),target_pair=pc[li],bg_pair=pc[7],rest_pair=pc[:7].sum()-pc[li],target_zero=basecov[li],bg_zero=basecov[7],rest_zero=basecov[:7].sum()-basecov[li],target_inc=inccov[li],target_linear=linear[li],**{'pair_'+name:x for name,x in zip(LIN,pc[:7])}))
    print(co,N,len(record),len(details),'additivity',dev,'rank',same,'inverse',flips,flush=True)
    assert max(dev,same,flips)<2e-12
    save(pd.DataFrame(record),'rank_cohort_'+co)
    save(pd.DataFrame(details),'rank_specimen_'+co)
    return dict(cohort=co,n=N,rows=len(record),specimen_list_pairs=len(details),max_additivity_error=dev,max_rank_error=same,max_reversal_error=flips)
def summarize():
    aa=pd.concat([pd.read_table(f) for f in O.glob('rank_cohort_*.tsv')])
    dd=pd.concat([pd.read_table(f,dtype={'patient':str}) for f in O.glob('rank_specimen_*.tsv')])
    old=patient_table()
    joint=dd.merge(old,on=['cohort','patient','signature'],validate='1:1',how='outer',indicator=True)
    bad=joint[(joint['_merge']!='both')|(abs(joint.norm-joint.parent_score_share)>1e-10)|(joint.winner!=joint.leading_lineage)|(abs(joint.molecular-joint.parent_mol_share)>1e-12)]
    print('specimen matches',len(joint),'differences',len(bad))
    if len(bad):save(bad,'problem_rank_disagreement')
    assert len(bad)==0
    base=tab('extended_crosspatient_gsva_bridge').set_index('signature')
    sets={'eight':aa[aa.patients>=8],'ten':aa,'no_neut':aa[(aa.patients>=8)&~aa.signature.isin(meta.index[meta.named_parent=='Neutrophil'])],
          'no_empty':aa[(aa.patients>=8)&(aa.degenerate==0)]}
    out=[]
    for name,tb in sets.items():
        med=tb.groupby('signature')[['target_pair','bg_pair','rest_pair','target_zero','bg_zero','rest_zero','target_inc','target_linear']].median()
        med=med.join(meta[['named_parent','design_type','primary_study_unit']]);med['n_cohorts']=tb.groupby('signature').size()
        if name=='eight':
            med['submitted_linear']=base.med_crosspat_var_share
            print('linear diff',abs(med.target_linear-med.submitted_linear).max(),'pairs',tb.n_pairs.sum())
            assert abs(med.target_linear-med.submitted_linear).max()<1e-10
        save(med.reset_index(),'rank_partition_'+name)
        for typ,d in med.groupby('design_type'):
            r={'scope':name,'design_type':typ,'n':len(d)}
            for endpoint in ('target_pair','target_zero','target_inc','target_linear','rest_pair','rest_zero','bg_pair','bg_zero'):
                r[endpoint]=d[endpoint].median()
                r[endpoint+'_majority']=int((d[endpoint]>.5).sum())
                r[endpoint+'_negative']=int((d[endpoint]<0).sum())
                r[endpoint+'_over1']=int((d[endpoint]>1).sum())
            out.append(r)
        if name=='eight':
            loo=[]
            for study in med.primary_study_unit.unique():
                lean=med[med.primary_study_unit!=study]
                for val in ['target_pair','target_zero','target_linear']:
                    z=lean.groupby('design_type')[val].median()
                    loo.append(dict(study=study,endpoint=val,identity=z[I],shared=z[H],gap=z[I]-z[H]))
            save(pd.DataFrame(loo),'rank_partition_loso')
    save(pd.DataFrame(out),'rank_partition_class')
    print(pd.DataFrame(out).query('design_type in [@I,@H]')[['scope','design_type','n','target_linear','target_pair','target_zero','rest_pair','bg_pair','bg_zero','target_inc']].round(4).to_string(index=False))
def toy():
    # Every ordering of the eight players. Compare with closed-form mask weights.
    import math
    t=np.arange(1,43).reshape(2,7,3)%5
    b=np.array([[0,0,1,1,3,5,7,7,13,22],[0,0,3,5,5,9,10,11,11,12]])
    tot=t.sum((1,2))+b.sum(1)
    phi,d=between(A7@t,tot,b,0,1)
    score=[]
    for m in A8:
        u=np.stack([t[q,l]*tot[1-q] for l,q in enumerate(m[:7])]).sum(0)
        y=np.r_[u,b[m[7]]*tot[1-m[7]]]
        score.append(rankdata(y)[:3].mean()/len(y))
    ex=np.zeros(8)
    for perm in itertools.permutations(range(8)):
        w=0
        for h in perm:
            z=w|(1<<h);ex[h]+=score[z]-score[w];w=z
    ex/=math.factorial(8)
    np.testing.assert_allclose(ex,phi,atol=1e-12,rtol=0)
    print('toy 40320 orderings',ex,'max err',max(abs(phi-ex)),flush=True)
if __name__=='__main__':
    toy()
    if '--summarize' not in sys.argv:
        data=read_atlas()
        jobs=sorted([(co,g,m) for co,(g,m) in data.items()],key=lambda a:-len(a[2]))
        with ProcessPoolExecutor(max_workers=4) as pool: rows=list(pool.map(evaluate,jobs))
        save(pd.DataFrame(rows),'rank_partition_validity')
    summarize()
