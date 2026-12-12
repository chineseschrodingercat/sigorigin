"""Run provided derivation on the two original discovery matrices. Redirect paths only, retain diagnostics."""
from common import *
from threadpoolctl import threadpool_limits
import hashlib,sys,ast
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
out=Q/'controlled_replay'
out.mkdir(exist_ok=True)
src=REPO/'analysis/pan_literature_audit/derivation_02_controlled_derivation_r1m2.py'
def inspect_call(counts,g,unique,inv,lin,F,tasks,patients):
    donor=np.asarray(patients)
    assert not pd.isna(donor).any()
    print('Cells',counts.shape,'genes',len(unique),'missing',pd.isna(g).sum(),'donors',len(set(donor)),flush=True)
    assert np.isfinite(counts.data).all() and counts.min()>=0 and np.array_equal(counts.data.astype('int64'),counts.data)
    assert (counts.sum(axis=0)>0).all()
    notmt=np.array([not s.startswith(('MT-','RP11-','ENSG')) for s in unique])
    def values(mask):
        sub=counts[:,np.where(mask)[0]]
        n_raw=np.asarray(sub.sum(axis=1)).ravel()
        n_pos=np.asarray((sub>0).sum(axis=1)).ravel()
        umi=np.bincount(inv,weights=n_raw,minlength=len(unique))
        pct=np.bincount(inv,weights=n_pos,minlength=len(unique))/mask.sum()
        return 1e6*umi/umi.sum(),pct
    for co,par,st,sc,definition,pm,nm in tasks:
        ix=len(qa);pi=ctx['LINEAGES'].index(par)
        a,det=values(pm);b,d0=values(nm)
        odds=np.log2((a+10)/(b+10))
        ok=notmt&(det>=.10)&(odds>.25)
        eligible=ok&(F[pi]>=3)
        expected=goals.iloc[ix]
        assert (expected.discovery_cohort,expected.parent_lineage,expected.state_name)==(co,par,st)
        assert expected.n_pos==sum(pm) and expected.n_neg==sum(nm)
        order=np.argsort(-odds)
        candidate=order[ok[order]];sel=order[eligible[order]]
        ordered=unique[candidate].tolist()
        assert len(sel)>=20 and eligible.sum()==expected.n_elig_R3_fc025
        assert ';'.join(ordered[:20])==expected.within_genes
        assert ';'.join(unique[sel[:20]])==expected.cross_genes
        assert len(set(unique.tolist()))==len(unique)
        t=pd.DataFrame(dict(donor=donor,parent=lin==par,positive=pm,negative=nm)).groupby('donor').sum()
        t=t[t.parent>0]
        assert t.positive.sum()==sum(pm) and t.negative.sum()==sum(nm)
        by.append(t.reset_index().assign(pair=ix,cohort=co,state=st,lineage=par))
        info=dict(pair=ix,cohort=co,state=st,lineage=par,definition=definition,subset=sc,ngene=len(unique),ndonor=len(t),n_parent=t.parent.sum(),n_pos=pm.sum(),n_neg=nm.sum(),overlap=(pm&nm).sum(),n_outside=((pm|nm)&(lin!=par)).sum(),donors_pos=(t.positive>0).sum(),donors_neg=(t.negative>0).sum(),both=((t.negative>0)&(t.positive>0)).sum(),largest_pos=t.positive.max()/t.positive.sum(),largest_neg=t.negative.max()/t.negative.sum(),eff_pos=t.positive.sum()**2/(t.positive**2).sum(),eff_neg=t.negative.sum()**2/(t.negative**2).sum(),n_within=int(ok.sum()),n_specific=int(eligible.sum()),max_detection=det.max())
        qa.append(info)
        score=pd.DataFrame(dict(pair=ix,gene=unique[candidate],discovery_rank=1+np.arange(len(candidate)),positive_CPM=a[candidate],negative_CPM=b[candidate],detection=det[candidate],negative_detection=d0[candidate],logFC=odds[candidate],R=F[pi,candidate]))
        stats_all.append(score)
        if (pm&nm).any() or ((pm|nm)&(lin!=par)).any():print('WARNING',info,flush=True)
    save(pd.DataFrame(qa),'discovery_group_QC');save(pd.concat(by),'discovery_donor_QC')
    save(pd.concat(stats_all),'discovery_strict_candidates')
def run():
    s=src.read_text(encoding='utf8')
    import re
    s,n=re.subn(r'^ROOT\s*=\s*Path\(.*\)$','ROOT = Path(PROOT)',s,count=1,flags=re.M)
    assert n==1
    s=s.replace('PAN  = DATA / "pan_literature_audit"','PAN = DATA / "pan_literature_20261209"')
    s=s.replace('OUT  = ROOT / "temp" / "rev2_20261211"','OUT = Path(REPLAY_OUT)')
    s=s.replace('del counts\n','INSPECT(counts,genes_raw,genes_u,inv,lin7,R_brca,brca_tasks,meta["orig.ident"])\ndel counts\n')
    s=s.replace('df_out = pd.DataFrame(rows)','INSPECT(counts_s,names_s,genes_us,inv_s,lin7_s,R_nsclc,nsclc_tasks,o_sub.donor_id)\ndf_out = pd.DataFrame(rows)')
    assert 'Path(REPLAY_OUT)' in s and 'PAN = DATA / "pan_literature_20261209"' in s and s.count('INSPECT(')==2
    with threadpool_limits(limits=2):
        exec(compile(s,str(src),mode='exec'),ctx)
    x=pd.read_table(out/'r1m2_derived_paired_signatures.tsv')
    assert x.shape==goals.shape and len(x)==20
    zz=[]
    for k in goals:
        if goals[k].dtype.kind in 'fi':
            diff=abs(x[k]-goals[k]);mx=diff.max();nm=int((diff>1e-10).sum())
        else:
            mx=np.nan;nm=int((x[k]!=goals[k]).sum())
        zz.append(dict(name=k,exact=(x[k]==goals[k]).sum(),mismatch=nm,largest=mx))
    save(pd.DataFrame(zz),'discovery_replay_QC')
    print(pd.DataFrame(zz).to_string(index=False))
    assert not sum(t['mismatch'] for t in zz)
if __name__=='__main__':
    qa=[];stats_all=[];by=[];goals=tab('r1m2_derived_paired_signatures')
    ctx={'PROOT':str(ROOT),'REPLAY_OUT':str(out),'INSPECT':inspect_call}
    run()
