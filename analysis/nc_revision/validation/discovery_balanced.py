from common import *
import discovery_replay as source
from scipy.sparse import csr_matrix
import sys
qc=[];elig=[];perdonor=[]
def inspect(counts,g,gu,inv,lin,R,tasks,pats):
  pats=np.asarray(pats)
  G=csr_matrix((np.ones(len(g)),(inv,np.arange(len(g)))),shape=(len(gu),len(g)))
  okgenes=np.array([not a.startswith(('RP11-','ENSG','MT-')) for a in gu])
  for co,par,st,kind,definition,pm,nm in tasks:
    i=len(qc);pi=source.ctx['LINEAGES'].index(par)
    exp=exp0.loc[i]
    assert (co,par,st)==(exp.discovery_cohort,exp.parent_lineage,exp.state_name)
    obs=[];ids=[]
    for pid in sorted(set(pats)):
        same=pats==pid;sel=same&(lin==par)
        if definition=='author_subtype':
            p1,p0=pm&same,nm&same
        else:
            if sel.sum()<50:continue
            p1,p0=source.ctx['seed_high_low_masks'](counts,g,sel,source.ctx['SEEDS'][st])
            if (p1&p0).any():continue
        if min(p1.sum(),p0.sum())<5:continue
        assert not (p1&p0).any()
        ids.append(pid);obs.extend([p1,p0])
        perdonor.append(dict(pair=i,patient=pid,parent=par,cohort=co,state=st,npos=p1.sum(),nneg=p0.sum()))
    info=dict(pair=i,cohort=co,state=st,parent=par,k=len(ids),n_eligible=0,n_specific=0)
    if len(ids)<5:qc.append(info);continue
    W=csr_matrix(np.stack(obs).astype(float)).T
    part=(G@(counts@W)).toarray()
    pct=(G@((counts>0)@W)).toarray()/W.toarray().sum(axis=0)
    frac=part*1e6/part.sum(axis=0)
    pos,neg=[frac[:,k::2].mean(axis=1) for k in [0,1]]
    det=pct[:,::2].mean(1)
    fc=np.log2((pos+10)/(neg+10))
    mask=okgenes&(det>=.1)&(fc>.25)
    j=np.argsort(-fc);j=j[mask[j]]
    info.update(n_eligible=len(j),n_specific=(R[pi,j]>=3).sum())
    qc.append(info)
    elig.append(pd.DataFrame(dict(pair=i,gene=gu[j],logFC=fc[j],positive_CPM=pos[j],negative_CPM=neg[j],detection=det[j],R=R[pi,j])))
    print(i,par,st,len(ids),len(j),info['n_specific'],flush=True)
  save(pd.concat(elig),'donor_balanced_candidates');save(pd.DataFrame(qc),'donor_balanced_QC');save(pd.DataFrame(perdonor),'donor_balanced_subjects')
if __name__=='__main__':
  exp0=tab('r1m2_derived_paired_signatures')
  out=Q/'balanced_replay';out.mkdir(exist_ok=True)
  source.ctx={'PROOT':str(ROOT),'REPLAY_OUT':str(out),'INSPECT':inspect}
  source.out=out;source.goals=exp0
  source.save=lambda df,n:save(df,'balanced_'+n)
  source.run()
