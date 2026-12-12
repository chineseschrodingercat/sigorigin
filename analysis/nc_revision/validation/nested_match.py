from states import *
from sigorigin.audit import _shapley_7
def run():
    q=pd.read_table(O/'pruning_outer.tsv')
    d=pd.read_table(O/'pruning_inner.tsv')
    nt=patient_table()
    ds=by_disease(read_atlas(False),ext=False)
    results=[]
    for name,tt in [('outer',q),('inner',d)]:
        cc=tt[(tt.rescuable==1)&(tt.n_pruned!=tt.n_tumors_eval)]
        for idx,row in cc.iterrows():
            s=row.signature; c=row.held_out_cancer if name=='outer' else row.inner
            pi=LIN.index(meta.loc[s,'named_parent'])
            g1=members[s];g2=row.kept_genes.split(';')
            vv=[]
            for co,donor,gi,mm,n,r in ds[c]:
                z1=gi.get_indexer(g1);z2=gi.get_indexer(g2)
                vv.append([lead(z1[z1>=0],mm,pi),lead(z2[z2>=0],mm,pi)])
            v=np.array(vv);vv=v[np.isfinite(v).all(axis=1)]
            results.append(dict(scope=name,fold=c,outer=c if name=='outer' else row.outer,signature=s,n1=len(v),n_matched=len(vv),old_diff=row.pruned_pct_leads-row.orig_pct_leads,new_diff=(vv[:,1]-vv[:,0]).mean(),original=vv[:,0].mean(),pruned=vv[:,1].mean(),zero_if_absent=(np.nan_to_num(v[:,1])-np.nan_to_num(v[:,0])).mean()))
            tt.loc[idx,['orig_pct_leads','pruned_pct_leads','n_tumors_eval']]=[*vv.mean(axis=0),len(vv)]
    save(pd.DataFrame(results),'pruning_missing')
    q['matched_gain']=q.pruned_pct_leads-q.orig_pct_leads
    q['matched_pass']=q.train_pass
    for (outer,s),a in d.groupby(['outer','signature']):
        a=a[a.rescuable==1];ii=(q.held_out_cancer==outer)&(q.signature==s)
        if not q.loc[ii,'train_eligible'].iloc[0]:continue
        gain=np.average(a.pruned_pct_leads-a.orig_pct_leads,weights=a.n_tumors_eval)
        assert (gain>.01)==(q.loc[ii,'train_gain'].iloc[0]>.01)
    print('changed pairs',len(results),'matched pass eligibility identical')
    t=q[q.train_pass]
    print(len(t),(t.matched_gain>.01).sum(),t.matched_gain.median(), t.orig_pct_leads.median(),t.pruned_pct_leads.median(),(t.matched_gain<0).sum(),t.pass_half.sum(),t.paired_pass.sum())
    print(t.groupby('signature').matched_gain.mean().describe())
    save(t,'pruning_passed_matched')
if __name__=='__main__':run()
