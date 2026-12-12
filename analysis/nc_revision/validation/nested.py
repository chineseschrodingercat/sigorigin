"""Independence diagnostic for outer selection and within-fold agreement."""
from states import *
import warnings
from functools import lru_cache
def med(x):
 x=np.array(x);return np.nanmedian(x) if np.isfinite(x).any() else np.nan
def nested():
    frozen=np.load(REPO/'tools/sigorigin/sigorigin/data/sigorigin_pancancer_ref_bundle.npz',allow_pickle=True)
    dc=frozen['cancers'].tolist();gidx=pd.Index(frozen['genes']);bR=frozen['cancer_R'];cpm=frozen['cancer_cpm']
    pats=patient_table()
    a=pats.groupby(['signature','cancer']).parent_leads.agg(['sum','size','mean'])
    data=by_disease(read_atlas(False),ext=False)
    ranking=tab('pruning_strict_summary')
    archived=tab('pruning_strict_by_fold')
    @lru_cache(None)
    def sel(s,train):
        v=meta.loc[s];li=LIN.index(v.named_parent)
        cc=[dc.index(c) for c in train];ids=gidx.get_indexer(members[s]);ok=ids>=0
        r=bR[cc,li,:][:,ids[ok]];f=cpm[cc,li,:][:,ids[ok]]
        good=(np.nanmedian(r,axis=0)>=3)&(np.mean(f>.5,axis=0)>=.5)
        return tuple(gidx[ids[ok][good]])
    @lru_cache(None)
    def measure(s,c,core):
        par=meta.loc[s,'named_parent'];li=LIN.index(par)
        orig=members[s];dropped=[g for g in orig if g not in core]
        (n_lead,n_total,lead_orig)=a.loc[s,c]
        v=dict(n_orig=len(orig),n_kept=len(core),n_drop=len(dropped),n_tumors_eval=int(n_total),orig_pct_leads=lead_orig,core_hash=hashlib.sha256(';'.join(sorted(core)).encode()).hexdigest()[:12],kept_genes=';'.join(core))
        if len(core)<5:
            return dict(**v,rescuable=0,pruned_pct_leads=np.nan,pruned_med_mol=np.nan,n_state_pat=0,n_pruned=0,fold_rho_pd=np.nan,fold_prho_ctrl_a=np.nan)
        ab=members[ANCHOR[par]] if par in ANCHOR else []
        leads=[];shares=[];z=[]
        for co,donor,g,m,n,rk in data[c]:
            idx=g.get_indexer(core);idx=idx[idx>=0]
            tm=m[:,idx].sum()
            if len(idx)>=2 and tm>0:
                leads.append(lead(idx,m,li));shares.append(m[li,idx].sum()/tm)
            if li in rk:z.append([point(g,rk[li],ls) for ls in [orig,core,dropped,ab]])
        pd_corr=anc_corr=np.nan;dis_n=0
        if len(z)>=5:
            origs,pr,dr,anc=np.array(z).T
            f=np.isfinite(pr)&np.isfinite(dr)
            dis_n=f.sum()
            if f.sum()>=5 and np.ptp(dr[f])>1e-12 and np.ptp(pr[f])>1e-12:pd_corr=rho(pr[f],dr[f])
            anc_corr=part(origs,pr,anc)
        return dict(**v,rescuable=1,pruned_pct_leads=np.nanmean(leads) if leads else np.nan,pruned_med_mol=med(shares),n_state_pat=len(z),n_drop_pat=dis_n,n_pruned=len(leads),fold_rho_pd=pd_corr,fold_prho_ctrl_a=anc_corr)
    out=[];inside=[]
    for s,row in meta[meta.n_genes>=6].iterrows():
        isneut=row.named_parent=='Neutrophil'
        can=sorted(gran) if isneut else sorted(dc)
        for c in can:
            tr=tuple(cc for cc in can if cc!=c)
            pre=a.loc[s].loc[list(tr)]
            failing=pre['sum'].sum()/pre['size'].sum()<.5
            core=sel(s,tr)
            # outer assessment retained but not used in training
            result=measure(s,c,core)
            flags=dict(train_fail=failing,train_pass=False,train_eligible=False,train_median_fraction=pre['sum'].sum()/pre['size'].sum())
            if failing:
                inn=[]
                for h in tr:
                    train=tuple(cc for cc in tr if cc!=h)
                    val=measure(s,h,sel(s,train))
                    inn.append(val);inside.append(dict(outer=c,inner=h,signature=s,**val))
                ii=pd.DataFrame(inn);kk=ii[ii.rescuable==1]
                enough=len(kk)>=(3 if isneut else 7)
                if enough:
                    ww=kk.n_tumors_eval
                    gain=np.average(kk.pruned_pct_leads-kk.orig_pct_leads,weights=ww)
                    share=kk.pruned_med_mol.median()
                    shrunk=ii.n_kept.median()<len(members[s])
                    ra=med(kk.fold_rho_pd);rb=med(kk.fold_prho_ctrl_a)
                    joint=(kk.fold_rho_pd.ge(.3)&kk.fold_prho_ctrl_a.ge(.5))
                    candidate=bool(shrunk and gain>.01 and share>=.20)
                    flags.update(dict(train_eligible=True,train_pass=bool(candidate and ra>=.30 and rb>=.50),train_gain=gain,train_share=share,train_candidate=candidate,train_drop=ra,train_partial=rb,train_n_core=len(kk),train_both=joint.sum()))
            out.append(dict(held_out_cancer=c,signature=s,parent=row.named_parent,**flags,**result))
    df=pd.DataFrame(out)
    df['scoreable']=df.fold_rho_pd.notna()&df.fold_prho_ctrl_a.notna()
    df['paired_pass']=(df.fold_rho_pd>=.3)&(df.fold_prho_ctrl_a>=.5)
    df['gain']=df.pruned_pct_leads-df.orig_pct_leads
    df['win_half']=df.pruned_pct_leads>=.5
    df['pass_half']=df.paired_pass&df.win_half
    save(df,'pruning_outer');save(pd.DataFrame(inside),'pruning_inner')
    ch=archived.merge(df,on=['signature','held_out_cancer'],validate='one_to_one',suffixes=('_o','_r'))
    assert len(ch)==len(archived)
    vr=[]
    for col in ['n_kept','n_drop','n_tumors_eval','orig_pct_leads','pruned_pct_leads','pruned_med_mol','n_state_pat','fold_rho_pd','fold_prho_ctrl_a','core_hash']:
        ok=(ch[col+'_o']==ch[col+'_r']).to_numpy() if col=='core_hash' else np.isclose(ch[col+'_o'],ch[col+'_r'],atol=1e-8,rtol=0,equal_nan=True)
        vr.append(dict(key=col,n=len(ch),match=ok.sum()))
        if not ok.all():print('mismatch',col,(~ok).sum(), ch.loc[~ok,['signature','held_out_cancer',col+'_o',col+'_r']].head(3))
    save(pd.DataFrame(vr),'pruning_checks');print(pd.DataFrame(vr))
    print('patient count differences',((df.rescuable==1)&(df.n_pruned!=df.n_tumors_eval)).sum())
    passed=ranking[ranking.strict_class.str.startswith('Pass')]
    emp=df[df.signature.isin(passed.signature)]
    subset=df[df.train_fail]
    selset=subset[subset.train_pass]
    outputs=[]
    for name,q in [('original17',emp),('all_eligible',df),('training_failed',subset),('training_has_core',subset[subset.train_eligible]),('training_improved',subset[subset.train_candidate.eq(True)]),('training_passed',selset)]:
        for label,w in [('all',q)]+list(q.groupby('held_out_cancer')):
            f=w[w.rescuable==1]
            outputs.append(dict(set_name=name,cancer=label,lists=w.signature.nunique(),n=len(w),with_core=len(f),correlations=f.scoreable.sum(),passing=w.paired_pass.sum(),pass_lead=w.pass_half.sum(),gain_gt0=(w.gain>1e-9).sum(),gain_gt1pp=(w.gain>.01).sum(),declined=(w.gain< -1e-9).sum(),original=f.orig_pct_leads.median(),pruned=f.pruned_pct_leads.median(),median_delta=f.gain.median(),lead_any=w.win_half.sum()))
    summary=pd.DataFrame(outputs)
    save(summary,'pruning_outcomes');print(summary[summary.cancer=='all'].round(4).to_string(index=False))
    p17=emp.groupby('signature').agg(n=('rescuable','size'),core=('rescuable','sum'),valid=('scoreable','sum'),both=('paired_pass','sum'),both_lead=('pass_half','sum'),min_n=('n_state_pat','min'),max_n=('n_state_pat','max'))
    save(p17.reset_index(),'pruning_17')
    curves=ranking.dropna(subset=['pruned_pct_leads_paired'])
    print('Complete 32',len(curves),curves[['orig_pct_leads_paired','pruned_pct_leads_paired','delta_pct_leads_paired']].median(),(curves.delta_pct_leads_paired>1e-9).sum())
    print('NOMINATIONS',selset.signature.value_counts().to_dict(),flush=True)
if __name__=='__main__':nested()
