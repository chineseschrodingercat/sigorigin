from common import *
import sys,warnings
from sklearn.metrics import roc_auc_score
from transfer import auc, formula
def run():
 pat=patient_table()
 sl=[c for c in pat if c.startswith('sh_')]
 y=pat[sl].to_numpy()
 assert np.allclose(y.sum(axis=1),1,atol=1e-10)
 v=np.sort(y,axis=1)
 pat['leader_gap']=v[:,-1]-v[:,-2]
 pat['competitor']=np.where(pat.parent_leads,v[:,-2],v[:,-1])
 pat['parent_gap']=pat.parent_score_share-pat.competitor
 pat['rank_majority']=pat.parent_score_share>.5
 pat['rna_majority']=pat.parent_mol_share>.5
 pat['near_tie']=(pat.leader_gap<.05)
 pat['eligible']=(pat.named_parent!='Neutrophil')|pat.cancer.isin(['CRC','PDAC','NSCLC','HNSCC'])
 eligible=pat[pat.eligible]
 a=eligible.groupby('signature').agg(rank_lead=('parent_leads','mean'),rank_maj=('rank_majority','mean'),mol_maj=('rna_majority','mean'),gap=('parent_gap','median'),tie=('near_tie','mean'),n=('patient','size'),pooled_rna=('parent_mol_share','median')).join(meta[['design_type','named_parent','primary_study_unit']])
 np.testing.assert_allclose(a.rank_lead*100,tab('master_141sigs_multimodal_audit').set_index('signature').loc[a.index,'pct_parent_leads'])
 save(a.reset_index(),'library_endpoints')
 grouped=a.groupby('design_type')[['rank_lead','rank_maj','mol_maj','gap','tie']].median()
 save(grouped.reset_index(),'class_endpoints')
 print('CLASS',grouped.round(4))
 tr=tab('loco_with_bulk_fhat_and_medratio')
 h=pat.groupby(['signature','cancer']).agg(lead=('parent_leads','mean'),rankmaj=('rank_majority','mean'),rnamaj=('rna_majority','mean'),margin=('parent_gap','median'),decisive=('parent_gap',lambda x:(x>=.05).mean()),clear=('parent_gap',lambda x:(x>=.10).mean()),n=('patient','size')).reset_index()
 df=tr.merge(h,left_on=['signature','held_out_cancer'],right_on=['signature','cancer'],validate='1:1')
 np.testing.assert_allclose(df.lead,df.true_pct_leads)
 save(df,'LOCO_three_endpoints')
 rec=[]
 for name,t in [('all',df),('gran_eligible',df[df.eligible_granulocyte]),('shared',df[df.design_type==H]),('identity',df[df.design_type==I]),('exclude_parenchyma',df[df.named_parent!='epithelial'])]:
    for tier,x in t.groupby('tl_exact'):
        rec.append(dict(subset=name,tier=tier,n=len(x),lead=(x.lead>=.5).sum(),majority=(x.rankmaj>=.5).sum(),molecule_majority=(x.rnamaj>=.5).sum(),margin_med=x.margin.median(),lead_5pp=(x.decisive>=.5).sum(),lead_10pp=(x.clear>=.5).sum()))
 save(pd.DataFrame(rec),'LOCO_tier_summary')
 print(pd.DataFrame(rec).query('tier=="GREEN"').to_string(index=False))
 print('Primary',len(pat),np.isfinite(pat.parent_rel_density).sum(),(pat.parent_rel_density==0).sum(),pat.parent_rna_fraction.eq(0).sum(),pat.parent_mol_share.eq(1).sum())
 print('eligible med',len(eligible),a.n.min(),a.n.max())
 z=np.load(S/'bootstrap_inputs.npz',allow_pickle=False)
 k=z['keys']; sigs=z['sigs'].tolist(); par=z['parent'];lead=z['leads'];f=z['f']
 csorted=sorted(set(k[:,0]));fmeta=pd.MultiIndex.from_product([csorted,sigs],names=['held_out_cancer','signature'])
 e=tr.set_index(['held_out_cancer','signature']).loc[fmeta]
 R=e.R_train_sigorigin.to_numpy(); prior=e.tr_bal_leads_univ.to_numpy()
 rng=np.random.default_rng(20261212)
 left=[];right=[]
 for b in range(1000):
    x=[];t=[]
    for c in csorted:
        ids=rng.permutation(np.where(k[:,0]==c)[0]);n=len(ids)//2
        x.append(ids[:n]);t.append(ids[-n:])
    left.append(x);right.append(t)
 def comb(lists,fun):
    return np.concatenate([fun(np.stack(x)) for x in zip(*lists)],axis=1)
 with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    test=comb(right,lambda i:np.nanmean(lead[i],axis=1))
 y=test>=.5
 print('empty test labels any across splits',np.isnan(test).sum())
 d1=formula(R,comb(left,lambda i:np.median(f[i],axis=1)[:,par]))
 d2=formula(R,comb(right,lambda i:np.median(f[i],axis=1)[:,par]))
 rs=[];split=pd.DataFrame(dict(draw=np.arange(1,len(y)+1)))
 for name,mask in [('all',np.ones(len(e),bool)),('switchers',e.is_prospective_train8_switcher.to_numpy(bool)),('gran_eligible',e.eligible_granulocyte.to_numpy(bool)),('no_neut',e.named_parent.ne('Neutrophil').to_numpy())]:
    a1=auc(y[:,mask],d1[:,mask]);a2=auc(y[:,mask],d2[:,mask]);a0=auc(y[:,mask],prior[mask])
    for metric,v in [('disjoint',a1),('same',a2),('prior',a0),('disjoint-prior',a1-a0),('same-prior',a2-a0)]:
        split[name+'_'+metric]=v
        rs.append(dict(subset=name,measure=metric,n_pairs=mask.sum(),draws=len(v),median=np.median(v),q025=ci(v)[0],q975=ci(v)[1],fraction_positive=(v>0).mean()))
 # No test label imputation in sensitivity where an entire validation half has no score.
 if np.isnan(test).sum():
    for metric,v in [('disjoint',d1),('same',d2),('prior',np.broadcast_to(prior,test.shape))]:
        a=np.array([auc(y[i,mask],v[i,mask]) for i,mask in enumerate(np.isfinite(test))])
        rs.append(dict(subset='all_finite_only',measure=metric,draws=len(a),median=np.median(a),q025=ci(a)[0],q975=ci(a)[1],fraction_positive=(a>0).mean()))
 save(split,'split_1000_raw');save(pd.DataFrame(rs),'split_1000')
 print(pd.DataFrame(rs).iloc[:5].to_string(index=False))
 pairs=[]
 for train,tgt in [('NSCLC','NSCLC_Salcher'),('NSCLC_Salcher','NSCLC')]:
    x=e.loc['NSCLC']
    te=k[:,1]==tgt;de=k[:,1]==train
    gt=np.nanmean(lead[te],axis=0)>=.5
    ext=formula(x.R_train_sigorigin.to_numpy(),np.median(f[de],axis=0)[par])
    pairs.append(dict(from_cohort=train,to_cohort=tgt,n_composition=de.sum(),n_scored=te.sum(),disjoint_auc=auc(gt,ext),prior_auc=auc(gt,x.tr_bal_leads_univ.to_numpy())))
 # truly separate author annotated material for the new CRC, NSCLC cohorts
 for tag,cancer in [('GSE144735','CRC'),('GSE131907','NSCLC')]:
    xx=pd.read_table(O/(tag+'_validation.tsv')).set_index('signature')
    ref=e.loc[cancer].reindex(xx.index)
    for fm,to,y_eval,score in [('original',tag,xx.faithful,ref.share_hat_exact),(tag,'original',ref.true_faithful_ge50,xx.pred_exact)]:
        assert np.allclose(xx.R,ref.R_train_sigorigin,atol=1e-10)
        assert np.allclose(xx.prior,ref.tr_bal_leads_univ,atol=1e-10)
        norig=int((k[:,0]==cancer).sum());nextt=int(xx.n_eval.max())
        pairs.append(dict(from_cohort=fm,to_cohort=to,cancer=cancer,n_composition=norig if fm=='original' else nextt,n_scored=nextt if fm=='original' else norig,n_sigs=len(xx),disjoint_auc=auc(y_eval,score),prior_auc=auc(y_eval,xx.prior)))
 save(pd.DataFrame(pairs),'cross_cohort');print(pd.DataFrame(pairs).round(4).to_string(index=False))
 # perturb once per cancer x lineage. Retain the two structures separately as a diagnostic.
 zrows=[]
 for sd in [1.5,2.0]:
    for mode in ['cancer_lineage','independent_list']:
        rg=np.random.default_rng(20261211)
        base_f=e.f_exact.to_numpy()
        id_group=np.repeat(np.arange(9),len(par))*7+np.tile(par,9)
        if mode=='independent_list':id_group=np.arange(len(e))
        jitter=rg.normal(0,np.log(sd),size=(200,int(id_group.max()+1)))[:,id_group]
        fp=np.clip(base_f*np.exp(jitter),0,1)
        vv=auc(e.true_faithful_ge50.to_numpy(),formula(R,fp))
        zrows.extend([dict(perturbation=mode,sd_factor=sd,draw=i+1,auc=a) for i,a in enumerate(vv)])
 noise=pd.DataFrame(zrows)
 save(noise,'noise200');print(noise.groupby(['perturbation','sd_factor']).auc.agg(['mean','std']))
if __name__=='__main__':run()
