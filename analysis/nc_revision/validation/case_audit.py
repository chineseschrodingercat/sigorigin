"""Reconstruct spatial contrast, standardization, measured clinical endpoints, and simulation branches."""
from common import *
from scipy.special import logit,expit
from scipy.optimize import minimize_scalar
from scipy.stats import t
R=SOURCE
def spatial():
    v=pd.read_table(R/'fibroblast_s05_validation/module2_visium_hd_summary.tsv')
    v=v[v.category.isin(['epithelial_singlet','tumor_singlet','non_singlet_or_unclassified'])].copy()
    v['R_recomputed']=np.exp(logit(v.mol_share)-logit(v.library_share))
    np.testing.assert_allclose(v.R_recomputed,v.rel_density,rtol=1e-9)
    np.testing.assert_allclose(v.mol_share,v.category_sig_umi/v.total_sig_umi,rtol=1e-9)
    save(v,'Visium_relative_density')
    gm=pd.read_table(R/'fibroblast_s05_validation/module2_geomx_patient_summary.tsv')
    out=[]
    for (key,s),g in gm.groupby(['mapping_mode','signature']):
        for field in ['median_mean_log2_q3','median_frac_loq','median_midrank_pct']:
            p=g.pivot(index='patient',columns='mask',values=field)
            diff=p['PanCK+']-p['PanCK-']
            for label,dt in [('GEO',diff),('T1',diff[diff.index.str.startswith('T1_')])]:
                if len(dt):out.append(dict(mapping=key,signature=s,field=field,sample=label,**stats(dt)))
    save(pd.DataFrame(out),'GeoMx_summary')
    print(pd.DataFrame(out).query('mapping=="strict_frozen" & sample=="GEO"')[['signature','field','n','n_positive','n_negative','median']].round(4).to_string(index=False))
    x=pd.read_table(R/'Figure_3b_CRC_lineage_shares.tsv')
    check=[]
    for lab,f in [('neutrophil','neutrophil_molecules'),('epithelium','epithelial_molecules')]:
        z='fraction_from_'+lab
        np.testing.assert_allclose(x[z],x[f]/x.panel_molecules,atol=1e-12)
        p=x.pivot(index='patient',columns='assay',values=z)
        check.append(dict(compartment=lab,sc=p.BD_Rhapsody.median(),xenium=p.Xenium.median(),**stats(p.Xenium-p.BD_Rhapsody)))
    save(pd.DataFrame(check),'Xenium_matched');print(pd.DataFrame(check).round(4).to_string(index=False))
    a=pd.read_excel(R/'Figure_1.xlsx',sheet_name='e individual and fg')
    lg1=logit(a.blood_neut_umi_fraction);lg2=logit(a.tumor_neut_umi_fraction)
    b=logit(a.blood_IFN15_share)-lg1;tt=logit(a.tumor_IFN15_share)-lg2
    a['logit_midpoint']=expit((lg1+lg2)/2+b)-expit((lg1+lg2)/2+tt)
    a['tumor_set_to_blood']=a.blood_IFN15_share-expit(lg1+tt)
    np.testing.assert_allclose(a.logit_midpoint,a.IFN15_share_blood_minus_tumor_equal_RNA_fraction,atol=1e-12)
    save(a[['patient','cohort','IFN15_share_blood_minus_tumor','logit_midpoint','tumor_set_to_blood']],'composition_contrast')
    print(a.groupby('cohort')[['IFN15_share_blood_minus_tumor','logit_midpoint','tumor_set_to_blood']].median())
    jk=pd.read_table(R/'Supplementary_Figure_4b_melanoma_pathway.tsv')
    print(jk.loc[jk.genotype=='JAK2 KO',['line','NeutIFN15_delta_derivative','NeutIFN15_delta_parent']])
def reml(y,vi,on_logit):
    k=len(y)
    if on_logit:vi=vi/(y*(1-y))**2;y=logit(y)
    def fit(tau):
        w=1/(vi+tau);mu=np.average(y,weights=w);Q=w@((y-mu)**2)
        return np.log(vi+tau).sum()+np.log(w.sum())+Q,mu,Q,w
    opt=minimize_scalar(lambda tau:fit(tau)[0],bounds=(0,10),method='bounded',options={'xatol':1e-14})
    tau=opt.x if opt.fun<fit(0)[0]-1e-10 else 0
    _,mu,q,w=fit(tau)
    var=max(1,q/(k-1))/sum(w)
    h=t.ppf(.975,k-1)*np.sqrt(var);pi=t.ppf(.975,k-2)*np.sqrt(var+tau)
    vals=np.array([mu,mu-h,mu+h,mu-pi,mu+pi])
    return dict(zip(['pooled','ci_low','ci_high','pi_low','pi_high'],expit(vals) if on_logit else vals))
def clinical():
    d=R/'clinical_and_mechanism_audit/clinical'
    x=pd.read_table(d/'pretreatment_three_patient_scores.tsv',dtype={'patient':str})
    assert len(x)==819 and x.response_class.sum()==239 and not x.duplicated(['patient','study']).any()
    est=[];cols=['Neut_IFN15','IFNg_6','CRC_selective9']
    for st,g in x.groupby('study'):
        a=g.loc[g.response_class==1,cols].to_numpy();b=g.loc[g.response_class==0,cols].to_numpy()
        z=a[:,None]-b[None,:];u=(z>0)+.5*(z==0);auc=u.mean(axis=(0,1))
        cov=np.cov(u.mean(axis=0).T)/len(b)+np.cov(u.mean(axis=1).T)/len(a)
        for name,w in zip(cols+['Neut_IFN15_minus_IFNg_6'],np.vstack([np.eye(3),[1,-1,0]])):
            est.append(dict(study=st,n=len(g),responders=len(a),measure=name,value=auc@w,variance=w@cov@w))
    a=pd.DataFrame(est)
    b=a.merge(pd.read_table(d/'pretreatment_auc_and_paired_differences.tsv'),on=['study','n','responders','measure'],validate='1:1')
    assert len(b)==36 and np.max(abs(b.value_x-b.value_y))<1e-8 and np.max(abs(b.variance_x-b.variance_y))<1e-8
    out=[]
    for rem in ['none',*sorted(a.study.unique())]:
        for k,g in a[a.study!=rem].groupby('measure'):
            out.append(dict(omitted_study=rem,measure=k,**reml(g.value.to_numpy(),g.variance.to_numpy(), 'minus' not in k)))
    out=pd.DataFrame(out);save(a,'clinical_by_study');save(out,'clinical_meta')
    b=out.merge(pd.read_table(d/'pretreatment_random_effects.tsv'),on=['omitted_study','measure'],validate='1:1')
    print('Recalculated',len(b),max(np.max(abs(b[z+'_x']-b[z+'_y'])) for z in ['pooled','ci_low','ci_high','pi_low','pi_high']))
    assert len(b)==40 and max(np.max(abs(b[z+'_x']-b[z+'_y'])) for z in ['pooled','ci_low','ci_high','pi_low','pi_high'])<2e-6
    print(out.head(4).round(6).to_string(index=False))
def simulations():
    d=pd.read_table(R/'open_group_simulation/open_group_runs.tsv')
    obs=d.query('draw=="observed"')
    save(obs,'simulation_pathways')
    v=d.query('level=="bulk" and dispersion=="estimate"')
    print('Group',len(v),rho(v.z_fixed,v.auc_NeutIFN15),v.z_fixed.min(),v.z_fixed.max())
    for p in ['fixed_bulk_auc','auc_NeutIFN15']:
        z=v[v.analysis=='permutation'][p]
        print('270 branch permutations, min max',p,z.min(),z.max(),(abs(z-.5)>=.4).sum())
    e=pd.read_table(R/'clinical_pancohort_benchmark/multimethod_permutations.tsv')
    save(e.groupby(['method','dispersion','arm']).auc.agg(n='size',extreme=lambda a:int(((a>=.90)|(a<=.1)).sum()),vmin='min',vmax='max').reset_index(),'permutation_paths')
    u=tab('expanded_multisig_group_sim_32seeds')
    for key in ['lg_est_se_indep','nb_est_cv_indep']:
        print(key,len(u),(u[key]>=.9).sum(),(u[key]<=.1).sum())
    res=pd.read_table(R/'clinical_and_mechanism_audit/mechanism/dependence_observed.tsv')
    summ=res.groupby(['dispersion','arm']).auc.agg(['size','median','min','max'])
    print(summ.round(4));save(summ.reset_index(),'simulation_32_seeds')
if __name__=='__main__':
 spatial();clinical();simulations()
