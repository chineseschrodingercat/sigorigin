from common import *
from scipy.stats import binomtest,rankdata
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
def vals(d):
 a=d[d.design_type==I];b=d[d.design_type==H]
 return dict(n_identity=len(a),n_shared=len(b),n_source=d.primary_study_unit.nunique(),
    lead_I=a.rank_lead.median(),lead_H=b.rank_lead.median(),gap=a.rank_lead.median()-b.rank_lead.median(),
    covariance_I=a.target_linear.median(),covariance_H=b.target_linear.median(),majority_I=a.rank_maj.median(),majority_H=b.rank_maj.median(),
    rank_between_I=a.target_pair.median(),rank_between_H=b.target_pair.median())
def cluster(x,tau,metric='Jaccard'):
 d=np.eye(len(x));sets=[set(members[s]) for s in x.signature]
 for i,a in enumerate(sets):
    for j in range(i):
        b=sets[j]
        val=len(a&b)/(len(a|b) if metric=='Jaccard' else min(len(a),len(b)))
        d[i,j]=d[j,i]=val
 nc,lab=connected_components(csr_matrix(d>=tau),directed=False)
 q=x.assign(family=lab)
 h=q.groupby(['design_type','family']).rank_lead.median().reset_index()
 return dict(metric=metric,cut=tau,connected=nc,mixed=(q.groupby('family').design_type.nunique()>1).sum(),maxsize=q.groupby('family').size().max(),**{k:v for k,v in h.groupby('design_type').rank_lead.median().items()})
def run():
 z=pd.read_table(O/'design_verified_141.tsv').set_index('signature')
 a=pd.read_table(O/'library_endpoints.tsv').set_index('signature')
 t=pd.read_table(O/'rank_partition_eight.tsv').set_index('signature')
 a=a.join(z[['program_family','source_family','retrieval','recorded_symbols','negative_screen_status']]).join(t[['target_pair','target_linear','target_zero']])
 a=a[a.design_type.isin([I,H])].reset_index()
 ext=a[a.primary_study_unit!='Study_curated_control']
 validp=['B','stroma','myeloid','T_NK']
 obs=[]
 for tag,d in [('base',a),('publication_only',ext),('no_3CA',a[~a.signature.str.startswith('3CA_')]),('no_3CA_Chu_NeuMap',a[~a.signature.str.startswith(('3CA_','Chu2023_','NeuMap_'))]),('no_neut',a[a.named_parent!='Neutrophil']),('common_4parents',a[a.named_parent.isin(validp)]),('primary_supp_or_repo',a[a.retrieval=='Primary_study_supplementary_or_repo']),('named_four_families_plus_identity',a[(a.design_type==I)|(a.program_family!='Other annotated biology')]),('source_markers_not_subsets',a[~a.signature.str.startswith(('Chu2023_','NeuMap_','Leader2021_','Chakravarthy2018_'))])]:
    obs.append(dict(subset=tag,**vals(d)))
 for par,d in ext.groupby('named_parent'):
    if d.design_type.nunique()==2:obs.append(dict(subset='lineage_'+par,**vals(d)))
 for key,d in a[a.design_type==H].groupby('program_family'):
    obs.append(dict(subset='shared_family_'+key,**vals(pd.concat([a[a.design_type==I],d]))))
 save(pd.DataFrame(obs),'study_sensitivity')
 print(pd.DataFrame(obs)[['subset','n_identity','n_shared','lead_I','lead_H','gap']].round(3).to_string(index=False))
 b=ext.groupby(['primary_study_unit','named_parent','design_type']).rank_lead.agg(['median','size']).unstack('design_type').dropna().reset_index()
 b.columns=['unit','parent','identity','shared','n_id','n_shared']
 b['contrast']=b.identity-b.shared
 save(b,'within_study_lineage')
 by=b.groupby('unit').contrast.median()
 assert len(b)==12 and len(by)==6 and (by>0).all()
 print('study medians',by.round(4).to_dict(),'sign',binomtest((by>0).sum(),len(by)).pvalue)
 q=ext.groupby(['primary_study_unit','design_type']).rank_lead.median().unstack().reindex(catalog[catalog.primary_study_unit!='Study_curated_control'].primary_study_unit.unique())
 print('observed studies by class',q.notna().sum().to_dict())
 rng=np.random.default_rng(20261211)
 order=rng.integers(0,len(q),(10000,len(q)))
 x=q[I].to_numpy()[order];y=q[H].to_numpy()[order]
 p=np.nanmedian(x,axis=1);v=np.nanmedian(y,axis=1)
 draws=pd.DataFrame(dict(draw=np.arange(len(p)),identity=p,shared=v,gap=p-v))
 save(draws,'study_cluster_draws')
 out=[]
 for field,point,vv in [('identity',q[I].median(),p),('shared',q[H].median(),v),('gap',q[I].median()-q[H].median(),p-v),('matched6',by.median(),np.median(rng.choice(by.to_numpy(),size=(10000,6)),axis=1))]:
    lo,hi=ci(vv)
    out.append(dict(effect=field,point=point,lo=lo,hi=hi,nfinite=np.isfinite(vv).sum()))
 save(pd.DataFrame(out),'study_cluster_summary');print(pd.DataFrame(out).to_string(index=False))
 fam=pd.DataFrame([cluster(a,t,kind) for kind in ['Jaccard','overlap'] for t in [.25,.50,.75,.90]])
 save(fam,'study_families');print(fam.round(4).to_string(index=False))
 # Check all 24 study deletions exactly.
 ls=[]
 for study in q.index:
    ss=ext[ext.primary_study_unit!=study]
    ls.append(dict(excluded=study,**vals(ss)))
 got=pd.DataFrame(ls).sort_values('excluded')
 exp=tab('loso_24_published_studies').sort_values('omitted_study')
 assert np.allclose(got.gap.to_numpy()*100,exp.gap_pp.to_numpy())
 save(got,'study_leave_one')
 print('range',min(d['gap'] for d in ls),max(d['gap'] for d in ls))
if __name__=='__main__':run()
