from common import *
import gzip, csv, re
def accession(tag):
 dr=D/tag;rec=[]
 for f in sorted(dr.glob('*series*gz')):
  rows=[r for r in csv.reader(gzip.open(f,'rt'),delimiter='\t') if r and r[0] in ('!Sample_title','!Sample_geo_accession','!Sample_characteristics_ch1')]
  assert rows[0][0]=='!Sample_title' and rows[1][0]=='!Sample_geo_accession'
  for name,gsm,*attrs in zip(*(r[1:] for r in rows),strict=True):
   z={k.replace(' ','_'):v for k,v in (a.split(': ',1) for a in attrs)}
   rec.append(dict(title=name,gsm=gsm,platform=f.name.split('-')[1].split('_')[0],**z))
 data=pd.DataFrame(rec).set_index('title')
 assert data.index.is_unique and data.gsm.is_unique
 a=pd.read_csv(next(dr.glob('*Counts*gz')),sep='\t',index_col=0,keep_default_na=False)
 print(tag,a.shape,data.shape,'missing in counts',len(set(data.index)-set(a.columns)),'extra counts',len(set(a.columns)-set(data.index)),'gene duplicates',a.index.duplicated().sum(),flush=True)
 assert np.isfinite(a.to_numpy()).all() and a.min().min()>=0
 a=a.groupby(level=0,sort=False).sum()
 data['in_counts']=data.index.isin(a)
 save(data.reset_index(),tag+'_crosswalk')
 print(data.groupby(['group' if 'group' in data else 'library','compartment','platform']).size().to_dict())
 keep=data.loc[data.in_counts & data.compartment.isin(['Epithelium','Stroma'])].copy()
 if 'group' in keep:keep=keep[keep.group=='Primary']
 if 'library' in keep:keep=keep[keep.library=='NuGEN']
 kt=keep.groupby(['patient_id','compartment']).size().unstack(fill_value=0)
 print('by patient',kt.value_counts().to_dict())
 ids=kt[(kt>0).all(axis=1)].index
 out=keep[keep.patient_id.isin(ids)]
 print('complete',len(ids),len(out),'multi',kt.loc[ids][kt.loc[ids].max(axis=1)>1].index.tolist())
 print('same_platform_pairs',out.groupby('patient_id').platform.nunique().eq(1).sum())
 save(out.reset_index(),tag+'_included')
 return a.loc[:,out.index],out
def pair_delta(scores,md):
 x=scores.join(md[['patient_id','compartment']],how='inner',validate='one_to_one').groupby(['patient_id','compartment']).mean()
 return x.xs('Epithelium',level=1)-x.xs('Stroma',level=1)
def run(tag):
 x,md=accession(tag)
 pat=patient_table()
 train=pat[pat.cancer!='PDAC'].copy()
 pred=train.leading_lineage.eq('epithelial').groupby(train.signature).mean()
 den=meta[meta.named_parent!='epithelial'].index
 records=[];assoc=[];rps=[]
 commonplatform=md.groupby('patient_id').platform.nunique().eq(1)
 for metric in ['rank','logCPM','detection']:
  scores=score(x,metric)
  dx=pair_delta(scores,md)
  multi=md.groupby(['patient_id','compartment']).size().groupby(level=0).max()
  test=dx.copy()
  test['S05-S03']=dx[f5]-dx[f3]
  test['S05-TBRS']=dx[f5]-dx[tg]
  test['Expected joint polarity']=((dx[f5]>0)&(dx[f3]<0)).astype(int)
  save(test.reset_index(),tag+'_'+metric+'_patient')
  for s in [f5,f3,tg,'S05-S03','S05-TBRS','Expected joint polarity','NeutIFN-15']:
   z=stats(test[s])
   if s=='Expected joint polarity':z['p_sign']=np.nan
   if metric!='detection':print(metric,s,z['n_positive'],z['n_negative'],np.round([z['median'],z['boot_lo'],z['boot_hi']],4))
   records.append(dict(measure=metric,contrast=s,**z))
   for subset,vals in [('platform_matched',test[commonplatform]),('one_per_compartment',test[multi.eq(1)])]:
    if len(vals) and s in (f5,f3,tg,'S05-S03'):records.append(dict(measure=metric+'_'+subset,contrast=s,**stats(vals[s])))
  cov=members.map(lambda gl:sum(g in x.index for g in gl))
  zz=meta[['named_parent','design_type','n_genes','primary_study_unit']].copy()
  zz['n_assayed']=cov;zz['nonPDAC_epi_rate']=pred;zz['median_polarity']=dx.median();zz['n_epi_higher']=dx.gt(0).sum();zz['n_pairs']=dx.count()
  save(zz.reset_index(),tag+'_'+metric+'_signature')
  for subset,w in [('non_epi',den),('non_epi_excl_neut',den[meta.loc[den].named_parent!='Neutrophil']),('non_epi_high_cov',den[(zz.n_assayed/zz.n_genes).loc[den]>=.8])]:
   w=w.intersection(dx.columns); obs=rho(dx[w].median(),pred[w])
   rng=np.random.default_rng(20261211)
   arr=dx[w].to_numpy()
   boot=np.concatenate([corr_vec(np.median(arr[rng.integers(0,len(arr),size=(50,len(arr)))],axis=1).T,pred[w].to_numpy()[:,None]) for _ in range(40)])
   loo=[rho(v.median_polarity,v.nonPDAC_epi_rate) for u in zz.loc[w].primary_study_unit.unique() if len(v:=zz.loc[w][zz.loc[w].primary_study_unit!=u])>1]
   assoc.append(dict(metric=metric,subset=subset,n_lists=len(w),rho=obs,patient_lo=ci(boot)[0],patient_hi=ci(boot)[1],leave_study_min=min(loo),leave_study_max=max(loo)))
   if subset=='non_epi':print(assoc[-1])
  for s in [f5,f3,tg]:
   gl=[g for g in members[s] if g in x.index]
   if metric=='rank':print(s,'coverage',len(gl),'of',len(members[s]))
   y={'rank':lambda:x.loc[gl].apply(lambda col:col), 'logCPM':lambda:np.log2(1+x.loc[gl].div(x.sum())*1e6),'detection':lambda:x.loc[gl].gt(0).astype(float)}[metric]()
   if metric=='rank':y=x.rank(pct=True).loc[gl]
   ds=pair_delta(y.T,md)
   np.testing.assert_allclose(ds.mean(axis=1),dx[s],atol=1e-12)
   for g in gl:
    smaller=ds.drop(columns=g).mean(axis=1)
    rps.append(dict(metric=metric,signature=s,omitted=g,single_gene_median=ds[g].median(),remaining_median=smaller.median(),n_pos=(smaller>0).sum()))
 save(pd.DataFrame(records),tag+'_key');save(pd.DataFrame(assoc),tag+'_generalization');save(pd.DataFrame(rps),tag+'_loo_gene')
if __name__=='__main__':
 import sys
 for t in sys.argv[1:]:run(t)
