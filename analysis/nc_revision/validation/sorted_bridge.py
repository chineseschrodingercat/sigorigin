"""Paired sorted-vs-parenchymal compartments. Report separately from tracking in whole samples."""
from common import *
import re,collections,hashlib
from scipy.stats import rankdata
def audit_sources(fs):
 rows=[]
 for f in fs:
    rows.append(dict(file=str(f.relative_to(ROOT)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
 return rows
def lung():
 p=ROOT/'archive/original_layout/phase3/score_bridge'
 f=p/'GSE111907_processed_data.txt.gz';g=p/'GSE111907_samples.soft'
 mat=pd.read_csv(f,sep='\t',index_col=0).filter(regex=r'^T\d+_',axis=1)
 assert mat.index.is_unique
 lookup={'Malignant':'Ep','Fibroblast':'CD10','Endothelial':'CD31','Pan immune':'CD45','Bulk':'Bulk'}
 exp=collections.Counter()
 for s in g.read_text(encoding='utf-8').split('^SAMPLE = ')[1:]:
    pid=re.search(r'!Sample_characteristics_ch1 = patient id: ([^\n]+)',s)[1]
    label=re.search(r'!Sample_characteristics_ch1 = population: ([^\n]+)',s)[1]
    if label in lookup:exp[pid,lookup[label]]+=1
 cg=pd.DataFrame([re.fullmatch(r'(T\d+)_(Ep|CD10|CD31|CD45|Bulk)(?:_rerun(\d+))?',c).groups() for c in mat.columns],columns=['patient','gate','run'],index=mat.columns)
 assert collections.Counter(zip(cg.patient,cg.gate))==exp
 z=cg.groupby(['patient','gate']).size().unstack(fill_value=0)
 pids=z.index[(z>0).all(axis=1)]
 assert len(pids)==26
 print('GSE111907',mat.shape,len(z),len(pids))
 save(cg.assign(selected=cg.patient.isin(pids)).reset_index(names='library'),'GSE111907_eligibility')
 out={}
 for mode in ['rank','log']:
    r=score(mat,mode).join(cg[['patient','gate']]).groupby(['patient','gate']).mean()
    out[mode]={gate:r.xs(gate,level='gate').loc[pids] for gate in z.columns}
 return out,mat.index,audit_sources([f,g])
def ucsf():
 p=ROOT/'data/original_inputs/phase2/external/tumor_bulk_sources'
 files={c:next(p.glob('GSE184398_pancan_all_pc_genes_'+c+'_TPM*gz')) for c in ['Tcell','Treg','Myeloid','Live','tumor_epcam']}
 x={c:pd.read_csv(f,sep='\t',index_col=0) for c,f in files.items()}
 x={c:a[a.index.notna()&~a.index.duplicated(keep=False)] for c,a in x.items()}
 genes=sorted(set.intersection(*(set(a.index) for a in x.values())))
 alls=sorted(set.union(*(set(a.columns) for a in x.values())))
 tab=pd.DataFrame({c:pd.Index(alls).isin(a.columns) for c,a in x.items()},index=alls)
 tab['complete']=tab.all(axis=1)
 ids=tab.index.to_series().str.extract(r'^(IPI[A-Z]+\d+)\.T(\d+)$')
 assert ids.notna().all().all()
 tab['patient']=ids[0];tab['lesion']=ids[1].astype(int)
 picked=tab[tab.complete].sort_values(['patient','lesion']).drop_duplicates('patient')
 tab['selected']=tab.index.isin(picked.index)
 assert len(picked)==92 and picked.patient.is_unique
 save(tab.reset_index(names='aliquot'),'GSE184398_eligibility')
 print('GSE184398',len(genes),len(tab),tab.complete.sum(),len(picked))
 out={}
 for mode in ['rank','log']:
    out[mode]={c:score(a.loc[genes,picked.index],mode).set_axis(picked.patient.to_numpy(),axis=0) for c,a in x.items()}
 return out,pd.Index(genes),audit_sources(files.values())
def rho_controlled(x,y,grp):
 # Spearman on per-gene (panel score) ranks, within-cancer fixed intercepts.
 a=pd.DataFrame(rankdata(x,axis=0));b=pd.DataFrame(rankdata(y,axis=0))
 return corr_vec((a-a.groupby(grp).transform('mean')).to_numpy(),(b-b.groupby(grp).transform('mean')).to_numpy(),False)
def compare(tag,m,all_gates,genes):
 if tag=='GSE111907':
    bulk=all_gates['Bulk'];epi=all_gates['Ep']
    target={c:all_gates['CD45'] for c in ['T_NK','myeloid','B','Neutrophil']}
 else:
    bulk=all_gates['Live'];epi=all_gates['tumor_epcam']
    target={'T_NK':(all_gates['Tcell']+all_gates['Treg'])/2,'myeloid':all_gates['Myeloid']}
 relevant=meta.loc[meta.named_parent.isin(target)&meta.design_type.isin([I,H])].index.intersection(bulk.columns)
 t=pd.DataFrame({s:target[meta.loc[s,'named_parent']][s] for s in relevant})
 b,e=bulk[relevant],epi[relevant]
 assert t.index.equals(e.index) and t.columns.equals(b.columns) and t.notna().all().all()
 sub=meta.loc[relevant,['named_parent','design_type','n_genes','primary_study_unit']].copy()
 sub['n_matched']=[len(genes.intersection(members[s])) for s in relevant]
 for label,u,v in [('paired',t,e),('bulk_target',b,t),('bulk_epi',b,e)]:
    sub['median_'+label]=(u-v).median()
    sub['rho_'+label]=corr_vec(u.to_numpy(),v.to_numpy())
    if tag=='GSE184398':
        group=u.index.str.replace(r'\d+$','',regex=True).to_numpy()
        sub['adjusted_rho_'+label]=rho_controlled(u,v,group)
    else:sub['adjusted_rho_'+label]=sub['rho_'+label]
 sub['rhodiff']=sub['rho_bulk_target']-sub['rho_bulk_epi']
 sub['rhodiff_adj']=sub['adjusted_rho_bulk_target']-sub['adjusted_rho_bulk_epi']
 save(sub.reset_index(),tag+'_'+m+'_bylist')
 dif=t-e;save(dif.reset_index(names='patient'),tag+'_'+m+'_target_epi')
 rows=[];trace=[];out={}
 for name,panels in [('all',relevant),*[(p,sub.index[sub.named_parent==p]) for p in target],('coverage80',sub.index[sub.n_matched>=.8*sub.n_genes]),('exclude3CA',sub.index[~sub.index.str.startswith('3CA_')]),('exclude_neutrophil',sub.index[sub.named_parent!='Neutrophil'])]:
    ii=panels[sub.loc[panels].design_type==I];hh=panels[sub.loc[panels].design_type==H]
    d1=dif[ii].median(axis=1);d2=dif[hh].median(axis=1)
    y=stats(d1-d2)
    rows.append(dict(tag=tag,metric=m,subset=name,n_I=len(ii),n_H=len(hh),identity=d1.median(),shared=d2.median(),**y))
    out[name+'_identity']=d1;out[name+'_shared']=d2;out[name+'_delta']=d1-d2
    for field in ['rho_bulk_target','rho_bulk_epi','rhodiff','rhodiff_adj','adjusted_rho_bulk_target','adjusted_rho_bulk_epi']:
        trace.append(dict(tag=tag,metric=m,subset=name,quantity=field,identity=sub.loc[ii,field].median(),shared=sub.loc[hh,field].median(),n_I=len(ii),n_H=len(hh)))
 for s in [f5,f3,tg,'NeutIFN-15']:
    if tag=='GSE111907':
        d=epi[s]-all_gates['CD10' if s!='NeutIFN-15' else 'CD45'][s]
        out['epi_minus_sorted_'+s]=d
        rows.append(dict(tag=tag,metric=m,subset='epi_minus_sorted_'+s,**stats(d)))
 if tag=='GSE184398':
    for key,x in [('Tcell',all_gates['Tcell']),('Treg',all_gates['Treg'])]:
        keys=sub[sub.named_parent=='T_NK']
        delta=(x-epi)[keys.index]
        d1=delta.loc[:,keys.design_type==I].median(axis=1);d2=delta.loc[:,keys.design_type==H].median(axis=1)
        rows.append(dict(tag=tag,metric=m,subset=key,identity=d1.median(),shared=d2.median(),**stats(d1-d2)))
    tc=pd.DataFrame(out)
    tc['cancer']=tc.index.str.replace(r'\d+$','',regex=True)
    tt=tc.groupby('cancer').median()
    tt['n']=tc.groupby('cancer').size()
    save(tt.reset_index(),tag+'_'+m+'_bycancer')
 save(pd.DataFrame(out).reset_index(names='patient'),tag+'_'+m+'_contrasts')
 if m=='rank':
    print(pd.DataFrame(rows)[['subset','n','n_positive','n_I','n_H','identity','shared','median','boot_lo','boot_hi']].round(4).to_string(index=False))
    print(pd.DataFrame(trace).query('subset=="all"').round(3).to_string(index=False))
 return rows,trace
if __name__=='__main__':
 rows=[];trace=[];files=[]
 for tag,func in [('GSE111907',lung),('GSE184398',ucsf)]:
    outs,genes,fs=func();files+=fs
    for m,gates in outs.items():
        r,t=compare(tag,m,gates,genes);rows+=r;trace+=t
 save(pd.DataFrame(rows),'FACS_summary');save(pd.DataFrame(trace),'FACS_tracking')
 save(pd.DataFrame(files),'FACS_sources')
