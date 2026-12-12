"""Recalculate patient scores from archived measurements, all writes in qa/clinical_replay or results.
Decision 15 refers to the supplied complete/nonconstant filter. The exact code is maximum > minimum, no additional MAD filter.
"""
from common import *
import importlib.util as util,sys,os,shutil,hashlib,gseapy
from case_audit import reml
from sklearn.metrics import roc_auc_score
main=REPO/'analysis';w=Q/'clinical_replay';w.mkdir(exist_ok=True)
os.environ['NEUTIFN_DATA']=str(ROOT/'data')
spec=util.spec_from_file_location('gs_sandbox',main/'clinical_and_mechanism_audit/clinical/score_crc9.py')
mod=util.module_from_spec(spec);spec.loader.exec_module(mod)
assert mod.RAW==ROOT/'data/clinical_reanalysis/raw'
mod.OUT=w;mod.cohorts.OUT=w;mod.cohorts.RAW=mod.RAW
shutil.copyfile(ROOT/'data/clinical_reanalysis/Zhao_timing.tsv',w/'Zhao_timing.tsv')
original=mod.gsva
scores=[];current=None;detail=[];trace=[]
def intercepted(matrix,kernel='Gaussian',sets=mod.SETS):
    active=matrix.loc[matrix.max(axis=1)>matrix.min(axis=1)]
    assert active.notna().all().all()
    y=original(matrix,kernel,sets)
    if not (current=='Van Allen' and 'CRC_selective9' in sets):
        t=active.rank(pct=True,axis=0,method='average')
        rankscore=pd.DataFrame({nm:t.loc[genes].mean(axis=0) for nm,genes in mod.cohorts.SETS.items()})
        assert rankscore.index.is_unique and set(y.index)==set(rankscore.index)
        scores.append((current,rankscore,len(active),active.shape[1]))
    return y
def raw_replay():
    global current
    print('version',gseapy.__version__,flush=True)
    cur=SOURCE/'clinical_and_mechanism_audit/clinical'
    z=pd.read_table(cur/'pretreatment_three_patient_scores.tsv',dtype={'patient':str})
    assert len(z)==819 and z.response_class.sum()==239 and not z.duplicated(['patient','study']).any()
    keys=z.assign(k=z.sample_keys.str.split('|')).explode('k')
    assert len(keys)==820 and keys.k.is_unique
    print('samples',len(keys),'records',len(z),'nonunique across studies',z.patient.duplicated().sum())
    mod.gsva=intercepted
    detailed=[]
    for study,m in z.groupby('study',sort=False):
        current=study
        print('replay',study,len(m),flush=True)
        if study=='Mariathasan':
            pheno=pd.read_table(mod.RAW/'IMvigor_348_observed_GSVA.tsv',dtype={'patient':str})
            pheno['response_class']=pheno.source_response.map({'CR':1,'PR':1,'SD':0,'PD':0})
            t=pheno[pheno.response_class.notna()].set_index('patient')
            study_map=t[['response_class','sample']].rename(columns={'sample':'sample_keys'})
        else:
            expr,flow=(mod.cohorts.tiger_input(study,'PRE') if study in mod.cohorts.TIGER else mod.cohorts.cbio_input(study))
            flow=flow[flow.reason.eq('eligible')&flow['sample'].isin(expr.columns)]
            assert flow['sample'].is_unique and flow.patient.notna().all()
            assert flow.groupby('patient').response_class.nunique(dropna=False).max()==1
            study_map=flow.groupby('patient').agg(response_class=('response_class','first'),sample_keys=('sample','|'.join))
            study_map=study_map[study_map.response_class.notna()]
            del expr
        study_map.index=study_map.index.astype(str)
        assert study_map.index.is_unique and set(m.patient)==set(study_map.index)
        mm=m.set_index('patient')
        check=study_map.reindex(mm.index)
        assert np.array_equal(mm.response_class,check.response_class) and mm.sample_keys.eq(check.sample_keys).all()
        vals=mod.study_scores(study).reindex(mm.index)
        assert vals.notna().all().all()
        name,rr,ng,nfit=scores[-1];assert name==study
        if study=='Mariathasan':
            rr=rr.loc[mm.sample_keys].set_axis(mm.index)
        else:rr=rr.loc[mm.index]
        out=mm.copy()
        for lbl in mod.SETS:
            delta=np.max(np.abs(vals[lbl]-mm[lbl]))
            detail.append(dict(study=study,measure=lbl,eligible=len(mm),nfit_main=nfit,genes_main=ng,labels_and_specimens_match=True,strongest_difference=delta,auc_gsva=roc_auc_score(mm.response_class,vals[lbl]),auc_archived=roc_auc_score(mm.response_class,mm[lbl]),auc_rank=roc_auc_score(mm.response_class,rr[lbl]) if lbl in rr else np.nan,rho_rank_gsva=rho(rr[lbl],vals[lbl]) if lbl in rr else np.nan))
            out[lbl]=vals[lbl]
            if lbl in rr:out[lbl+'_rank']=rr[lbl]
        detailed.append(out.reset_index())
        save(pd.DataFrame(detail),'clinical_rerun_match')
    allscores=pd.concat(detailed,ignore_index=True)
    save(allscores,'clinical_rerun_scores')
    print('maxima',pd.DataFrame(detail).groupby('measure').strongest_difference.max().to_dict())
    return allscores
def metrics(d):
    rows=[];meta=[]
    for study,q in d.groupby('study'):
        names=['Neut_IFN15','IFNg_6','Neut_IFN15_rank','IFNg_6_rank']
        a=q[q.response_class==1][names].to_numpy();b=q[q.response_class==0][names].to_numpy()
        s=a[:,None]-b[None,:];cmp=(s>0)+.5*(s==0)
        auc=cmp.mean((0,1))
        cov=np.cov(cmp.mean(0).T)/len(b)+np.cov(cmp.mean(1).T)/len(a)
        weights=np.vstack([np.eye(4),[1,-1,0,0],[0,0,1,-1],[-1,0,1,0],[0,-1,0,1]])
        for k,wgt in zip(names+['Neut_minus_IFNg_GSVA','Neut_minus_IFNg_rank','Neut_rank_minus_GSVA','IFNg_rank_minus_GSVA'],weights):
            rows.append(dict(study=study,n=len(q),measure=k,estimate=auc@wgt,variance=wgt@cov@wgt))
    r=pd.DataFrame(rows)
    for metric,g in r.groupby('measure'):
        assert g.variance.min()>0
        z=reml(g.estimate.to_numpy(),g.variance.to_numpy(),'minus' not in metric)
        meta.append(dict(measure=metric,studies=len(g),**z))
    save(r,'clinical_metric_sensitivity');w=pd.DataFrame(meta);save(w,'clinical_metric_meta')
    print(w.round(5).to_string(index=False))
    summary=pd.read_table(O/'clinical_rerun_match.tsv')
    assert summary.strongest_difference.max()<1e-7
    assert np.max(abs(summary.auc_gsva-summary.auc_archived))<1e-8
if __name__=='__main__':metrics(raw_replay() if '--summary' not in sys.argv else pd.read_table(O/'clinical_rerun_scores.tsv'))
