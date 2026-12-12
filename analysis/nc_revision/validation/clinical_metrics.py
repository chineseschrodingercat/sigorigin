from common import *
from scipy.special import logit, expit
from scipy.stats import t
from scipy.optimize import minimize_scalar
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
if __name__=='__main__':metrics(pd.read_table(O/'clinical_rerun_scores.tsv'))
