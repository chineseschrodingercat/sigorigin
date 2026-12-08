"""Independent rank reconstruction and post-result common-IFN sensitivity for Aiba."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr


HERE=Path(__file__).resolve().parent;S=HERE/'sources';O=HERE/'results'


def residuals(d):
    residuals=[];scales={}
    for side in ['blood','tumor']:
        target=rankdata(d[side+'_NeutIFN15'])
        refs=np.column_stack([np.ones(len(d)),d.histology.eq('LUSC').astype(float),
            *[rankdata(d[side+'_'+c]) for c in ['IFNalpha','IFNg6','NeuAbundance']]])
        beta,_,_,_=np.linalg.lstsq(refs,target,rcond=None)
        resid=target-refs@beta;residuals.append(resid)
        scales[side]={'target_rho_with_alpha':spearmanr(target,refs[:,2]).statistic,
            'remaining_variance_fraction':(resid@resid)/np.sum((target-target.mean())**2)}
    return np.corrcoef(*residuals)[0,1],scales


def main():
    d=pd.read_csv(O/'Aiba_case_scores_and_endpoint.csv').query('scope=="all_submitted"').reset_index(drop=True)
    raw=pd.read_csv(S/'Aiba_s045.csv',index_col=0,keep_default_na=False);coverage=pd.read_csv(O/'Aiba_gene_coverage.csv')
    maxdiff=0.;pairs={}
    for name,rows in coverage.groupby('signature'):
        ids=[raw.index.get_loc(g) for g in rows.observed_symbol]
        for side,prefix in [('blood','BP'),('tumor','T')]:
            got=[]
            for patient in d.ID:
                v=raw[f'{prefix}_{patient:02d}'].to_numpy();srt=np.sort(v)
                # One-based average ranks via left and right insertion indices.
                rank=(np.searchsorted(srt,v[ids],'left')+np.searchsorted(srt,v[ids],'right')+1)/(2*len(v));got.append(rank.mean())
            maxdiff=max(maxdiff,np.max(np.abs(np.array(got)-d[side+'_'+name].to_numpy())))
            pairs[(name,side)]=got
    assert maxdiff<1e-12
    aa=np.argsort(np.argsort(pairs['NeutIFN15','blood']));bb=np.argsort(np.argsort(pairs['NeutIFN15','tumor']));n=len(d)
    assert len(np.unique(pairs['NeutIFN15','blood']))==len(np.unique(pairs['NeutIFN15','tumor']))==n
    rho=1-6*np.sum((aa-bb)**2)/(n*(n*n-1));r=pd.read_csv(O/'Aiba_blood_tumor_correlations.csv').query('scope=="all_submitted" and panel=="NeutIFN15"').rho.item()
    assert abs(rho-r)<1e-12
    value,scales=residuals(d);rng=np.random.default_rng(20261122);v=[]
    for ix in rng.integers(n,size=(10000,n)):
        b,_=residuals(d.iloc[ix]);v.append(b)
    low,high=np.nanquantile(v,[.025,.975]);ans={'n':len(d),'independent_rank_max_error':maxdiff,'rho_via_rank_differences':rho,
        'partial_rho_after_own_IFNalpha_IFNg6_neut_abundance_histology':value,'partial_boot_lower':low,'partial_boot_upper':high,
        'within_compartment':scales,'bootstrap_draws':len(v),'interpretation':'Conditional correlations are post-result sensitivity, re-ranking and fitting separately inside every bootstrap draw.'}
    (O/'Aiba_independent_and_conditional.json').write_text(json.dumps(ans,indent=2)+'\n',encoding='utf8');print(ans)


if __name__=='__main__':main()
