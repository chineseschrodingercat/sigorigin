"""Recheck ranks without using rankdata and compare response only within declared MMR strata."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE=Path(__file__).resolve().parent; O=HERE/'results';SEED=20261122


def manual_score(vector,indices):
    return np.mean([(np.sum(vector<vector[i])+.5*np.sum(vector==vector[i])+.5)/len(vector) for i in indices])


def main():
    b=np.load(O/'CRC_baseline_lineage_counts.npz');sym=list(b['symbols']);names=list(b['groups']);nidx=names.index('Neutrophil')
    genes=pd.read_csv(O/'CRC_panel_coverage.csv').query('panel=="NeutIFN15"')['gene'];idx=[sym.index(x) for x in genes]
    scores=pd.read_csv(O/'CRC_baseline_clinical_22.csv').set_index('ID');err=0.;err2=0.
    for i,pt in enumerate(b['patients']):
        v=b['counts'][i];full=v.sum(axis=0);omitted=full-v[nidx]
        err=max(err,abs(manual_score(full,idx)-scores.loc[pt,'NeutIFN15']))
        err2=max(err2,abs(manual_score(omitted,idx)-scores.loc[pt,'rank_without_neutrophils']))
    assert max(err,err2)<1e-12
    d=scores[scores.stage.isin(['II','III'])];a=roc_auc_score(d.pCR,d.NeutIFN15)
    saved=pd.read_csv(O/'CRC_pathology_comparisons.csv').query('subset=="localized_II_III" and marker=="NeutIFN15"').AUC.item()
    assert abs(a-saved)<1e-12 and np.array_equal(d.NeutIFN15.argsort().to_numpy(),d.rank_without_neutrophils.argsort().to_numpy())
    markers=['NeutIFN15','IFNalpha','IFNg6','NeuAbundance']; tally={m:[] for m in markers};fullauc={};boot={};perm={};summary=[]
    for m in markers:
        draws=[];permutations=[];n_pairs=0;total=0;rng=np.random.default_rng(SEED)
        for stratum,s in d.groupby('MMR',sort=True):
            s=s.reset_index();v=s[m].to_numpy(); y=s.pCR.to_numpy(); one=v[y];zero=v[~y];nx=len(one);ny=len(zero)
            mat=(one[:,None]>zero[None,:])+.5*(one[:,None]==zero[None,:]);total+=mat.sum();n_pairs+=nx*ny
            ib=rng.integers(nx,size=(10000,nx));jb=rng.integers(ny,size=(10000,ny));draws.append(mat[ib[:,:,None],jb[:,None,:]].sum(axis=(1,2)))
            tally[m].append({'MMR':stratum,'pCR':nx,'non_pCR':ny,'AUC':mat.mean(),'pairs':nx*ny})
            allcmp=(v[:,None]>v[None,:])+.5*(v[:,None]==v[None,:]);ret=[]
            for pos in combinations(range(len(s)),nx):
                take=np.zeros(len(s),dtype=bool);take[list(pos)]=True
                ret.append(allcmp[take][:,~take].sum())
            permutations.append(np.array(ret))
        fullauc[m]=float(total/n_pairs);boot[m]=sum(draws)/n_pairs
        perm[m]=(permutations[0][:,None]+permutations[1][None,:]).ravel()/n_pairs
        p=np.mean(np.abs(perm[m]-.5)>=abs(fullauc[m]-.5)-1e-10)
        summary.append({'marker':m,'n':len(d),'within_MMR_pairs':n_pairs,'within_MMR_AUC':fullauc[m],
                        'low':np.quantile(boot[m],.025),'high':np.quantile(boot[m],.975),'exact_permutations':len(perm[m]),
                        'exact_two_sided_P':p if m=='NeutIFN15' else None})
    dif=[]
    for m in ['IFNalpha','IFNg6']:
        db=boot['NeutIFN15']-boot[m];dif.append({'comparison':'NeutIFN15 minus '+m,'difference_within_MMR_AUC':fullauc['NeutIFN15']-fullauc[m],
                   'low':np.quantile(db,.025),'high':np.quantile(db,.975)})
    pd.DataFrame(summary).to_csv(O/'CRC_MMR_stratified_AUC.csv',index=False)
    pd.DataFrame([dict(marker=m,**a) for m,group in tally.items() for a in group]).to_csv(O/'CRC_MMR_strata_counts.csv',index=False)
    pd.DataFrame(dif).to_csv(O/'CRC_MMR_paired_AUC_differences.csv',index=False)
    (O/'CRC_independent_checks.json').write_text(json.dumps({'rank_score_max_absolute_error_all_patients':err,
        'leave_neutrophils_out_rank_max_absolute_error_all_patients':err2,'full_AUC_sklearn':a,'full_AUC_pCR_pairs':round(a*84),
        'pCR_pairs_total':84,'all_19_full_vs_without_N_identical_rank':True},indent=2)+'\n',encoding='utf8')
    print(pd.DataFrame(summary).to_string(index=False));print(pd.DataFrame(dif).to_string(index=False))


if __name__=='__main__':main()
