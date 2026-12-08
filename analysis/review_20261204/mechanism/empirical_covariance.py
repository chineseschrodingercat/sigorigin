"""An exact covariance-preserving empirical control using the measured TPM margins.

The row-permutation arm is deliberately identical to the measured ranking. Its
contrast with independent per-gene permutations isolates dependence without
changing either the group-specific empirical margins or their measurement scale.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from closed_form import BASE, P15, save
from dependence import calculate_auc
from gsva_np import kcdf_logit


def main():
    genes=pd.read_csv(BASE/'open_group_gene_universe.txt',header=None)[0].to_numpy()
    panel=np.isin(genes,P15)
    matrix=pd.read_csv(BASE/'inputs/IM210_blinded_linear_TPM_298.tsv.gz',sep='\t',index_col=0).loc[genes]
    fixed=pd.read_csv(BASE/'inputs/fixed_bulk_scores.tsv',sep='\t').set_index('blind').loc[matrix.columns]
    labels=fixed.response.to_numpy()
    transformed=np.log2(1+matrix.to_numpy())
    assert np.all(np.ptp(transformed,axis=1)>0)
    density=kcdf_logit(transformed,chunk=48).T
    ordered=np.r_[np.flatnonzero(labels==1),np.flatnonzero(labels==0)]
    n1=int(labels.sum())
    y=labels[ordered]
    expected=calculate_auc(density[ordered],genes,y)['NeutIFN15']
    patient_auc=roc_auc_score(labels,fixed.NeutIFN15)
    data=[]
    for rep in range(32):
        rs=np.random.default_rng(np.random.SeedSequence([20261204,403,rep]))
        arms={arm:[] for arm in ('independent_genes','panel_joint','intact_patient_vector')}
        for indices in np.split(ordered,[n1]):
            vals=density[indices]
            complete=vals[rs.permutation(len(indices))]
            # Each column independently permuted within its observed outcome class.
            shuffled=rs.permuted(vals,axis=0)
            together=shuffled.copy()
            together[:,panel]=complete[:,panel]
            for key,values in zip(arms,[shuffled,together,complete]):
                arms[key].append(values)
            assert np.array_equal(np.sort(complete,axis=0),np.sort(shuffled,axis=0))
        for key,parts in arms.items():
            score=calculate_auc(np.concatenate(parts),genes,y)
            if key=='intact_patient_vector':
                assert np.isclose(score['NeutIFN15'],expected)
            data.append(dict(replicate=rep,arm=key,auc=score['NeutIFN15'],
                IFNg6_auc=score['IFNg6'],measured_AUC_same_universe=expected,
                measured_AUC_full_universe=patient_auc))
    d=pd.DataFrame(data)
    save(d,'empirical_covariance.tsv')
    summary=d.groupby('arm').agg(replicates=('auc','size'),median_auc=('auc','median'),
        q25_auc=('auc',lambda a:a.quantile(.25)),q75_auc=('auc',lambda a:a.quantile(.75)),
        min_auc=('auc','min'),max_auc=('auc','max')).reset_index()
    save(summary,'empirical_covariance_summary.tsv')
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
