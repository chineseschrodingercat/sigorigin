"""Verify the stored analyses and write an input/version receipt."""
from pathlib import Path
import hashlib
import json
import platform
import numba
import numpy as np
import pandas as pd
import sklearn
import scipy
from closed_form import ROOT,BASE,OUT


def main():
    read=lambda name:pd.read_csv(OUT/name,sep='\t')
    fits=read('design_probit.tsv')
    assert len(fits)==540 and fits.draw.nunique()==270
    corr=read('gene_pair_correlations.tsv')
    assert corr.groupby(['group','correlation','scale']).size().eq(105).all()
    recorded=[]
    for category,n,rep in [('observed',1,32),('permutation',199,1)]:
        tab=read(f'dependence_{category}.tsv')
        assert len(tab)==6*n*rep and tab.draw.nunique()==n
        assert not tab.duplicated(['draw','dispersion','arm','replicate']).any()
        assert tab.variable_genes.min() >= 15
        archive=tab.dropna(subset=['archive_auc'])
        assert len(archive)==2*n
        max_diff=(archive.auc-archive.archive_auc).abs().max()
        assert max_diff <= 1.1/(68*230)
        recorded.append(dict(group=category,exact_original_seed_replays=int(archive.auc.eq(archive.archive_auc).sum()),
            compared=len(archive),max_abs_error=max_diff))
        if category=='observed':
            original=tab.dropna(subset=['original_kernel_auc'])
            assert len(original)==4 and np.allclose(original.auc,original.original_kernel_auc,rtol=0,atol=1.1/(68*230))
    empirical=read('empirical_covariance.tsv')
    intact=empirical.loc[empirical.arm=='intact_patient_vector']
    assert len(intact)==32 and np.allclose(intact.auc,intact.measured_AUC_same_universe,atol=1e-12)
    assert np.isclose(intact.auc.iloc[0],json.loads((OUT/'measured_matched_universe.json').read_text())['NeutIFN15'])
    paths=sorted((BASE/'inputs').glob('*'))+[BASE/'open_group_gene_universe.txt',BASE/'open_group_runs.tsv']
    hashes={str(path.relative_to(ROOT).as_posix()):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        scipy=scipy.__version__,sklearn=sklearn.__version__,numba=numba.__version__)
    receipt=dict(input_SHA256=hashes,versions=versions,baseline_replay=recorded,designs=270,
        observed_simulation_seeds=32,permutation_designs=199,paired_arms=3)
    (OUT/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt['baseline_replay'],indent=2))


if __name__=='__main__':
    main()
