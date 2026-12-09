"""Within-design NB marginal matching with measured within-label rank dependence.

Runs observed labels under both CV rules with 32 simulation seeds. Runs all
199 archived permutations under both CV rules using their original simulation seeds.
Set --workers to control CPU use. Original patient files are read-only.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import multiprocessing as mp
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

from closed_form import ROOT, BASE, OUT, P15, save

MODULES = next(p for p in (ROOT / 'source code/public_release/analysis/open_group_simulation',
    ROOT / 'source code/open_group_simulation', ROOT / 'analysis/open_group_simulation',
    Path(__file__).resolve().parents[2] / 'open_group_simulation') if (p/'open_group.py').exists())
sys.path.insert(0, str(MODULES))
from open_group import SEED, NSIM, P6, simulate, group_estimates, score_sim

SETS = {'NeutIFN15':P15,'IFNg6':P6}


@njit
def discrete_kernel(values, gene_order):
    """Exact Gaussian-kernel CDF on unique integer counts, weighted by frequency."""
    n, g = values.shape
    output = np.zeros((n,g))
    for j in range(g):
        column = values[:,j]
        sorted_rows = gene_order[:,j]
        sorted_counts = column[sorted_rows]
        logs = np.log2(1.0 + sorted_counts)
        mean = np.mean(logs)
        bandwidth = np.sqrt(np.sum((logs-mean)**2)/(n-1))/4
        if bandwidth == 0:
            continue
        unique = np.empty(n)
        frequency = np.zeros(n, np.int32)
        idx = -1
        for i in range(n):
            if i==0 or sorted_counts[i] != sorted_counts[i-1]:
                idx += 1
                unique[idx] = logs[i]
            frequency[idx] += 1
        next_row = 0
        for a in range(idx+1):
            cdf = 0.0
            for b in range(idx+1):
                cdf += 0.5 * math.erfc((unique[b]-unique[a])/(math.sqrt(2.0)*bandwidth)) * frequency[b]
            # GSVA uses logit(CDF), which preserves this ordering.
            for loc in range(next_row,next_row+frequency[a]):
                output[sorted_rows[loc],j] = cdf/n
            next_row += frequency[a]
    return output


def rank_permutations(real, seed):
    # Independent random tie-breaking by gene followed by a stable sort.
    rng = np.random.default_rng(seed)
    tie_order = np.argsort(rng.random(real.shape),axis=0)
    ordered = np.take_along_axis(real, tie_order, axis=0)
    final_order = np.take_along_axis(tie_order,np.argsort(ordered,axis=0,kind='stable'),axis=0)
    return np.argsort(final_order,axis=0)


def rearrange_rank(data, ranks):
    return np.take_along_axis(np.sort(data,axis=0), ranks, axis=0)


def calculate_auc(density, genes, y):
    order = np.argsort(-density.T,axis=0,kind='stable')
    n_genes=len(genes)
    gene_positions=np.abs(np.arange(n_genes,0,-1)-n_genes/2)
    result={}
    for name, targets in SETS.items():
        hits = np.isin(genes,targets)[order]
        n_target = np.isin(genes,targets).sum()
        assert n_target == len(targets)
        w = hits * gene_positions[:,None]
        walk = np.cumsum(w/w.sum(axis=0) - (~hits)/(n_genes-n_target), axis=0)
        result[name] = roc_auc_score(y,walk.max(axis=0)+walk.min(axis=0))
    return result


def init_worker(matrix, genes, memberships, recorded):
    global state
    state = matrix, genes, memberships, recorded


def run_design(job):
    draw, n_rep = job
    matrix, genes, memberships, recorded = state
    ids = memberships[draw]
    real = [matrix[i,:] for i in ids]
    n1,n0 = map(len,ids)
    assert (n1,n0)==(68,230)
    y = np.r_[np.ones(n1),np.zeros(n0)]
    seed = SEED + int.from_bytes(draw.encode(),'little') % 10**7
    boot = np.random.default_rng(seed)
    # The primary seed reuses the archived bootstrap sample means and NB generator.
    estimates = [group_estimates(None,group,boot,'bulk') for group in real]
    gi = np.flatnonzero(np.isin(genes,P15))
    rows = []
    for rep in range(n_rep):
        ranks = [rank_permutations(arr, np.random.SeedSequence([seed,502,rep,i])) for i,arr in enumerate(real)]
        for mode in ['patient','estimate']:
            rng = np.random.default_rng(seed+7 if rep==0 else np.random.SeedSequence([seed,7,rep]))
            sim = [simulate(est[0],est[1 if mode=='estimate' else 2],n,rng) for est,n in zip(estimates,[n1,n0])]
            counts = np.vstack(sim)
            valid = counts.max(axis=0) > counts.min(axis=0)
            assert valid[gi].all()
            sorted_counts = np.argsort(counts,axis=0,kind='stable')
            density = discrete_kernel(counts,sorted_counts)
            joint_counts = [rearrange_rank(s,r) for s,r in zip(sim,ranks)]
            # Identical group x gene multisets, hence identical marginal CDFs in
            # all three arms. Mapping CDFs is equivalent to refitting each kernel.
            for i in range(2):
                assert np.array_equal(np.sort(sim[i],axis=0),np.sort(joint_counts[i],axis=0))
            preserved = np.vstack([rearrange_rank(d,r) for d,r in zip(np.split(density,[n1]),ranks)])
            panel_only = density.copy()
            panel_only[:,gi] = preserved[:,gi]
            for arm, values in [('independent',density),('panel_rank',panel_only),('all_gene_rank',preserved)]:
                auc = calculate_auc(values[:,valid],genes[valid],y)
                targets = counts[:,gi] if arm=='independent' else np.vstack(joint_counts)[:,gi]
                cor = [np.corrcoef(rankdata(t,axis=0),rowvar=False)[np.triu_indices(len(gi),1)].mean()
                       for t in np.split(targets,[n1])]
                rec = dict(draw=draw,replicate=rep,dispersion=mode,arm=arm,
                    auc=auc['NeutIFN15'],IFNg6_auc=auc['IFNg6'],target_mean_spearman_R=cor[0],
                    target_mean_spearman_NR=cor[1],variable_genes=valid.sum())
                if rep==0 and arm=='independent':
                    rec['archive_auc'] = recorded[draw,mode]
                    # Count differences of <= 1 responder/non-responder pair
                    # can arise from tied gene density rankings at machine precision.
                    assert abs(rec['auc'] - rec['archive_auc']) <= 1.1/(68*230), rec
                if rep==0 and draw=='observed' and arm in ('all_gene_rank','independent'):
                    raw = sim if arm=='independent' else joint_counts
                    ref = score_sim(dict(R=raw[0], NR=raw[1]),genes)
                    rec['original_kernel_auc'] = ref['NeutIFN15']
                    assert abs(auc['NeutIFN15']-ref['NeutIFN15']) <= 1.1/(68*230),rec
                rows.append(rec)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--observed-reps',type=int,default=32)
    parser.add_argument('--only',choices=['all','observed','permutation'],default='all')
    args=parser.parse_args()
    genes = pd.read_csv(BASE/'open_group_gene_universe.txt',header=None)[0].to_numpy()
    frame = pd.read_csv(BASE/'inputs/IM210_blinded_linear_TPM_298.tsv.gz',sep='\t',index_col=0).loc[genes]
    matrix = np.ascontiguousarray(frame.to_numpy().T)
    colidx = {k:i for i,k in enumerate(frame.columns)}
    sizes = pd.read_csv(BASE/'inputs/contrasts.tsv',sep='\t')
    labels = pd.read_csv(BASE/'inputs/design_membership.tsv',sep='\t')
    jobs = [(k,args.observed_reps if k=='observed' else 1) for k in sizes.loc[
        sizes.analysis.isin(['observed','permutation'] if args.only=='all' else [args.only]),'draw']]
    members = {k:[[colidx[v] for v in g.loc[g.label==val,'blind']] for val in [1,0]]
               for k,g in labels.groupby('draw')}
    archive = pd.read_csv(BASE/'open_group_runs.tsv',sep='\t').query("level=='bulk'").set_index(['draw','dispersion']).auc_NeutIFN15.to_dict()
    rows=[]
    with mp.Pool(args.workers, initializer=init_worker, initargs=(matrix,genes,members,archive)) as pool:
        for i, result in enumerate(pool.imap_unordered(run_design,jobs)):
            rows.extend(result)
            if i%20==0:
                print(f'{i+1}/{len(jobs)} designs',flush=True)
    data=pd.DataFrame(rows).sort_values(['draw','replicate','dispersion','arm'])
    for name, group in data.groupby(np.where(data.draw=='observed','observed','permutation')):
        save(group,'dependence_'+name+'.tsv')
        summary=group.groupby(['dispersion','arm']).agg(n=('auc','size'),median_auc=('auc','median'),
            mean_auc=('auc','mean'),min_auc=('auc','min'),max_auc=('auc','max'),
            q25_auc=('auc',lambda s:s.quantile(.25)),q75_auc=('auc',lambda s:s.quantile(.75)),
            outside_10_90=('auc',lambda s: ((s<.1)|(s>.9)).sum()),
            median_abs_distance=('auc',lambda s:(s-.5).abs().median()),
            median_panel_rankcorr_R=('target_mean_spearman_R','median'),
            median_panel_rankcorr_NR=('target_mean_spearman_NR','median')).reset_index()
        save(summary,'dependence_'+name+'_summary.tsv')
        print(summary.to_string(index=False),flush=True)
    if ('observed',args.observed_reps) in jobs:
        # Paired measured score under the same 2069-gene universe and same GSVA.
        indices=members['observed']
        sc=score_sim(dict(R=matrix[indices[0]],NR=matrix[indices[1]]),genes)
        (OUT/'measured_matched_universe.json').write_text(json.dumps(sc,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
