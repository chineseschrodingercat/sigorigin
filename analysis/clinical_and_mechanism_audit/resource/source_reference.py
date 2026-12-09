"""Extend the paired source atlas. Pass the project root and optional compact profiles."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from math import comb
from scipy.stats import rankdata


def decompose(counts, indices):
    target = counts[:, indices]
    keep = np.ones(counts.shape[1], dtype=bool)
    keep[indices] = False
    background = np.sort(counts[:, keep].sum(axis=0))
    n = len(counts)
    masks = (np.arange(2**n)[:, None] & (1 << np.arange(n))) != 0
    values = masks @ target
    # Average of the within-target ranks is constant across coalitions.
    scores = (len(indices) + 1 + np.searchsorted(background, values, 'left')
              + np.searchsorted(background, values, 'right')).mean(axis=1) / (2 * counts.shape[1])
    parts = []
    for i in range(n):
        ix = np.flatnonzero(~masks[:, i])
        weights = [1 / (n * comb(n - 1, k)) for k in masks[ix].sum(axis=1)]
        parts.append(np.dot(weights, scores[ix | (1 << i)] - scores[ix]))
    assert np.isclose(sum(parts), scores[-1] - scores[0], atol=1e-12)
    assert np.isclose(scores[-1], rankdata(counts.sum(axis=0))[indices].mean()/counts.shape[1])
    return np.asarray(parts) / sum(parts)


def run(root, profiles):
    out = root/'data/clinical_and_mechanism_audit/resource'
    out.mkdir(parents=True, exist_ok=True)
    data = np.load(profiles)
    gene_index = pd.Index(data['genes'])
    keys = pd.DataFrame(data['keys'], columns=['cohort','patient','tissue','lineage'])
    frozen = json.loads((Path(__file__).with_name('memberships.json')).read_text())
    names = ['Neutrophil','myeloid','epithelial','T_NK','B','stroma','other']
    rows, members = [], []
    for sig, entry in frozen.items():
        ix = gene_index.get_indexer(entry['genes'])
        members += [(sig, g, loc >= 0, entry['source']) for g, loc in zip(entry['genes'], ix)]
        ix = ix[ix >= 0]
        for (co, patient, tissue), group in keys[keys.tissue.isin(['blood','tumor'])].groupby(['cohort','patient','tissue']):
            x = pd.DataFrame(data['counts'][group.index], index=group.lineage).reindex(names, fill_value=0).to_numpy()
            mol = x[:,ix].sum(axis=1)
            shares = decompose(x, ix)
            winners = np.isclose(shares, max(shares), rtol=0, atol=1e-12)
            assert winners.sum()==1 and mol.sum()>0
            for lin, m, s, largest in zip(names, mol, shares, winners):
                rows.append([sig, co, patient, tissue, lin, len(entry['genes']), len(ix),
                            int((x[:,ix].sum(0)>0).sum()), int(mol.sum()), m/mol.sum(), s, largest])
    cols='signature cohort patient tissue lineage listed available expressed molecules molecule_share score_share largest_score_source'.split()
    d = pd.DataFrame(rows, columns=cols)
    control = 'Neutrophil abundance'
    old = pd.read_csv(root/'data/figure_source/lineage_resource_patients.tsv',sep='\t').query('signature == @control')
    c = d.query('signature == @control').merge(old, on=cols[:5], validate='one_to_one')
    assert len(c)==224 and np.max(abs(c.score_share_x-c.score_share_y))<1e-11
    d.to_csv(out/'reference_lineage_patients.tsv',sep='\t',index=False)
    pd.DataFrame(members, columns=['signature','gene','in_common_universe','definition_source']).to_csv(out/'reference_membership.tsv',sep='\t',index=False)
    s=d.groupby(['signature','cohort','tissue','lineage'],sort=False).agg(patients=('patient','size'), source_leads=('largest_score_source','sum'), median_score_share=('score_share','median'), median_molecular_share=('molecule_share','median')).reset_index()
    s.to_csv(out/'reference_lineage_summary.tsv',sep='\t',index=False)
    print(s.query("signature == @control and tissue == 'tumor' and lineage == 'Neutrophil'").to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--profiles', type=Path)
    args=parser.parse_args()
    run(args.root, args.profiles or args.root/'archive/original_layout/phase3/score_bridge/lineage_profiles.npz')
