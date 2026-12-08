"""Compute score contributions conditional on observed non-panel gates, including unresolved cells."""
from pathlib import Path
import numpy as np
import pandas as pd
from fixed_rank import attribute
from salcher import PANEL
BASE=Path(__file__).with_name('paired_background_genes.txt').read_text().splitlines()
def rank_groups(profile,universe,labels):
    idx=pd.Index(universe).get_indexer(PANEL)
    assert min(idx)>=0
    baseline,whole,parts,_=attribute(profile,idx)
    return pd.DataFrame({'lineage':labels,'shared_genes':len(universe),'zero':baseline,'observed':whole,'increment':parts,'fraction':parts/(whole-baseline)})
def sample_rank(counts,genes,classifications,categories):
    genes=pd.Index(genes)
    use=np.asarray(~genes.duplicated(keep=False)&genes.isin(BASE))
    projected=counts[use]
    groups=np.stack([np.asarray(projected[:,classifications==cls].sum(axis=1,dtype=np.int64)).ravel() for cls in categories])
    return rank_groups(groups,genes[use],categories)
