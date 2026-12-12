"""Unselected full catalogues, label-free cross-lineage gene recurrence and raw-count attribution."""
from atlas import *
import sys,ast,json
sys.path.insert(0,str(REPO/'tools/sigorigin'))
from sigorigin.audit import _shapley_7
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from itertools import chain
OA=ROOT/'data/pan_literature_20261209/oa_sources'
CODE=REPO/'analysis/pan_literature_audit'
def assignments(script,key):
    z=ast.parse((CODE/script).read_text(encoding='utf8'))
    return [ast.literal_eval(u.value) for u in ast.walk(z) if isinstance(u,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in u.targets)][0]
file='03_build_oa_compendium_and_audit.py'
aliases=assignments(file,'ALIAS_MAP')
def inputs():
    a=read_atlas(False)
    for tag in ['GSE149614','GSE144735','GSE131907']:
        z=np.load(O/(tag+'_umi.npz'))
        assert z['lin'].tolist()==LIN
        a[tag]=(pd.Index(z['genes']),dict(zip(z['donors'],z['mat'],strict=True)))
    return a
