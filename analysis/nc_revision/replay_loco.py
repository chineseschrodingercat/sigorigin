"""Recalculate all 1,260 held-out single-cell-composition predictions."""
import sys,io,argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/sigorigin'))
from sigorigin import ReferenceAtlas
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('source_zip');args=ap.parse_args()
archive=ZipFile(args.source_zip)
def table(n):return pd.read_csv(io.BytesIO(archive.read('pan_literature_audit/'+n+'.tsv')),sep='\t')
pred=table('loco_with_bulk_fhat_and_medratio');member=table('oa_compendium_membership').groupby('signature').gene.agg(list)
atlas=ReferenceAtlas();out=[]
for row in pred.itertuples():
    r=atlas.predict_eq1_share(member[row.signature],row.named_parent,row.f_exact,exclude_cancers=[row.held_out_cancer])
    out.append(r['mol_share_hat'])
np.testing.assert_allclose(pred.share_hat_exact,out,atol=1e-11,rtol=0)
print(f'{len(pred)} matched predictions. AUC {roc_auc_score(pred.true_faithful_ge50,out):.6f}.')
