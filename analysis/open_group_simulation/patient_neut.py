"""Outcome-blind, patient-level neutrophil expression by proportional allocation from a single
cohort-wide (label-free) NNLS fit; scored by GSVA before labels are joined."""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from open_group import *
M, fx, des, con = load()
f11 = pd.read_csv(OUT+'IM210_parent11_fractions_open.tsv', sep='\t', index_col=0).loc[M.columns]
X = M.values.T                       # 298 x G
keep = M.values.max(1) > M.values.min(1)
Mk = M.loc[keep]
S = nnls_mat(f11.values, Mk.values.T)  # K x G
k = list(f11.columns).index('Neutrophils')
denom = f11.values @ S                 # 298 x G
alloc = np.divide(Mk.values.T * S[k][None, :], denom, out=np.zeros_like(denom), where=denom > 0)  # neutrophil concentration
N = pd.DataFrame(alloc.T, index=Mk.index, columns=M.columns)
pos = (S[k] > 0)
print('genes with positive cohort neutrophil profile', int(pos.sum()), 'of', len(pos), '; targets positive', int(pd.Series(S[k], index=Mk.index).reindex(P15).gt(0).sum()))
r, G = gsva(np.log2(1 + N.values), N.index.values, {'NeutIFN15': P15, 'IFNg6': P6}, chunk=96, partial=True)
sc = pd.DataFrame({kk: v for kk, v in r.items() if v is not None}, index=M.columns).join(fx[['response', 'NeutIFN15']].rename(columns={'NeutIFN15': 'bulk_NeutIFN15'}))
y = sc.response.values
from scipy.stats import spearmanr
a = roc_auc_score(y, sc.NeutIFN15)
rng = np.random.default_rng(71963); iR = np.where(y == 1)[0]; iN = np.where(y == 0)[0]
bs = []
for _ in range(5000):
    ix = np.r_[rng.choice(iR, len(iR)), rng.choice(iN, len(iN))]
    bs.append(roc_auc_score(y[ix], sc.NeutIFN15.values[ix]))
print('patient-level open neutrophil AUC', a, np.quantile(bs, [.025, .975]), 'genes', G, 'rho with bulk', spearmanr(sc.NeutIFN15, sc.bulk_NeutIFN15)[0])
tv = N.reindex(P15); print('targets variable', int((tv.max(1) > tv.min(1)).sum()))
sc.to_csv(OUT+'IM210_open_patient_neutrophil_scores.tsv', sep='\t')
json.dump(dict(auc=a, ci=np.quantile(bs, [.025, .975]).tolist(), genes_scored=G, targets_variable=int((tv.max(1) > tv.min(1)).sum()),
               rho_bulk=float(spearmanr(sc.NeutIFN15, sc.bulk_NeutIFN15)[0])), open(OUT+'open_patient_neutrophil.json', 'w'), indent=1)
