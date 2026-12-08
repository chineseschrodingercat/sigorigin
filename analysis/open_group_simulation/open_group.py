"""Open implementation of an outcome-group expression-imputation and simulation workflow
(fractions -> per-group NNLS expression -> per-gene CV -> negative-binomial simulation -> GSVA -> AUC).
It mirrors the label-dependent steps described by Benguigui et al. (2024) but is NOT CIBERSORTx."""
import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from gsva_np import gsva
from scipy.optimize import nnls
from sklearn.svm import NuSVR
from sklearn.metrics import roc_auc_score

from paths import INPUTS, OUT as _OUT_DIR, LM22_FILE, LM22_URL
B = str(INPUTS) + '/'
OUT = str(_OUT_DIR) + '/'
P15 = 'IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
P6 = 'IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG'.split()
SEED = 20261130
NSIM = {'R': 68, 'NR': 230}
NBOOT = 30
NBG = 2048
PARENT = {  # LM22 parent lineages as grouped in Newman et al. 2015 (Supplementary Table 1)
 'B cells naive':'B cells','B cells memory':'B cells','Plasma cells':'Plasma cells','T cells CD8':'CD8 T cells',
 'T cells CD4 naive':'CD4 T cells','T cells CD4 memory resting':'CD4 T cells','T cells CD4 memory activated':'CD4 T cells',
 'T cells follicular helper':'CD4 T cells','T cells regulatory (Tregs)':'CD4 T cells','T cells gamma delta':'gd T cells',
 'NK cells resting':'NK cells','NK cells activated':'NK cells','Monocytes':'Monocytes/macrophages',
 'Macrophages M0':'Monocytes/macrophages','Macrophages M1':'Monocytes/macrophages','Macrophages M2':'Monocytes/macrophages',
 'Dendritic cells resting':'Dendritic cells','Dendritic cells activated':'Dendritic cells','Mast cells resting':'Mast cells',
 'Mast cells activated':'Mast cells','Eosinophils':'Eosinophils','Neutrophils':'Neutrophils'}

def load():
    M = pd.read_csv(B+'IM210_blinded_linear_TPM_298.tsv.gz', sep='\t', index_col=0)
    fx = pd.read_csv(B+'fixed_bulk_scores.tsv', sep='\t').set_index('blind')
    des = pd.read_csv(B+'design_membership.tsv', sep='\t')
    con = pd.read_csv(B+'contrasts.tsv', sep='\t')
    return M, fx, des, con

def cibersort_fractions(M):
    import rdata
    if not LM22_FILE.exists():
        import urllib.request
        LM22_FILE.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LM22_URL, LM22_FILE)
    lm = rdata.conversion.convert(rdata.parser.parse_file(str(LM22_FILE)))['LM22']
    lm.columns = [str(c) for c in lm.columns]
    common = lm.index.intersection(M.index)
    X = lm.loc[common].values.astype(float)
    X = (X - X.mean()) / X.std(ddof=1)
    rows = []
    for s in M.columns:
        y = M.loc[common, s].values.astype(float)
        y = (y - y.mean()) / y.std(ddof=1)
        best = None
        for nu in (0.25, 0.5, 0.75):
            m = NuSVR(kernel='linear', nu=nu, C=1.0).fit(X, y)
            w = np.clip(m.coef_.ravel(), 0, None); w = w / w.sum()
            rmse = np.sqrt(np.mean((X @ w - y) ** 2))
            if best is None or rmse < best[0]: best = (rmse, w, nu, np.corrcoef(X @ w, y)[0, 1])
        rows.append([s, *best[1], best[2], best[3], best[0]])
    f22 = pd.DataFrame(rows, columns=['sample', *lm.columns, 'nu', 'r', 'rmse']).set_index('sample')
    f11 = f22[list(lm.columns)].T.groupby(lambda c: PARENT[c]).sum().T
    return f22, f11, len(common)

def nnls_mat(F, Y):
    S = np.empty((F.shape[1], Y.shape[1]))
    for g in range(Y.shape[1]):
        S[:, g] = nnls(F, Y[:, g])[0]
    return S

def simulate(mu, cv, n, rng):
    alpha = np.zeros_like(mu); nz = mu > 0
    alpha[nz] = cv[nz] ** 2 - 1.0 / mu[nz]
    rates = np.broadcast_to(mu, (n, len(mu))).copy()
    nb = alpha > 1e-10
    if nb.any():
        rates[:, nb] = rng.gamma(1.0 / alpha[nb], mu[nb] * alpha[nb], size=(n, int(nb.sum())))
    return rng.poisson(rates)

def score_sim(sims, genes):
    X = np.log2(1.0 + np.vstack([sims['R'], sims['NR']]).T.astype(float))   # genes x profiles
    y = np.r_[np.ones(len(sims['R'])), np.zeros(len(sims['NR']))]
    r, G = gsva(X, genes, {'NeutIFN15': P15, 'IFNg6': P6}, chunk=96, partial=True)
    var = X.max(1) > X.min(1)
    gv = set(np.asarray(genes)[var])
    out = {'targets_scored': sum(g in gv for g in P15), 'ifng_scored': sum(g in gv for g in P6)}
    for k, v in r.items():
        out[k] = np.nan if v is None else roc_auc_score(y, v)
    out['genes_scored'] = G
    return out

def setup():
    M, fx, des, con = load()
    U = pd.read_csv(OUT+'open_group_gene_universe.txt', header=None)[0].tolist()
    f11 = pd.read_csv(OUT+'IM210_parent11_fractions_open.tsv', sep='\t', index_col=0)
    MU = M.loc[U]
    return MU, f11, fx, des, con

def group_estimates(F, Y, rng, level):
    """F n x K fractions, Y n x G linear expression. Returns point mean, CV of the group estimate
    (bootstrap over patients), and between-patient CV."""
    n = Y.shape[0]
    pat_cv = np.divide(Y.std(0, ddof=1), Y.mean(0), out=np.zeros(Y.shape[1]), where=Y.mean(0) > 0)
    if level == 'bulk':
        mu = Y.mean(0)
        boots = np.array([Y[rng.integers(0, n, n)].mean(0) for _ in range(NBOOT)])
    else:
        k = list(F.columns).index('Neutrophils')
        Fv = F.values
        mu = nnls_mat(Fv, Y)[k]
        boots = np.array([nnls_mat(Fv[ix], Y[ix])[k] for ix in (rng.integers(0, n, n) for _ in range(NBOOT))])
    bm = boots.mean(0)
    est_cv = np.divide(boots.std(0, ddof=1), bm, out=np.zeros_like(bm), where=bm > 0)
    return mu, est_cv, pat_cv

def run_draw(draw, MU, f11, des, levels=('neutrophil', 'bulk'), modes=('estimate', 'patient')):
    d = des[des.draw == draw]
    genes = MU.index.values
    idx = list(range(len(genes)))
    ti = [list(genes).index(g) for g in P15]
    seed = SEED + (abs(hash(draw)) % 10**6 if False else int.from_bytes(draw.encode(), 'little') % 10**7)
    rows = []
    for level in levels:
        est = {}; ok = True; reason = ''
        rng = np.random.default_rng(seed)
        for grp, lab in (('R', 1), ('NR', 0)):
            ids = d.blind[d.label == lab].tolist()
            if level == 'neutrophil' and len(ids) < f11.shape[1]:
                ok = False; reason = f'{grp} group has {len(ids)} patients for {f11.shape[1]} reference classes'; break
            Y = MU[ids].values.T
            est[grp] = group_estimates(f11.loc[ids], Y, rng, level)
        for mode in modes:
            rec = dict(draw=draw, level=level, dispersion=mode, n_R=int((d.label == 1).sum()), n_NR=int((d.label == 0).sum()))
            if not ok:
                rec.update(status='not_estimable', reason=reason); rows.append(rec); continue
            rs = np.random.default_rng(seed + 7)
            sims = {}
            for grp in ('R', 'NR'):
                mu, ecv, pcv = est[grp]
                sims[grp] = simulate(mu, ecv if mode == 'estimate' else pcv, NSIM[grp], rs)
            sc = score_sim(sims, genes)
            muR, muN = est['R'][0][ti], est['NR'][0][ti]
            rec.update(status='complete_panel' if sc['targets_scored'] == 15 else ('partial_panel' if sc['targets_scored'] > 0 else 'no_target'),
                       targets_scored=sc['targets_scored'], ifng_scored=sc['ifng_scored'],
                       auc_NeutIFN15=sc['NeutIFN15'], auc_IFNg6=sc['IFNg6'], genes_scored=sc['genes_scored'],
                       targets_positive_R=int((muR > 0).sum()), targets_positive_NR=int((muN > 0).sum()),
                       target_log2_diff=float(np.mean(np.log2(1 + muR) - np.log2(1 + muN))),
                       target_cv_R=float(np.median((est['R'][1] if mode == 'estimate' else est['R'][2])[ti])),
                       target_cv_NR=float(np.median((est['NR'][1] if mode == 'estimate' else est['NR'][2])[ti])))
            rows.append(rec)
    return rows
