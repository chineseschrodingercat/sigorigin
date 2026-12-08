"""Numpy implementation of Gaussian-kernel GSVA (Hanzelmann et al. 2013; GSVA 1.x defaults:
kcdf='Gaussian', tau=1, mx.diff=TRUE). Validated against GSEApy 1.3.2 scores."""
import numpy as np
from scipy.special import ndtr

def kcdf_logit(X, chunk=256):
    """X: genes x samples (log scale). Returns logit of the leave-in Gaussian KCDF per gene."""
    G, N = X.shape
    out = np.empty((G, N))
    sd = X.std(axis=1, ddof=1)
    bw = sd / 4.0
    for s in range(0, G, chunk):
        x = X[s:s+chunk]                      # c x N
        h = bw[s:s+chunk][:, None, None]
        d = (x[:, :, None] - x[:, None, :]) / h   # c x N x N  (j,k)
        F = ndtr(d).mean(axis=2)
        out[s:s+chunk] = -np.log((1.0 - F) / F)
    return out

def gsva(X, genes, sets, chunk=256, partial=False):
    """X genes x samples. sets: dict name -> list of genes. Returns dict name -> scores (N,)."""
    X = np.asarray(X, float)
    keep = X.max(axis=1) > X.min(axis=1)
    X = X[keep]; genes = np.asarray(genes)[keep]
    G, N = X.shape
    D = kcdf_logit(X, chunk)
    order = np.argsort(-D, axis=0, kind='stable')          # gene indices sorted by decreasing density, per sample
    rank_score_sorted = np.abs(np.arange(G, 0, -1) - G / 2.0)  # score for position 1..G
    idx = {g: i for i, g in enumerate(genes)}
    res = {}
    for name, gs in sets.items():
        members = np.array([idx[g] for g in gs if g in idx])
        if len(members) < len(gs) and not (partial and len(members) > 0):
            res[name] = None; continue
        is_hit = np.zeros(G, bool); is_hit[members] = True
        hit_sorted = is_hit[order]                          # G x N
        w = np.where(hit_sorted, rank_score_sorted[:, None], 0.0)
        step_hit = w / w.sum(axis=0, keepdims=True)
        step_miss = np.where(hit_sorted, 0.0, 1.0 / (G - len(members)))
        walk = np.cumsum(step_hit - step_miss, axis=0)
        res[name] = walk.max(axis=0) + walk.min(axis=0)
    return res, int(G)
