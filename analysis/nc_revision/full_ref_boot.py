"""Rebuild all training-cancer expression references in each patient bootstrap draw."""
from pathlib import Path
import argparse,warnings
import numpy as np,pandas as pd
from numba import njit
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
@njit
def median_profile(sorted_vals,order,weights):
    result=np.zeros(len(sorted_vals))
    for j in range(len(sorted_vals)):
        n=0
        for i in range(order.shape[1]):
            if np.isnan(sorted_vals[j,i]):break
            n+=weights[order[j,i]]
        if n==0:continue
        left=(n-1)//2;right=n//2;counter=0;first=0.
        for i in range(order.shape[1]):
            nxt=counter+weights[order[j,i]]
            if counter<=left<nxt:first=sorted_vals[j,i]
            if nxt>right:
                result[j]=(first+sorted_vals[j,i])*.5
                break
            counter=nxt
    return result
def run(inputs,out,draws):
    z=np.load(inputs,allow_pickle=False);keys=z['keys'];cpm=z['cpm'];f=z['f'];leads=z['leads'];parent=z['parent'];membership=csr_matrix(z['member'].astype(float))
    cancers=np.unique(keys[:,0]);gran=np.isin(cancers,['CRC','NSCLC','HNSCC','PDAC']);arrays=[]
    for cancer in cancers:
        idx=np.where(keys[:,0]==cancer)[0];v=np.ascontiguousarray(cpm[idx].reshape(len(idx),-1).T);order=np.argsort(v,axis=1).astype('uint8')
        arrays.append((np.ascontiguousarray(np.take_along_axis(v,order,axis=1)),order,f[idx],leads[idx]))
    rng=np.random.default_rng(20261211);rows=[]
    for b in range(draws+1):
        dens=[];freq=[];frac=[]
        for vals,order,fr,lead in arrays:
            n=len(fr);take=rng.integers(0,n,n) if b else np.arange(n)
            med=median_profile(vals,order,np.bincount(take,minlength=n)).reshape(7,-1)
            den=med.sum(axis=1,keepdims=True);med=np.divide(med*1e6,den,out=np.zeros_like(med),where=den>0).astype('float32')
            target=np.median(fr[take],axis=0);norm=(target/target.sum()).astype('float32').astype(float);norm/=norm.sum();sm=membership.dot(med.T);mols=sm*norm
            target_mass=mols[np.arange(len(parent)),parent];other=mols.sum(axis=1)-target_mass
            with np.errstate(invalid='ignore',divide='ignore'):
                R=np.where(mols.sum(axis=1)<=0,np.nan,np.where(norm[parent]>0,sm[np.arange(len(parent)),parent]*(1-norm[parent])/other,0.))
            R[~np.isfinite(R)]=np.nan;dens.append(R.round(6));frac.append(target[parent])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');freq.append(np.nanmean(lead[take],axis=0))
        dens=np.array(dens);freq=np.array(freq);truth=(freq>=.5);scores=[];priors=[];sw=[]
        for c in range(len(cancers)):
            train=np.arange(len(cancers))!=c;eligible=train[:,None]&((parent[None,:]!=0)|gran[:,None])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                R=np.nan_to_num(np.nanmedian(np.where(eligible,dens,np.nan),axis=0));prior=np.nanmedian(np.where(eligible,freq,np.nan),axis=0)
            ff=frac[c];q=ff*R; scores.append(q/(q+1-ff));priors.append(prior)
            positives=truth[train].sum(axis=0);sw.append((positives>0)&(positives<train.sum()))
        y=truth.ravel();p=np.ravel(priors);a=np.ravel(scores);ss=np.ravel(sw)
        rows.append([b,roc_auc_score(y,a),roc_auc_score(y,p),roc_auc_score(y,a)-roc_auc_score(y,p),roc_auc_score(y[ss],a[ss])-roc_auc_score(y[ss],p[ss])])
        if b%50==0:print(b,rows[-1],flush=True)
    pd.DataFrame(rows,columns=['draw','exact_AUC','prior_AUC','difference_all','difference_switchers']).to_csv(out,sep='\t',index=False)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('input');parser.add_argument('output');parser.add_argument('--draws',type=int,default=400);args=parser.parse_args();run(args.input,args.output,args.draws)
