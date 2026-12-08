"""Group uncertainty, patient-score evaluation and strictly matched permutations."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from cohort import P15,P6,SETS,key,read_mat,write_mat,save_json

def col(frame,label):
    hits=[s for s in frame.columns if key(s)==key(label)]
    if len(hits)!=1:raise ValueError(f"Cannot resolve cell type {label} in returned columns")
    return hits[0]

def one_file(folder,pattern):
    paths=list(folder.glob(pattern))
    if len(paths)!=1:raise ValueError(f"Expected one {pattern} in {folder}; found {len(paths)}")
    return paths[0]

def get_fractions(folder,ids,classes):
    p=one_file(folder,"*Results.txt");d=read_mat(p)
    if set(d.index)!=set(ids):raise ValueError("Fraction estimates do not cover these specimens")
    columns=[col(d,c) for c in classes]; ans=d.loc[ids,columns].copy();ans.columns=classes
    if not np.isfinite(ans.values).all() or ans.min().min()<0 or not np.allclose(ans.sum(1),1,atol=.015):
        raise ValueError("Expected relative LM10 fractions with row sums near one")
    for k in ["P-value","Correlation","RMSE"]:
        q=[c for c in d if key(c)==key(k)]
        ans[k]=d.loc[ids,q[0]] if len(q)==1 else np.nan
    ans.index.name="Mixture"
    return ans

def get_profile(folder,cell,mode):
    m=read_mat(one_file(folder,"*GEPs_Filtered.txt" if mode=="filtered" else "*_GEPs.txt"))
    c=read_mat(one_file(folder,"*_GEPs_CVs.txt"))
    return pd.concat([m[col(m,cell)].rename("mean"),c[col(c,cell)].rename("cv")],axis=1)

def get_hires(folder,cell,ids):
    hits=[]
    for p in folder.glob("CIBERSORTxHiRes_*_Window*.txt"):
        stem=p.name.split("_Window")[0]
        prefix="CIBERSORTxHiRes_NA_"
        if stem.startswith(prefix) and key(stem[len(prefix):])==key(cell):hits.append(p)
    if len(hits)!=1:raise ValueError("Expected one neutrophil HiRes window output; inspect returned file names and window choices")
    d=read_mat(hits[0])
    if set(ids)!=set(d.columns):raise ValueError("HiRes patient keys differ from expression input")
    return d.loc[:,ids]

def simulate(nr,r,cfg):
    p=pd.concat({"NR":nr,"R":r},axis=1)
    allgenes=len(p)
    good=np.ones(len(p),dtype=bool)
    for name in ["NR","R"]:
        mu=p[name]["mean"];cv=p[name].cv
        good &= np.isfinite(mu)&(mu>=0)&(((cv>=0)&np.isfinite(cv))|(mu==0))
    q=p.loc[good].sort_index()
    info={"union_genes":allgenes,"joint_valid_genes":len(q),"missing_targets_before_GSVA":sorted(set(P15)-set(q.index))}
    if q.empty:raise ValueError("Group profiles have no jointly valid genes")
    rng=np.random.default_rng(cfg["simulation_seed"]);sim=[]
    for arm in ["NR","R"]:
        mu=q[arm]["mean"].to_numpy();cv=q[arm].cv.to_numpy()
        alpha=np.zeros(len(mu));nz=mu>0
        alpha[nz]=cv[nz]**2-1/mu[nz]
        info[arm+"_positive_means_at_poisson_boundary"]=int(((alpha<=0)&nz).sum())
        n=cfg["simulated_"+arm];nb=alpha>1e-10
        rates=np.broadcast_to(mu,(n,len(mu))).copy()
        if nb.any():
            rates[:,nb]=rng.gamma(1/alpha[nb],mu[nb]*alpha[nb],size=(n,int(nb.sum())))
        draws=rng.poisson(rates)
        sim.append(pd.DataFrame(draws.T,index=q.index,columns=[f"{arm}_{i:04}" for i in range(n)]))
    return pd.concat(sim,axis=1),info

def score_mat(engine,mat,sets,cfg,job):
    values=mat.to_numpy(float)
    if np.any(np.isfinite(values)&(values<0)):raise ValueError("Expected nonnegative linear gene expression")
    finite=np.isfinite(values).all(1)
    kept=mat.loc[finite];kept=kept[kept.max(axis=1)>kept.min(axis=1)]
    missing={k:sorted(set(gs)-set(kept.index)) for k,gs in sets.items()}
    usable={k:sets[k] for k in sets if not missing[k]}
    info={"samples":len(mat.columns),"genes_input":len(mat),"genes_used":len(kept),"missing_or_invariant":missing}
    if not usable:return pd.DataFrame(index=mat.columns),info
    write_mat(np.log2(1+kept) if cfg["gsva_log2p1"] else kept,job/"expression.tsv")
    (job/"sets.tsv").write_text("".join("\t".join([k,*v])+"\n" for k,v in usable.items()),encoding="utf8")
    engine.score(job)
    scores=read_mat(job/"scores.tsv")
    if set(scores.index)!=set(mat.columns) or set(scores.columns)!=set(usable) or not np.isfinite(scores.values).all():
        raise ValueError("GSVA output key or value mismatch")
    return scores.loc[mat.columns],info

def auc(y,z):
    y=np.asarray(y,bool);r=rankdata(z);a=int(y.sum());b=len(y)-a
    if not a or not b:raise ValueError("Both response classes are required")
    return float((r[y].sum()-a*(a+1)/2)/(a*b))

def patient_metrics(scores,labs,bulk):
    if "NeutIFN15" not in scores:return {"status":"not_estimable","reason":"incomplete variable 15-gene panel"}
    scores=scores.join(bulk.add_prefix("bulk_"),validate="one_to_one")
    if scores.isna().any().any():raise ValueError("Missing matched bulk scores")
    lab=labs.loc[scores.index]; y=lab.observed.to_numpy(bool)
    a=np.where(y)[0];b=np.where(~y)[0];rng=np.random.default_rng(71963)
    # All paired comparisons carry exactly the same resampled patient IDs.
    picks=np.c_[rng.choice(a,(2000,len(a))),rng.choice(b,(2000,len(b)))]
    fixed=np.arange(len(y))<len(a)
    est={c:auc(y,scores[c]) for c in scores}
    draws={c:np.array([auc(fixed,z) for z in scores[c].values[picks]]) for c in scores}
    perm=np.array([auc(lab[k],scores.NeutIFN15) for k in lab if k!="observed"])
    return {"status":"estimated","n":len(y),"responders":len(a),"auc":est,
            "stratified_patient_ci":{c:np.quantile(d,[.025,.975]).tolist() for c,d in draws.items()},
            "hires_minus_bulk":{c:{"delta":est["NeutIFN15"]-est[c],"ci":np.quantile(draws["NeutIFN15"]-draws[c],[.025,.975]).tolist()} for c in scores if c.startswith("bulk_")},
            "hires_fixed_score_permutation_p_upper":float((1+(perm>=est["NeutIFN15"]).sum())/(1+len(perm)))}
