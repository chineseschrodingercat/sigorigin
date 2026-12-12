"""Replay existing matched-source table and analyze the new aligned BayesPrism fits independently."""
from bp_inputs import *
from states import part
from sigorigin.audit import HGNC_ALIAS_MAP,traffic_light_from_share
import ast,hashlib
SIX_LINS=LIN[:6];GRAN_CANCERS={'CRC','NSCLC','PDAC','HNSCC'}
b_genes=atlas.genes;b_cancers=atlas.cancers;b_cpm=atlas.cancer_cpm
source=REPO/'analysis/pan_literature_audit/deconv_05_unified_deconv_and_semisynth.py'
tree=ast.parse(source.read_text(encoding='utf8'))
defs=[el for el in tree.body if isinstance(el,ast.FunctionDef) and el.name in ('load_bp','build_refpost_and_subhires_cpm','per_sample_fhat','resolve_ix','score_log2_mean')]
assert len(defs)==5
exec(compile(ast.Module(body=defs,type_ignores=[]),'<supplied deconvolution functions>','exec'),globals())
def scale(x):
 return 1e6*x/np.maximum(x.sum(axis=-1,keepdims=True),1)
def make(tag,cancer,raw,mode):
    global BP_IN,BP_OUT
    BP_IN=idir;BP_OUT=BPD/('seed_'+str(mode))
    co='BRCA_Wu' if tag=='BRCA24' else tag
    g,mm=raw[co]
    if tag=='BRCA24':
        orig=tab('brca24_physical_bulk_deconv_bayesprism')
        b=loadbr();pats=sorted(set(b.columns)&set(mm))
    else:
        orig=tab('granulocyte_tumors_deconv_bayesprism').query('cohort==@tag')
        pats=sorted(mm)
    bp,up,Z,U=load_bp(tag,pats)
    old_mix=pd.read_table(BP_IN/(tag+'_mixture.tsv'),index_col=0).loc[pats]
    actual=pd.read_table(BP_OUT/(tag+'_actual_input.tsv.gz'),index_col=0).loc[pats]
    assert set(actual.columns)==set(bp)==set(up)
    gs=pd.Index(sorted(actual.columns))
    assert len(gs.difference(g))==0 and len(gs.difference(b_genes))==0
    np.testing.assert_array_equal(old_mix[gs],actual[gs])
    data=np.stack([mm[p][:,g.get_indexer(gs)] for p in pats]).astype(float);lin=scale(data)
    if tag!='BRCA24':
        np.testing.assert_allclose(old_mix.loc[pats,gs],data.sum(1),rtol=1e-12,atol=1e-12)
    mix=actual[gs].to_numpy(float)
    idx=gs
    if tag=='BRCA24':np.testing.assert_array_equal(np.nan_to_num(b.loc[gs,pats].to_numpy().T),mix)
    bulk=scale(mix)
    fhat=per_sample_fhat(pd.DataFrame(mix.T,index=idx,columns=pats),'nnls',[cancer]).loc[pats,SIX_LINS].to_numpy()
    rx,rp,sub=build_refpost_and_subhires_cpm(bulk,idx,cancer,fhat)
    assert set(gs).issubset(rx)
    bpix=bp.get_indexer(gs);upix=up.get_indexer(gs);rix=rx.get_indexer(gs);bix=idx.get_indexer(gs)
    res=[];summary=[];checks=[]
    th=pd.read_table(BP_OUT/(tag+'_theta_final.tsv'),index_col=0).loc[pats]
    prediction=tab('loco_with_bulk_fhat_and_medratio')
    medf=atlas.estimate_bulk_f(pd.DataFrame(mix.T,index=idx,columns=pats),estimator='median_ratio',exclude_cancers=[cancer])['median_f_hat']
    print(tag,mode,len(gs),len(pats),'neut fraction rho',rho(th.Neutrophil,data[:,0,:].sum(1)/data.sum((1,2))) if tag!='BRCA24' else 'not evaluated',flush=True)
    for v in orig.itertuples():
        s,par=v.signature,v.named_parent;k=LIN.index(par)
        ix=resolve_ix(gs,members[s])
        if len(ix)<2:raise ValueError((s,len(ix)))
        ok=(data[:,k].sum(1)>0)&(data[:,2].sum(1)>0)
        scores={'target':score_log2_mean(lin[ok,k,:],ix),'epithelial':score_log2_mean(lin[ok,2,:],ix),
                'direct':score_log2_mean(bulk[ok][:,bix],ix),'bp_gibbs':score_log2_mean(Z[par][ok][:,bpix],ix),
                'bp_upd':score_log2_mean(U[par][ok][:,upix],ix),'refpost':score_log2_mean(rp[par][ok][:,rix],ix),'subhires':score_log2_mean(sub[par][ok][:,rix],ix)}
        w=data[ok][:,:,ix].sum(axis=2);mass=w.sum(1)
        sh=np.divide(w[:,k],mass,out=np.full(len(mass),np.nan),where=mass>0)
        full=v.brca_sc_mol_share if tag=='BRCA24' else v.med_mol_share
        old_tier=v.tl_brca if tag=='BRCA24' else v.tl
        uid=dict(cohort=tag,signature=s,parent=par,control=s=='IFN-gamma-6')
        frame=pd.DataFrame(scores).assign(patient=np.array(pats)[ok],molecular=sh,**uid)
        res.append(frame)
        r=dict(**uid,n=int(ok.sum()),n_genes=len(ix),eval_genes=';'.join(gs[ix]),label=old_tier,original_share=full,aligned_share=np.nanmedian(sh),aligned_tier=traffic_light_from_share(np.nanmedian(sh)))
        for key,f in [('nnls',np.median(fhat[:,k])),('median_ratio',medf[par])]:
            ir=atlas.predict_eq1_share(members[s],par,f,exclude_cancers=[cancer])
            r['share_'+key]=ir['mol_share_hat'];r['tier_'+key]=ir['traffic_light']
        for name,y in scores.items():
            if name in ['target','epithelial']:continue
            rec=part(y,scores['target'],scores['epithelial'],8)
            ble=part(y,scores['epithelial'],scores['target'],8)
            r['par_epi_'+name]=rec;r['bleed_epi_'+name]=ble;r['abs_'+name]=abs(ble)
            r['gain_'+name]=rec-r['par_epi_direct']





        summary.append(r)
    return pd.DataFrame(summary),pd.concat(res),pd.DataFrame(checks)
def analyze(mode,raw):
    a=[];u=[];qc=[]
    for tag,cancer in [('CRC','CRC'),('NSCLC_Salcher','NSCLC'),('BRCA24','Breast')]:
        s,v,ch=make(tag,cancer,raw,mode);a.append(s);u.append(v);qc.append(ch)
    y=pd.concat(a);pts=pd.concat(u)





    save(y,'deconv_'+str(mode)+'_lists');save(pts,'deconv_'+str(mode)+'_patients')
    r=[]
    for scope,q in [('CRC_NSCLC',y[y.cohort!='BRCA24'])]+list(y.groupby('cohort')):
        for include in [True,False]:
            t=q if include else q[~q.control]
            for key in ['label','aligned_tier','tier_nnls','tier_median_ratio']:
                for tier,h in t.groupby(key):
                    for method in ['direct','bp_gibbs','bp_upd','refpost','subhires']:
                        r.append(dict(seed=mode,scope=scope,control_included=include,grouping=key,tier=tier,n=len(h),method=method,recovery=h['par_epi_'+method].median(),paired_gain=h['gain_'+method].median(),absolute_residual=h['abs_'+method].median(),signed_residual=h['bleed_epi_'+method].median(),n_finite=h['par_epi_'+method].notna().sum()))
    x=pd.DataFrame(r);save(x,'deconv_'+str(mode)+'_summary')
    print(x.query("scope=='CRC_NSCLC' & ~control_included & grouping=='aligned_tier' & tier!='AMBER'")[['tier','n','method','recovery','paired_gain','absolute_residual']].round(4).to_string(index=False))
if __name__=='__main__':
    a=read_atlas(False)
    for mode in sys.argv[1:] or ['123']:analyze(mode,a)
