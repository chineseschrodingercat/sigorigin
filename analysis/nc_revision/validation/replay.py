"""Reproduce the reported validation analyses from the accompanying de-identified source archive."""
from pathlib import Path
import argparse, json, zipfile, shutil, os, sys, subprocess, hashlib
import pandas as pd, numpy as np
BASE=Path(__file__).resolve().parent
def prepare(src,work):
    if work.exists() and any(work.iterdir()):raise FileExistsError("Choose a new empty working directory, separate from the source files.")
    work.mkdir(parents=True,exist_ok=True)
    dest=work/'source'
    if src.is_dir():shutil.copytree(src,dest)
    else:
        with zipfile.ZipFile(src) as z:
            assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
            for m in z.namelist():
                if dest not in (dest/m).resolve().parents:raise ValueError('Untrusted member path')
            z.extractall(dest)
    hashes=dest/'checksums.tsv'
    if hashes.is_file():
        for row in pd.read_table(hashes).itertuples():
            assert hashlib.sha256((dest/row.path).read_bytes()).hexdigest()==row.sha256,row.path
    shutil.copytree(dest/'validation',work/'results')
    shutil.copytree(dest/'validation/bp_inputs',work/'evidence/matched_bp/bp_inputs')
    (work/'qa').mkdir()
def execute(work,script,*args):
    print('Running',script,*args,flush=True)
    log=work/'qa'/(script+'.log')
    with log.open('w',encoding='utf8') as f:
        rc=subprocess.run([sys.executable,'-X','utf8',str(BASE/(script+'.py')),*args],cwd=work,stdout=f,stderr=subprocess.STDOUT)
    if rc.returncode:raise RuntimeError(script+'\n'+log.read_text(encoding='utf8')[-1700:])
def compare(work,table,keys,fields,tol=2e-7):
    def load(p):return pd.read_table(p/(table+'.tsv')).set_index(keys).sort_index()
    a,b=load(work/'source/validation'),load(work/'results')
    assert a.index.is_unique and a.index.equals(b.index),(table,len(a),len(b))
    for field in fields:
        np.testing.assert_allclose(a[field].astype(float),b[field].astype(float),atol=tol,rtol=tol,equal_nan=True,err_msg=f'{table}: {field}')
    print('Reproduced',table,len(b),'rows',flush=True)
def verify(work):
    r=lambda name:pd.read_table(work/'results'/(name+'.tsv'))
    actual={}
    h=r('GSE143584_rank_patient')
    a,b=h['Fibroblast S05'],h['Fibroblast S03']
    joint=(a.gt(0)&b.lt(0)).sum()
    assert joint==len(a)==h.patient_id.nunique()==123
    opts=r('Fig_5e_microdissection')
    for col in opts.columns:np.testing.assert_allclose(opts[col],h[col])
    actual['pancreatic_pairs']=[int(joint),float(a.median()),float(b.median()),float((a-b).median())]
    contrasts=r('physical_signature_inputs')
    for source,expected in [('lung',.872),('pdac',.804)]:
        z=contrasts[contrasts.dataset==source]
        coeff=z.leading_full.corr(z.paired_score,method='spearman')
        assert len(z)==131 and round(coeff,3)==expected
        actual[source+'_correlation']=coeff
    pr=r('pruning_outer');q=pr[pr.train_pass]
    actual['nested']=[len(pr),int(pr.train_fail.sum()),len(q),q.signature.nunique(),int((q.gain>.01).sum()),int(q.paired_pass.sum()),int(q.pass_half.sum())]
    assert actual['nested']==[1098,500,127,23,119,99,76]
    four=r('four_endpoints');e=four[four.tier_exact=='GREEN']
    actual['external']=[len(four),len(e),int(e.hit_lead.sum()),int(e.hit_rankmaj.sum()),int(e.hit_rnamaj.sum())]
    assert actual['external']==[488,183,179,85,166]
    pair=r('pair_variants')
    for origin,n in [('atlas',12),('new',11)]:
        g=pair[(pair.source==origin)&(pair.comparison=='original')&(pair.group=='shared')]
        assert len(g)==n and (g.lead_second>g.lead_first).sum()==n
        actual['programs_'+origin]=[n,g.lead_first.median(),g.lead_second.median()]
    t=r('Fig_S20f_paired_responses')
    assert len(t)==13 and (t.filtered<t.unfiltered).all()
    assert (t[t.cohort=='GSE306664'].filtered>t[t.cohort=='GSE306664'].matched).all()
    actual['donors']=t.groupby('cohort')[['unfiltered','filtered','matched']].median().to_dict()
    pairs=r('deconv_123_patients')
    lists=r('deconv_123_lists').set_index(['cohort','signature'])
    keys=['cohort','signature']
    target=pairs.groupby(keys)[['target','epithelial','direct','bp_gibbs','bp_upd','refpost','subhires']].corr(method='spearman')
    ep=target.xs('epithelial',level=2).reindex(lists.index)
    ta=target.xs('target',level=2).reindex(lists.index)
    pe=ep.target
    def partial(u,v):return (u-pe*v)/np.sqrt((1-pe**2)*(1-v**2))
    for m in ['direct','bp_gibbs','bp_upd','refpost','subhires']:
        np.testing.assert_allclose(partial(ta[m],ep[m]),lists['par_epi_'+m],atol=1e-8)
        np.testing.assert_allclose(partial(ep[m],ta[m]),lists['bleed_epi_'+m],atol=1e-8)
    test=lists.reset_index().query('~control')
    test['paired']=test.par_epi_bp_gibbs-test.par_epi_direct
    for physical,n,expected in [(False,262,.211),(True,113,.062)]:
        group=test[test.cohort.eq('BRCA24')==physical]
        med=group.groupby('aligned_tier').paired.median()
        dif=med.GREEN-med.RED
        assert len(group)==n and round(dif,3)==expected
        actual['physical' if physical else 'pseudobulk']=[n,dif]
    cc=r('clinical_rerun_scores')
    assert len(cc)==819 and cc.response_class.sum()==239 and cc.study.nunique()==9
    actual['response']=r('clinical_metric_meta').set_index('measure').pooled.to_dict()
    sm=r('simulation_pathways')
    actual['simulation_bulk_32']=r('simulation_32_seeds').to_dict('records')
    assert set(sm.level)=={'bulk','neutrophil'}
    return actual
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('work',type=Path,help="New empty folder for all work and extracted data")
    p.add_argument('--extended',action='store_true',help="Recompute paired selection, nested screening, external endpoints and fixed-fit patient resampling")
    p.add_argument('--resume',action='store_true',help="Reuse source and results in a previously prepared scratch directory")
    opt=p.parse_args()
    work=opt.work.resolve()
    if not opt.resume:prepare(opt.source.resolve(),work)
    if not (work/'source/validation/atlas_umi.npz').is_file():raise FileNotFoundError('Missing source archive or incorrect work directory')
    os.environ.update(SIGORIGIN_WORK=str(work),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    execute(work,'clinical_metrics')
    compare(work,'clinical_metric_meta',['measure'],['pooled','ci_low','ci_high'])
    execute(work,'endpoints')
    compare(work,'LOCO_tier_summary',['subset','tier'],['n','lead','majority','molecule_majority'])
    compare(work,'noise200',['perturbation','sd_factor','draw'],['auc'])
    compare(work,'split_1000',['subset','measure'],['median','q025','q975'])
    if opt.extended:
        for script,table,keys,fields in [
          ('nested','pruning_outer',['held_out_cancer','signature'],['train_pass','n_kept','pruned_pct_leads','fold_rho_pd','fold_prho_ctrl_a','paired_pass','pass_half']),
          ('nested_match','pruning_passed_matched',['held_out_cancer','signature'],['matched_gain']),
          ('states','controlled_state_byset',['source','pair'],['within_lead','cross_lead','orig_within','orig_cross','external_within','external_cross']),
          ('pair_controls','pair_variants',['source','pair','comparison'],['lead_first','lead_second','state_first','state_second']),
          ('transfer_audit','four_endpoints',['cohort','signature'],['lead_rate','frac_rankmaj','frac_rnamaj']),
          ('study_sensitivity','study_cluster_summary',['effect'],['point','lo','hi']),
          ('bp_boot','BP_bootstrap_123',['scope','grouping','method','measure'],['point','lo','hi'])]:
            execute(work,script);compare(work,table,keys,fields)
    actual=verify(work);actual['extended']=opt.extended
    (work/'verification.json').write_text(json.dumps(actual,indent=2,allow_nan=False),encoding='utf-8')
    print('All requested checks passed. See',work/'verification.json')
if __name__=='__main__':main()
