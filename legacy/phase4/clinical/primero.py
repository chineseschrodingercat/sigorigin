"""Frozen scores in authentic pre-ICI PAXgene whole blood vs paired laboratory neutrophil counts."""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

from aiba_paired import corrboot


HERE=Path(__file__).resolve().parent;O=HERE/'results';S=HERE/'sources';ROOT=HERE.parents[1]
SEED=20261122


def main():
    with zipfile.ZipFile(S/'PRIMERO_processed_WB_and_clinical.zip') as z:
        assert z.testzip() is None
        counts=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('_gene_counts.tsv'))),sep='\t',index_col=0)
        clinic=pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('_sample_anno.tsv'))),sep='\t',index_col='Sample_id')
    assert counts.index.is_unique and counts.columns.is_unique and set(counts.index)==set(clinic.index) and len(counts)==145
    assert np.issubdtype(counts.to_numpy().dtype,np.integer) and counts.values.min()>=0
    lib=pd.read_csv(ROOT/'phase0/clinical/results/signature_gene_coverage.csv');h=pd.read_csv(S/'HGNC_complete.tsv',sep='\t',
        usecols=['symbol','prev_symbol','ensembl_gene_id','hgnc_id','status']);h=h[h.status.eq('Approved')]
    panels={};cov=[]
    for name,rows in lib.groupby('signature',sort=False):
        measured=[]
        for gene in rows.gene:
            hits=h[h.symbol.eq(gene)];method='approved_symbol'
            if hits.empty:
                hits=h[h.prev_symbol.fillna('').str.split('|',regex=False).apply(lambda a:gene in a)];method='previous_symbol'
            assert len(hits)==1;row=hits.iloc[0];key=row.ensembl_gene_id
            if key in counts.columns:
                assert len(h[h.ensembl_gene_id.eq(key)])==1;measured.append(key)
            cov.append({'signature':name,'requested_gene':gene,'approved_gene':row.symbol,'HGNC_ID':row.hgnc_id,'ensembl_id':key,
                        'mapping':method,'measured':key in counts.columns})
        assert len(set(measured))==len(measured) and len(measured)>=np.ceil(.8*len(rows));panels[name]=measured
    cc=pd.DataFrame(cov);cc.to_csv(O/'PRIMERO_gene_coverage.csv',index=False)
    known=pd.read_csv(ROOT/'phase2/external/human_reference_target_gene_ids.csv');c=cc.merge(known,left_on='requested_gene',right_on='gene');assert (c.ensembl_id==c.ensembl).all()
    ranks=counts.rank(pct=True,method='average',axis=1);scores=pd.DataFrame({m:ranks[genes].mean(axis=1) for m,genes in panels.items()});scores.index.name='Sample_id'
    scores.to_csv(O/'PRIMERO_whole_blood_scores_before_join.csv');d=scores.join(clinic,validate='one_to_one');canc='Primary_diagnosis';resp='Best_response_coupled_baseline_ICI_RECIST'
    used=['Leukocytes','Neutrophils','Lymphocytes','Monocytes','Eosinophils','Basophils','Unripe_granulocytes']
    for u in used:d[u]=pd.to_numeric(d[u],errors='coerce')
    diff=d[used].dropna();err=diff[used[1:]].sum(axis=1)-diff.Leukocytes;bad=err.abs().gt(1);cross=d[d.Neutrophils.notna()];assert len(cross)==45
    assert cross.Neutrophils.le(cross.Leukocytes).all()
    results=[];deltas=[];rng=np.random.default_rng(SEED)
    for tag,s in [('all_available_ANC',cross),('NSCLC',cross[cross[canc].eq('NSCLC')]),('without_discordant_CBC_row',cross.drop(err[bad].index))]:
        n=len(s);idx=rng.integers(n,size=(10000,n)); target=s.Neutrophils.to_numpy()
        effects={};resamples={}
        for m in panels:
            v=s[m].to_numpy();b=corrboot(v,target,idx);full=spearmanr(v,target)
            effects[m]=full.statistic;resamples[m]=b
            rank=pd.DataFrame({'rank_score':rankdata(v),'rank_count':rankdata(target)},index=s.index);cent=rank-rank.groupby(s[canc]).transform('mean')
            results.append({'subset':tag,'marker':m,'n':n,'rho':full.statistic,'low':np.nanquantile(b,.025),'high':np.nanquantile(b,.975),
                            'two_sided_P':full.pvalue,'rho_within_cancer_centered_ranks':cent.corr().iloc[0,1]})
        paired_delta=resamples['NeuAbundance']-resamples['NeutIFN15'];deltas.append({'subset':tag,'n':n,'estimand':'rho_abundance_ANC_minus_rho_IFN15_ANC',
            'difference':effects['NeuAbundance']-effects['NeutIFN15'],'low':np.nanquantile(paired_delta,.025),'high':np.nanquantile(paired_delta,.975)})
    assay=[]
    for tag,s in [('CR_PR_vs_PD_exclude_SD',d[d[resp].ne('SD')]),('CR_PR_vs_SD_PD',d)]:
        positive=s[resp].isin(['PR','CR']);p=s[positive];n=s[~positive];rng=np.random.default_rng(SEED)
        ix=rng.integers(len(p),size=(10000,len(p)));iz=rng.integers(len(n),size=(10000,len(n)))
        for m in panels:
            a=p[m].to_numpy();b=n[m].to_numpy();pair=(a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:]);dist=pair[ix[:,:,None],iz[:,None,:]].mean(axis=(1,2));num=0.;den=0
            for _,x in s.groupby(canc):
                aa=x.loc[x[resp].isin(['PR','CR']),m].to_numpy();bb=x.loc[~x[resp].isin(['PR','CR']),m].to_numpy();num+=((aa[:,None]>bb[None,:])+.5*(aa[:,None]==bb[None,:])).sum();den+=len(aa)*len(bb)
            assay.append({'subset':tag,'marker':m,'responders':len(p),'others':len(n),'AUC':pair.mean(),'low':np.quantile(dist,.025),'high':np.quantile(dist,.975),
                          'within_cancer_AUC_pair_weighted':num/den})
    pd.DataFrame(results).to_csv(O/'PRIMERO_scores_vs_measured_neutrophils.csv',index=False);pd.DataFrame(assay).to_csv(O/'PRIMERO_response_AUC.csv',index=False)
    pd.DataFrame(deltas).to_csv(O/'PRIMERO_ANC_paired_correlation_difference.csv',index=False)
    d[[*panels,canc,resp,*used]].to_csv(O/'PRIMERO_case_level_scores_ANC_outcome.csv')
    audit={'source':'https://zenodo.org/records/14902818','gene_background':len(counts.columns),'matched_all_whole_blood':len(d),'valid_neutrophils':len(cross),
           'ANC_by_cancer':cross[canc].value_counts().to_dict(),'ANC_missing_by_cancer':d[d.Neutrophils.isna()][canc].value_counts().to_dict(),
           'positive_ANC_less_or_equal_to_total_WBC':bool(((cross.Neutrophils>0)&(cross.Neutrophils<=cross.Leukocytes)).all()),
           'fully_numeric_diff_and_WBC':len(diff),'median_abs_diff_sum_vs_total':abs(err).median(),'diff_sum_minus_WBC_abs_above_1':err[bad].to_dict(),
           'complete_15_reference_mapping_crosschecks':int(c['requested_gene'].nunique()),'coverage':{k:len(g) for k,g in panels.items()},
           'paired_tumor_expression_verified':False,'absolute_units':'Annotated laboratory cell counts, not cell fractions. No explicit physical unit assumed for reporting ranks.'}
    (O/'PRIMERO_measurement_audit.json').write_text(json.dumps(audit,indent=2,default=float)+'\n',encoding='utf8');print(pd.DataFrame(results).query('subset=="all_available_ANC"').round(3).to_string(index=False));print(pd.DataFrame(assay).query('marker=="NeutIFN15"').round(3).to_string(index=False));print(audit)


if __name__=='__main__':main()
