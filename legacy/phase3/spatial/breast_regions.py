"""Directly observed regional MS protein measurements in the public breast atlas."""
from pathlib import Path
import math
import re
import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import binomtest

BASE = Path(__file__).resolve().parent
SRC, OUT = BASE / 'sources', BASE / 'results'
PANEL = 'IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
TARGETS = ['CEACAM8', 'FCGR3B', 'MPO', 'ELANE', 'PRTN3', 'CTSG', 'LTF', 'PTPRC', 'CD68', 'KRT8', 'CD3D'] + PANEL
PROBES4 = ['MX1', 'ISG15', 'IFIT3', 'IFIT2']
META = pd.read_excel(SRC / '41467_2025_65477_MOESM3_ESM.xlsx', sheet_name='S1B', header=1).set_index('Region')


def extract():
    sh = openpyxl.load_workbook(SRC / '41467_2025_65477_MOESM11_ESM.xlsx', read_only=True, data_only=True)['S9A']
    rows = iter(sh.values)
    next(rows)
    header = list(next(rows))
    region_names = [c for c in header if isinstance(c, str) and re.fullmatch(r'BC\d+R\d+', c)]
    assert len(region_names) == 280 and set(META.index) == set(region_names)
    cols = {key: header.index(key) for key in ['Only identified by site', 'Reverse', 'Potential contaminant', 'Unique peptides', 'Protein IDs', 'Gene names', 'id']}
    valid_values, candidates = [], []
    for row in rows:
        rawgenes = row[cols['Gene names']]
        if not rawgenes or any(str(row[cols[k]]).strip() == '+' for k in ('Only identified by site', 'Reverse', 'Potential contaminant')):
            continue
        genes = set(str(rawgenes).split(';'))
        values = np.array(row[:len(region_names)], dtype=float)
        if len(genes) == 1:
            valid_values.append(values)
        found = sorted(genes.intersection(TARGETS))
        if found:
            info = {'genes':rawgenes,'match':';'.join(found),'single_gene':len(genes)==1,'protein_ids':row[cols['Protein IDs']],'n_observed_all':int(np.isfinite(values).sum()),'unique_peptides':row[cols['Unique peptides']],'row_id':row[cols['id']]}
            candidates.append((info, values))
    levels = pd.DataFrame(index=region_names)
    loading = np.nanmedian(np.vstack(valid_values), axis=0)
    levels['loading_log2'] = loading
    rows_out = []
    for gene in TARGETS:
        choices = [(i,v) for i,v in candidates if i['match']==gene and i['single_gene'] and (i['unique_peptides'] or 0) >= 1]
        choices.sort(key=lambda x:(-x[0]['n_observed_all'],-x[0]['unique_peptides'],x[0]['row_id']))
        if choices:
            info, values = choices[0]
            rows_out.append(dict(gene=gene, **info))
            levels[gene] = values - loading
        else:
            rows_out.append({'gene':gene,'n_observed_all':0})
            levels[gene] = np.nan
    pd.DataFrame(rows_out).to_csv(OUT/'breast_ms_target_coverage.tsv', sep='\t',index=False)
    pd.DataFrame([i for i,_ in candidates]).to_csv(OUT/'breast_ms_candidate_protein_groups.tsv',sep='\t',index=False)
    return META.join(levels,how='left',validate='one_to_one')


def corr(a,b,adjust=None):
    x=pd.concat([a,b]+([] if adjust is None else [adjust]),axis=1).dropna()
    lastcol=x.shape[1]
    if len(x) < (4 if adjust is None else 6) or any(x.iloc[:,i].nunique()<2 for i in range(lastcol)):
        return np.nan,len(x)
    ranks=x.rank(method='average').to_numpy()
    if adjust is not None:
        design=np.column_stack([np.ones(len(x)),ranks[:,2]])
        ranks=ranks[:,:2]-design@np.linalg.lstsq(design,ranks[:,:2],rcond=None)[0]
    if min(ranks[:,:2].std(axis=0))<1e-8:
        return np.nan,len(x)
    return float(np.corrcoef(ranks[:,0],ranks[:,1])[0,1]),len(x)


def summarize(z):
    values=z['rho'].dropna().to_numpy()
    finite=values[~np.isclose(values,0,atol=1e-12)]
    rng=np.random.default_rng(21831)
    if not len(values):
        return pd.Series({'eligible':0,'positive':0,'ties':0,'median_rho':np.nan,'bootstrap_lo':np.nan,'bootstrap_hi':np.nan,'p_sign':np.nan,'regions_with_eligible_patients':0})
    ci=np.quantile(np.median(rng.choice(values,size=(10000,len(values)),replace=True),axis=1),[.025,.975])
    return pd.Series({'eligible':len(values),'positive':int((finite>0).sum()),'ties':len(values)-len(finite),'median_rho':np.median(values),'bootstrap_lo':ci[0],'bootstrap_hi':ci[1],'p_sign':binomtest((finite>0).sum(),len(finite)).pvalue if len(finite) else np.nan,'regions_with_eligible_patients':int(z.loc[z.rho.notna(),'n'].sum())})


def analyze():
    d=extract()
    inv=pd.to_numeric(d.Grade,errors='coerce').isin([1,2,3])
    included=[g for g in PANEL if d.loc[inv,g].notna().any()]
    center=d.loc[inv,TARGETS].median()
    centered=d[TARGETS]-center
    d['n_IFN15']=d[included].notna().sum(axis=1)
    d['IFN15']=centered[included].mean(axis=1).where(d.n_IFN15>=math.ceil(len(included)/2))
    if set(PROBES4).issubset(included):
        d['IFN4']=centered[PROBES4].mean(axis=1).where(centered[PROBES4].notna().sum(axis=1)>=2)
        d['IFN4_complete']=centered[PROBES4].mean(axis=1,skipna=False)
    d['MPO_ELANE']=centered[['MPO','ELANE']].mean(axis=1,skipna=False)
    d.to_csv(OUT/'breast_ms_regions.tsv',sep='\t',index_label='Region')
    rows=[]
    for eligible, label in [(inv,'invasive'),(pd.Series(True,index=d.index),'all_regions')]:
        for patient, allrows in d.groupby('Patient',sort=True):
            val=allrows.loc[eligible & (d.Patient==patient)]
            for identity in ['CEACAM8','FCGR3B','MPO_ELANE','MPO','ELANE','PTPRC','CD68','KRT8','CD3D']:
                for control in [None,'PTPRC','CD68','Tumor region purity (ESTIMATE)']:
                    rho,n=corr(val[identity],val.IFN15,None if control is None else pd.to_numeric(val[control],errors='coerce'))
                    rows.append(dict(pathology=label,patient=patient,identity=identity,adjust=control or 'none',n_total=len(val),n=n,rho=rho))
    per=pd.DataFrame(rows)
    per.to_csv(OUT/'breast_ms_within_patient.tsv',sep='\t',index=False)
    summar=per.groupby(['pathology','identity','adjust']).apply(summarize,include_groups=False).reset_index()
    summar.to_csv(OUT/'breast_ms_summary.tsv',sep='\t',index=False)
    rows=[]
    for (patient,tmt),v in d[inv].groupby(['Patient','TMT set']):
        for identity in ['CEACAM8','FCGR3B','MPO_ELANE','MPO','ELANE']:
            rho,n=corr(v[identity],v.IFN15)
            rows.append(dict(patient=patient,tmt_set=tmt,identity=identity,n=n,rho=rho))
    sets=pd.DataFrame(rows);sets.to_csv(OUT/'breast_ms_within_TMT_set.tsv',sep='\t',index=False)
    within=sets.dropna(subset='rho').groupby(['patient','identity'],as_index=False).agg(rho=('rho','median'),n=('n','sum'))
    if len(within):
        within.groupby('identity').apply(summarize,include_groups=False).to_csv(OUT/'breast_ms_within_TMT_summary.tsv',sep='\t')
    matched=[]; all_anchors=[]
    for patient,grp in d[inv & d.CEACAM8.notna() & d.IFN15.notna()].groupby('Patient'):
        if len(grp)<4: continue
        for marker in ['CEACAM8','MPO','ELANE','MPO_ELANE','PTPRC','CD68']:
            for ifn in ['IFN15','IFN4','IFN4_complete']:
                rho,n=corr(grp[marker],grp[ifn])
                matched.append(dict(patient=patient,marker=marker,ifn=ifn,rho=rho,n=n,
                                    n_eligible_CD66b_ROI=len(grp),n_tmt=grp['TMT set'].nunique()))
        common=grp.dropna(subset=['CEACAM8','MPO','ELANE','MPO_ELANE','IFN15'])
        if len(common)>=4:
            for marker in ['CEACAM8','MPO','ELANE','MPO_ELANE']:
                rho,n=corr(common[marker],common.IFN15)
                all_anchors.append(dict(patient=patient,marker=marker,rho=rho,n=n))
    matched=pd.DataFrame(matched)
    matched.to_csv(OUT/'breast_ms_CD66b_matched.tsv',sep='\t',index=False)
    matched.groupby(['marker','ifn']).apply(summarize,include_groups=False).to_csv(OUT/'breast_ms_CD66b_matched_summary.tsv',sep='\t')
    all_anchors=pd.DataFrame(all_anchors)
    all_anchors.to_csv(OUT/'breast_ms_all_anchors_identical_regions.tsv',sep='\t',index=False)
    all_anchors.groupby('marker').apply(summarize,include_groups=False).to_csv(OUT/'breast_ms_all_anchors_identical_summary.tsv',sep='\t')
    print('invasive, donors, measurable panel',int(inv.sum()),d.loc[inv,'Patient'].nunique(),included)
    print(summar[(summar.pathology=='invasive') & (summar.adjust=='none')].to_string(index=False))

if __name__=='__main__':
    analyze()
