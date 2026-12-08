"""Reconstruct compartment-specific scores from unmodified public GSE309368 10x matrices."""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import io
import json
import re
import tarfile

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix


out=Path(__file__).resolve().parent
geo_cache=out/'geo_inputs'
archive=geo_cache/'GSE309368_RAW.tar'
receipt='9220d2602a87621f3f5a0a09565e7bf7801797ed88be3f5c0af44b705331928c'
ifn='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
sets={'core':'FCGR3B CSF3R CXCR1 CXCR2 CEACAM8'.split(),'extra':'FPR1 FPR2 VNN2 MME G0S2 PGLYRP1'.split(),'my_core':'CD14 FCN1 CSF1R FCGR3A C1QA C1QB C1QC CD163 MRC1 CD1C FCER1A CLEC10A CLEC9A XCR1 CLEC4C LILRA4'.split(),'my_extra':'CTSS MS4A7 VCAN APOE'.split(),'rival':'CD3D CD3E TRAC MS4A1 CD79A EPCAM KRT8 KRT18 KRT19'.split()}
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt
samples={};gsm=None
with gzip.open(geo_cache/'GSE309368_family.soft.gz','rt',encoding='utf8') as f:
    for line in f:
        if line.startswith('^SAMPLE = '):gsm=line.strip().split(' = ')[-1]
        if gsm and line.startswith('!Sample_title = '):samples[gsm]=line.strip().split(' = ')[-1]

rows=[];pseudobulk=[];covered=[]
with tarfile.open(archive,'r:') as tar:
    for member in tar:
        m=re.fullmatch(r'(GSM\d+)_(HNSCC\d+|HD\d+)_(HD|LD|Tumor|tumor|T)_filtered_feature_bc_matrix\.h5',member.name,re.I)
        if not m:raise ValueError(member.name)
        gsm,donor,region=m.groups();region={'T':'Tumor','TUMOR':'Tumor','HD':'HD','LD':'LD'}[region.upper()]
        title=samples[gsm];subject=int(re.search(r'(\d+)',donor).group())
        if not re.search(fr'(patient|donor) {subject},',title,re.I):raise ValueError((member.name,title))
        expected={'HD':'high density','LD':'low density','Tumor':'tumor'}[region]
        assert expected in title
        binary=io.BytesIO(tar.extractfile(member).read())
        with h5py.File(binary,'r') as h:
            x=h['matrix'];names=x['features']['name'].asstr()[()];lookup={g:i for i,g in enumerate(names)}
            X=csc_matrix((x['data'][()],x['indices'][()],x['indptr'][()]),shape=x['shape'][()]).astype(np.int64)
        depth=np.asarray(X.sum(axis=0)).ravel();genes=np.diff(X.indptr)
        mt=np.asarray(X[np.char.startswith(names.astype(str),'MT-')].sum(axis=0)).ravel()/np.maximum(depth,1)
        groups={k:np.asarray((X[[lookup[g] for g in gs]]>0).sum(axis=0)).ravel() for k,gs in sets.items()}
        target=X[[lookup[g] for g in ifn]].toarray();ident=X[[lookup[g] for g in ['FCGR3B','CSF3R','CEACAM8']]].toarray()
        keys={'gsm':gsm,'patient':donor,'condition':'OCSCC' if donor.startswith('HNSCC') else 'healthy','compartment':region}
        rows.append({**keys,'sample_title':title,'original_matrix':member.name,'matrix_bytes':member.size,'original_cells':X.shape[1],'original_gene_rows':X.shape[0],'all_sample_IFN_gene_coverage':len(set(ifn)&set(names))})
        for qc_name,depth_min,mt_max in [('main',200,0.20),('low_input',100,0.30)]:
            ok=(genes>=50)&(depth>=depth_min)&(mt<=mt_max)
            my=(groups['my_core']>=2)&((groups['my_core']+groups['my_extra'])>=3)
            for rule,ncore in [('strict',2),('relaxed',1)]:
                nu=(groups['core']>=ncore)&((groups['core']+groups['extra'])>=3)
                neu=nu&~my&(groups['rival']<2);mmd=my&~nu&(groups['rival']<2)
                both=ok&nu&my&(groups['rival']<2)
                ctx={**keys,'qc':qc_name,'rule':rule}
                covered.append({**ctx,'library_cells':int(len(ok)),'qc_cells':int(sum(ok)),'Neu':int(sum(neu&ok)),'MMD':int(sum(mmd&ok)),'ambiguous_two_myeloid_labels':int(sum(both)),'unclassified':int(sum(ok&~neu&~mmd))})
                baseline_total=target[:,ok].sum()
                for group,valid in [('Neu',ok&neu),('MMD',ok&mmd),('all_other',ok&~(mmd|neu)),('all_recovered',ok)]:
                    sums=target[:,valid].sum(axis=1);library=int(sum(depth[valid]));denom=1e6/max(library,1)
                    pseudobulk.append({**ctx,'lineage':group,'n_cells':int(sum(valid)),'UMIs':library,'median_UMIs':float(np.median(depth[valid])) if valid.any() else np.nan,'target_UMIs':int(sum(sums)),'target_pct_of_library':100*sum(sums)/library if library else np.nan,'score':float(np.mean(np.log2(1+sums*denom))) if library else np.nan,'identity_score':float(np.mean(np.log2(1+ident[:,valid].sum(axis=1)*denom))) if library else np.nan,'target_pct_of_sample':100*sum(sums)/baseline_total if baseline_total else np.nan,**dict(zip(ifn,sums))})

pd.DataFrame(rows).to_csv(out/'GSE309368_public_sample_map.csv',index=False)
pd.DataFrame(covered).to_csv(out/'GSE309368_coverage.csv',index=False)
df=pd.DataFrame(pseudobulk);df.to_csv(out/'GSE309368_pseudobulk.csv',index=False)
df=df[df.condition.eq('OCSCC')];contrast_rows=[]
contrasts={
    'tumor_Neu_minus_HD_Neu':(('Tumor','Neu'),('HD','Neu')),
    'tumor_Neu_minus_LD_Neu':(('Tumor','Neu'),('LD','Neu')),
    'tumor_Neu_minus_tumor_MMD':(('Tumor','Neu'),('Tumor','MMD')),
    'LD_Neu_minus_LD_MMD':(('LD','Neu'),('LD','MMD')),
    'HD_Neu_minus_HD_MMD':(('HD','Neu'),('HD','MMD')),
    'tumor_MMD_minus_LD_MMD':(('Tumor','MMD'),('LD','MMD')),
}
for (qc_name,rule),part in df.groupby(['qc','rule']):
    for c,(left,right) in contrasts.items():
        l=part[part.compartment.eq(left[0])&part.lineage.eq(left[1])].set_index('patient');r=part[part.compartment.eq(right[0])&part.lineage.eq(right[1])].set_index('patient')
        for patient in sorted(set(l.index)&set(r.index)):
            a,b=l.loc[patient],r.loc[patient]
            contrast_rows.append({'qc':qc_name,'rule':rule,'contrast':c,'patient':patient,'left_cells':int(a.n_cells),'right_cells':int(b.n_cells),'delta_mean_log2CPM':a.score-b.score,'delta_target_pct_library':a.target_pct_of_library-b.target_pct_of_library,'left_id_score':a.identity_score,'right_id_score':b.identity_score})
cd=pd.DataFrame(contrast_rows);cd.to_csv(out/'GSE309368_person_contrasts.csv',index=False);s=[]
for (q,r,c),part in cd.groupby(['qc','rule','contrast']):
    for cutoff in (1,20,50,100):
        d=part.loc[part.left_cells.ge(cutoff)&part.right_cells.ge(cutoff),'delta_mean_log2CPM'].dropna().to_numpy()
        ds=[float(np.median(np.delete(d,i))) for i in range(len(d))] if len(d)>1 else []
        s.append({'qc':q,'rule':r,'contrast':c,'cutoff':cutoff,'participants':len(d),'positive':int((d>0).sum()),'negative':int((d<0).sum()),'median':float(np.median(d)) if len(d) else None,'min_leave_one_out_median':min(ds) if ds else None,'max_leave_one_out_median':max(ds) if ds else None})
summary=pd.DataFrame(s);summary.to_csv(out/'GSE309368_contrast_summary.csv',index=False)
print(pd.DataFrame(covered).query("qc=='main' and rule=='strict' and condition=='OCSCC'")[['patient','compartment','qc_cells','Neu','MMD']].sort_values(['patient','compartment']).to_string(index=False));print(summary.query("qc=='main' and rule=='strict' and cutoff in [20,50]").to_string(index=False))
