"""Within-gate paired blood/tissue pseudobulk, using original author's per-library cell filters."""
import gzip,re,tarfile,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import mmread
from threadpoolctl import threadpool_limits
from hnscc_count import panels as fixed_panels

r=Path(__file__).resolve().parent
panels={**fixed_panels,'IFNgamma_without_HLA_DRA':[g for g in fixed_panels['IFNgamma6'] if g!='HLA-DRA']}
patients=['OM121','OM122','OM124','OM125','SCC002','SCC015','SCC020','SCC027']
original=(r/'Mair_original_analysis.R').read_text()
rg=r'(CD3|HLADR)_(Blood|Mucosa|Tumor)_Donor(\d+)_clean\s*<-\s*subset\([^\n]*?nFeature_RNA >\s*(\d+)\s*&\s*nFeature_RNA <\s*(\d+)\s*&\s*percent.mt <\s*(\d+)'
qc={(a,b,patients[int(n)-1]):(int(low),int(high),int(mt)) for a,b,n,low,high,mt in re.findall(rg,original)}
print('available official gates',len(qc),flush=True)
assert len(qc)==29
rows=[]; gene_rows=[]
with tarfile.open(r/'GSE163633_RAW.tar','r:') as f:
    members=f.getnames()
    matrix_files=[n for n in members if n.endswith('_matrix.mtx.gz')]
    assert len(matrix_files)==32
    for file in matrix_files:
        prefix=file[:-len('matrix.mtx.gz')]
        gsm,patient,source,gate=prefix.split('_')[:4]
        group='cancer' if patient.startswith('SCC') else 'inflammation'
        origin={'OM':'Mucosa','Bl':'Blood','TUM':'Tumor'}[source]
        gene_file,=[name for name in members if name.startswith(prefix) and name.endswith(('features.tsv.gz','genes.tsv.gz'))]
        with gzip.GzipFile(fileobj=f.extractfile(gene_file)) as gz: features=pd.read_csv(gz,sep='\t',header=None)
        with gzip.GzipFile(fileobj=f.extractfile(file)) as gz,threadpool_limits(limits=2): mat=mmread(gz).tocsr()
        assert mat.shape[0]==len(features)
        if len(features.columns)>2:
            gene=features[2].eq('Gene Expression').to_numpy()
            mat=mat[gene];features=features.loc[gene].reset_index(drop=True)
        syms=features[1].replace({'WARS':'WARS1','FAM46A':'TENT5A'}).to_numpy()
        needed=sorted(set(sum(list(panels.values()),[])))
        positions={}
        for gene in needed:
            found=np.flatnonzero(syms==gene)
            assert len(found)<=1,(gsm,gene,found)
            if len(found):positions[gene]=found[0]
        assert set(panels['IFN15']).issubset(positions)
        use=np.diff(mat.indptr)>=3
        matqc=mat[use,:].tocsc()
        nfeatures=np.diff(matqc.indptr)
        qtot=np.asarray(matqc.sum(axis=0)).ravel()
        mt=np.char.startswith(syms.astype(str),'MT-')[use]
        percent_mt=100*np.asarray(matqc[mt,:].sum(axis=0)).ravel()/np.maximum(1,qtot)
        ranges=[('GEO_filtered_barcodes',np.full(mat.shape[1],True))]
        official=qc.get((gate,origin,patient))
        if official is not None:
            lo,hi,maxmt=official
            ranges.append(('author_sample_specific_QC',(nfeatures>lo)&(nfeatures<hi)&(percent_mt<maxmt)))
        for rule,cells in ranges:
            count_umi=np.asarray(mat[:,cells].sum(axis=1)).ravel()
            denom=count_umi.sum()
            gene_rows.append(dict(gsm=gsm,patient=patient,group=group,compartment='blood' if origin=='Blood' else 'tissue',gate=gate,qc=rule,
                            cells=int(cells.sum()),all_genes_UMI=int(denom),**{g:int(count_umi[j]) for g,j in positions.items()}))
            for panel,names in panels.items():
                idx=[positions[g] for g in names if g in positions]
                x=count_umi[idx]; val=np.log2(1+1e6*x/denom).mean()
                rows.append(dict(gsm=gsm,patient=patient,group=group,compartment='blood' if origin=='Blood' else 'tissue',gate=gate,
                        origin=origin,qc=rule,cells=int(cells.sum()),all_genes_UMI=int(denom),panel=panel,n_genes=len(idx),target_umi=x.sum(),score=val))
        print(file.split('_')[0],patient,gate,origin,mat.shape[1],None if official is None else ranges[-1][1].sum(),flush=True)
result=pd.DataFrame(rows)
pd.DataFrame(gene_rows).to_csv(r/'Mair_sorted_library_gene_counts.tsv',sep='\t',index=False)
result.to_csv(r/'Mair_physical_gates_pseudobulk.tsv',sep='\t',index=False)
x=result.pivot(index=['patient','group','qc','gate','panel'],columns='compartment',values='score').dropna().reset_index()
x['tissue_minus_blood']=x.tissue-x.blood
x.to_csv(r/'Mair_patient_gates_paired.tsv',sep='\t',index=False)
report=[]
for (quality,gate,panel),sub in x.groupby(['qc','gate','panel']):
    c=sub[sub.group.eq('cancer')].tissue_minus_blood.to_numpy();i=sub[sub.group.eq('inflammation')].tissue_minus_blood.to_numpy()
    d=float(np.median(c)-np.median(i));v=np.r_[c,i]
    vals=[]
    for cmb in itertools.combinations(range(len(v)),len(c)):
        mask=np.zeros(len(v),bool);mask[list(cmb)]=True;vals.append(np.median(v[mask])-np.median(v[~mask]))
    p=np.mean(np.abs(vals)>=abs(d)-1e-12)
    report.append(dict(qc=quality,gate=gate,panel=panel,n_cancer=len(c),n_inflammation=len(i),cancer_median_delta=np.median(c),inflammation_median_delta=np.median(i),cancer_positive=sum(c>0),inflammation_positive=sum(i>0),difference_medians=d,permutation_p_two_sided=p))
rep=pd.DataFrame(report);rep.to_csv(r/'Mair_physical_gates_summary.tsv',sep='\t',index=False)
print(rep[rep.qc.eq('author_sample_specific_QC')].to_string(index=False))
