"""Compare true whole blood to six physically sorted aliquots from the same blood draw."""
from pathlib import Path
import io,json,tarfile
import h5py,numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr

root=Path(__file__).resolve().parent
target='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
marker='FCGR3B CSF3R CEACAM8'.split()
mapping_file=root/'human_reference_target_gene_ids.csv'
if not mapping_file.exists():
    ref=root.parents[1]/'phase1/external_blood_tumor/geo_inputs/GSE309368_RAW.tar'
    with tarfile.open(ref,'r:') as arch:
        member=arch.next()
        with h5py.File(io.BytesIO(arch.extractfile(member).read()),'r') as h:
            feats=h['matrix']['features'];gm=pd.DataFrame({'gene':feats['name'].asstr()[()],'ensembl':feats['id'].asstr()[()]})
    gm=gm[gm.gene.isin(target+marker)];assert gm.gene.is_unique and len(gm)==18;gm.to_csv(mapping_file,index=False)
gm=pd.read_csv(mapping_file).set_index('ensembl')
raw=pd.read_csv(root/'GSE60424_counts.gz',sep='\t',index_col=0)
matrix=raw.loc[gm.index].rename(index=gm.gene.to_dict());assert matrix.index.is_unique
anno=pd.read_csv(root/'GSE60424_libraries.csv');assert set(anno.library)==set(raw.columns)
anno['IFN15']=anno.library.map(np.log2(1+matrix.loc[target]).mean())
anno['neut_identity']=anno.library.map(np.log2(1+matrix.loc[marker]).mean())
assert not anno.duplicated(['donorid','collectiondate','celltype']).any()
anno[['gsm','library','donorid','collectiondate','diseasestatus','celltype','IFN15','neut_identity']].to_csv(root/'real_bulk_and_sorted_scores.csv',index=False)
wide=anno.pivot(index=['donorid','collectiondate','diseasestatus'],columns='celltype',values='IFN15').reset_index()
wide.to_csv(root/'real_bulk_and_sorted_draws.csv',index=False)
rows=[];rng=np.random.default_rng(20261122)
def rho(df,t):
    k=df[['Whole Blood',t]].dropna()
    return len(k),float(spearmanr(k.iloc[:,0],k.iloc[:,1]).statistic) if len(k)>=3 else np.nan
for name,df in [('primary_one_draw',wide[wide.diseasestatus.ne('MS posttreatment')]),('all_draws_descriptive',wide),('primary_without_sepsis',wide[~wide.diseasestatus.isin(['MS posttreatment','Sepsis'])])]:
    for t in ['Neutrophils','Monocytes','B-cells','CD4','CD8','NK']:
        n,r=rho(df,t); rows.append({'set':name,'lineage':t,'n':n,'rho_with_real_whole_blood':r})
    base=df.dropna(subset=['Neutrophils','Monocytes','Whole Blood']);data=base[['Whole Blood','Neutrophils','Monocytes']].to_numpy()
    idx=rng.integers(0,len(base),size=(10000,len(base)));v=rankdata(data[idx],axis=1);v-=v.mean(axis=1,keepdims=True)
    x=v[:,:,0];z=v[:,:,1];y=v[:,:,2]
    r1=(x*z).sum(1)/np.sqrt((x*x).sum(1)*(z*z).sum(1));r2=(x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
    rows.append({'set':name,'lineage':'difference_Neu_minus_Mono','n':len(base),'rho_with_real_whole_blood':rho(base,'Neutrophils')[1]-rho(base,'Monocytes')[1],'paired_bootstrap_025':np.nanquantile(r1-r2,.025),'paired_bootstrap_975':np.nanquantile(r1-r2,.975)})
    common=df.dropna(subset=['Neutrophils','Monocytes','B-cells','CD4','CD8','NK']);
    for t in ['Neutrophils','Monocytes','B-cells','CD4','CD8','NK']:
        n,r=rho(common,t);rows.append({'set':name+'_complete_six','lineage':t,'n':n,'rho_with_real_whole_blood':r})
summary=pd.DataFrame(rows);summary.to_csv(root/'real_bulk_sorted_agreement.csv',index=False)
for cell in ['Neutrophils','Monocytes','CD4','Whole Blood']:
    print(cell,anno[anno.celltype==cell].neut_identity.median())
print(summary[summary['set']=='primary_one_draw'].to_string(index=False))
