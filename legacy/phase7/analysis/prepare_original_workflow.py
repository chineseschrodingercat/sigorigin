"""Create authenticated-software replay inputs without labeling them as pipeline outputs."""
from pathlib import Path
import json,hashlib,zipfile
import numpy as np,pandas as pd
r=Path(__file__).resolve().parents[2];h=r/'phase7';dest=h/'original_pipeline_inputs';dest.mkdir(exist_ok=True)
targets=json.loads((r/'phase6/inputs/gene_sets.json').read_text())['Neut_IFN15']
def write_matrix(x,genes,ids,name):
 df=pd.DataFrame(x,index=genes,columns=ids);assert df.index.is_unique and df.columns.is_unique;df.rename_axis('gene').to_csv(dest/(name+'.tsv.gz'),sep='\t',compression={'method':'gzip','mtime':0},float_format='%.8g')
def labels(ids,y,name):
 rng=np.random.default_rng(20261124);rows={'sample':ids,'observed':y}
 for k in range(1,200):rows[f'permutation_{k:03}']=rng.permutation(y)
 pd.DataFrame(rows).to_csv(dest/(name+'_label_assignments.tsv'),sep='\t',index=False)
d=pd.read_csv(h/'inputs/IMvigor_package_counts.tsv.gz',sep='\t');m=pd.read_csv(h/'results/IMvigor_348_specimen_crosswalk.tsv',sep='\t',dtype={'patient':str})
rates=d[m['sample']].div(d.length,axis=0);rates=rates.div(rates.sum(0),axis=1)*1e6
tpm=rates.groupby(d.symbol,sort=False).sum();val=m[m.source_response.isin(['CR','PR','SD','PD'])]
write_matrix(tpm[val['sample']],tpm.index,val['sample'],'IMvigor210_linear_TPM_298');labels(val['sample'],val.source_response.isin(['CR','PR']).astype(int).values,'IMvigor210')
m.to_csv(dest/'IMvigor210_348_crosswalk.tsv',sep='\t',index=False)
a=np.load(r/'phase3/clinical/results/CRC_baseline_lineage_counts.npz')
clinical=pd.read_csv(r/'phase3/clinical/results/CRC_baseline_clinical_22.csv').set_index('ID').loc[a['patients']]
keep=clinical.stage.isin(['II','III']).values;mat=a['counts'][keep];ids=a['patients'][keep];cnt=mat.sum(1);assert a['groups'][0]=='Neutrophil'
write_matrix((cnt*1e6/cnt.sum(1)[:,None]).T,a['symbols'],ids,'CRC_pCR_linear_CPM_19')
labels(ids,clinical[keep].pCR.astype(int).values,'CRC_pCR')
n=mat[:,0];has=n.sum(1)>0
write_matrix((n[has]*1e6/n[has].sum(1)[:,None]).T,a['symbols'],ids[has],'CRC_pCR_detected_neutrophil_CPM_9')
clinical[keep][['Neutrophil_cells','pCR','stage','MMR']].to_csv(dest/'CRC_pCR_neutrophil_coverage.tsv',sep='\t')
a=np.load(r/'phase3/score_bridge/lineage_profiles.npz');key=pd.DataFrame(a['keys'],columns=['cohort','patient','tissue','lineage'])
for co in ['CRC','NSCLC']:
 bx=[];truth=[];index=[];meta=[]
 for (p,t),q in key[key.cohort.eq(co)&key.tissue.isin(['blood','tumor'])].groupby(['patient','tissue']):
  x=a['counts'][q.index].sum(0);i=q.index[q.lineage.eq('Neutrophil')][0];z=a['counts'][i];sid=p+'_'+t
  index.append(sid);bx.append(x*1e6/x.sum());truth.append(z*1e6/z.sum());meta.append((sid,p,t,int(a['cells'][i])))
 write_matrix(np.array(bx).T,a['genes'],index,co+'_paired_linear_CPM')
 write_matrix(np.array(truth).T,a['genes'],index,co+'_paired_neutrophil_truth_CPM')
 pd.DataFrame(meta,columns='sample patient tissue captured_neutrophils'.split()).to_csv(dest/(co+'_paired_key.tsv'),sep='\t',index=False)
(dest/'README.md').write_text("""# Inputs for exact CIBERSORTx verification

These are measured, linear-scale inputs for a licensed CIBERSORTx run. No Stanford output or LM10 matrix is distributed here. The public Mariathasan DESeq object contains 348 specimens from 347 patients. One patient has two unevaluable specimens; all 298 evaluable patient labels match the public portal. The source Figure 7 lists 348 specimens. The original authors' group inclusion keys and code were unavailable.

For the source-faithful branch retain the ten source classes and obtain the original LM10 matrix, software version, preprocessing flags and group-specific filtering and simulation settings. Estimate fractions on the mixtures, run Group imputation separately in each observed response class, estimate gene means and variances, generate negative-binomial samples and score NeutIFN-15 and the mixed IFN-gamma comparator as the paper describes. For each supplied permutation refit all label-dependent steps; retain the signed response-oriented AUC. State how ties, genes filtered by the software, variance parametrization and the number of simulated samples were handled. Gene lists and outcomes must stay fixed. Group returns one profile per class, so a group-simulation AUC describes separation of simulated profiles. For a patient-level test, run the High Resolution procedure jointly across the outcome-blind mixture cohort, then score the per-patient neutrophil estimates joined to outcomes afterward. For external prediction reserve patients before response-dependent fitting or use an independent cohort.

For true-profile comparisons, pair sample IDs across the two linear CPM files and compare within the same cohort/compartment. The 11 CRC and five NSCLC primary pairs have no response endpoint in this analysis. Their group contrast is an anatomical one. In the pCR cohort only nine of 19 patients have any annotated neutrophil; none has 25 cells. The other ten have no measured lineage profile and must not be encoded as true zero expression. Assess returned gene coverage and output availability before evaluating sample ranks. A neutrophil-only truth matrix cannot validate all ten immune classes, and small group sizes may preclude estimable Group or HiRes profiles.

The paper's group outputs for Mariathasan are published in its Supplementary Figure S10 (BLCA): NeutIFN-15 0.9681 and IFN-gamma-6 0.5011. These are published values, not outputs generated from these files. The separate negative-binomial control in the manuscript uses measured whole-tumor expression, without LM10 or cell-specific imputation.
""",encoding='utf8')
with zipfile.ZipFile(h/'CIBERSORTx_inputs.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in sorted(dest.iterdir()):z.write(p,p.name)
print(len(list(dest.iterdir())),(h/'CIBERSORTx_inputs.zip').stat().st_size)
