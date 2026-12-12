from pathlib import Path
import numpy as np,pandas as pd,sys
import argparse
p=argparse.ArgumentParser(description='Prepare harmonized patient CPM, fractions and labels from the project archive.')
p.add_argument('project_root',type=Path)
p.add_argument('output_npz',type=Path)
args=p.parse_args()
root=args.project_root
base=Path(__file__).parent
sys.path.insert(0,str(base.parents[1]/'tools/sigorigin'))
from sigorigin import ReferenceAtlas
atlas=ReferenceAtlas()
data=root/'data';pan=data/'pan_literature_20261209';samples={}
def put(co,p,cancer,index,mat):
    ix=index.get_indexer(atlas.genes);good=ix>=0;total=mat.sum(axis=1);aligned=np.full((7,len(ix)),np.nan)
    with np.errstate(invalid='ignore',divide='ignore'):aligned[:,good]=mat[:,ix[good]]/total[:,None]*1e6
    samples[(cancer,str(co),str(p))]=(aligned,total/total.sum())
lin=atlas.lineages
initial=np.load(root/'archive/original_layout/phase3/score_bridge/lineage_profiles.npz',allow_pickle=True);keys=pd.DataFrame(initial['keys'],columns=['cohort','patient','tissue','lin']);arr=initial['counts'];gi=pd.Index(initial['genes'].astype(str))
for (co,p),g in keys[keys.tissue=='tumor'].groupby(['cohort','patient']):
    put(co,p,co,gi,pd.DataFrame(arr[g.index],index=g.lin).reindex(lin,fill_value=0).to_numpy())
co_map={'BRCA_Wu':'Breast','ccRCC_Vilnius':'ccRCC','HGSOC_Ovarian':'Ovarian','HNSCC_Bill':'HNSCC','NSCLC_Salcher':'NSCLC','PDAC_Steele_SingleR':'PDAC','Bladder_Tran_SingleR':'Bladder'}
for name,ca in co_map.items():
    f=np.load(pan/'atlas_pseudobulks'/(name+'.npz'),allow_pickle=True);gi=pd.Index(f['genes'].astype(str));ar=f['counts']
    for (co,p,tis),mat in zip(f['keys'],ar):
        if tis=='tumor':put(co,p,ca,gi,mat)
pb=pd.read_table(data/'tumor_attribution/melanoma_BT_lineage_pseudobulk.tsv.gz',index_col=0)
idx={'Neutrophil':0,'Myeloid':1,'Malignant':2,'T/NK':3,'B/plasma':4,'Stromal':5,'Endothelial':5,'Conflicting':6,'Unassigned':6}
for p in sorted({n.split('__')[0] for n in pb.columns}):
    mat=np.zeros((7,len(pb)))
    for n in pb.columns:
        donor,cat=n.split('__',1)
        if donor==p:mat[idx[cat]]+=pb[n].values
    put('Melanoma',p,'Melanoma',pb.index,mat)
order=sorted(samples);assert len(order)==145,len(order)
tab=pd.read_csv(pan/'results/pan_literature_9cancers_patients.tsv.gz',sep='\t').query('tissue=="tumor" and signature!="IFN-gamma-6"')
leaders=tab.pivot(index=['cancer','cohort','patient'],columns='signature',values='parent_leads').reindex(order)
assert len(leaders.columns)==140 and (leaders.notna().sum(axis=1)>100).all()
origin=pd.read_table(pan/'results/oa_compendium_membership.tsv').groupby('signature').gene.agg(list)
mask=np.zeros((len(leaders.columns),len(atlas.genes)),bool)
parents=tab.groupby('signature').named_parent.first()
for i,s in enumerate(leaders.columns):mask[i,atlas.resolve_genes(origin[s])[1]]=True
np.savez_compressed(args.output_npz,keys=np.asarray(order),genes=atlas.genes.to_numpy(str),lineages=np.asarray(lin),sigs=np.asarray(leaders.columns,dtype=str),parent=np.array([lin.index(parents[s]) for s in leaders.columns]),member=mask,leads=leaders.to_numpy(float),f=np.stack([samples[k][1] for k in order]),cpm=np.stack([samples[k][0] for k in order]))
print('Wrote audit inputs',len(order),flush=True)
