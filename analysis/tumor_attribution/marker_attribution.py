"""Sum captured panel counts in independently marker-positive cells; keep conflicting and unassigned cells in denominator."""
from pathlib import Path
import gzip, re, json, sys
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.sparse import csr_matrix
from salcher import PANEL,D
MARKERS={
    "Neutrophil":"FCGR3B CSF3R CEACAM8 CXCR2",
    "Epithelial":"EPCAM KRT8 KRT18 KRT19",
    "Myeloid":"LST1 CTSS TYROBP FCER1G",
    "T/NK":"CD3D CD3E NKG7 KLRD1",
    "B/plasma":"CD79A CD79B MS4A1 MZB1",
    "Endothelial":"PECAM1 VWF CLDN5 EMCN",
    "Stromal":"COL1A1 COL1A2 DCN LUM"}
MARKERS={k:v.split() for k,v in MARKERS.items()}
# Neutrophils also express broad myeloid markers. Neutrophil gate supersedes pan-myeloid positivity.
def counts_by_marker(counts,genes,sample,patient,rank_records=None):
    row=pd.Index(genes)
    use=PANEL+sum(MARKERS.values(),[])
    assert all((row==g).sum()==1 for g in use)
    m=counts[[np.flatnonzero(row==g)[0] for g in use]].tocsr()
    assert np.equal(counts.data.astype('int64'),counts.data).all()
    target=m[:len(PANEL)].toarray().T
    t=pd.DataFrame(target,columns=PANEL)
    marker_counts=np.column_stack([np.asarray((m[[use.index(g) for g in gs]]>0).sum(axis=0)).ravel() for gs in MARKERS.values()])
    res=[]
    for depth in [2,3]:
        gates=(marker_counts>=depth);gates[gates[:,0],2]=False
        n=gates.sum(axis=1)
        labels=np.where(n==1,np.array(list(MARKERS))[gates.argmax(axis=1)],np.where(n==0,"Unassigned","Conflicting"))
        categories=list(MARKERS)+['Unassigned','Conflicting']
        if depth==2 and rank_records is not None:
            from extra_rank import sample_rank
            rank_records.append(sample_rank(counts,genes,labels,categories).assign(sample=sample,patient=patient))
        for cls in categories:
            mask=labels==cls
            val=target[mask].sum(axis=0)
            res.append(dict(sample=sample,patient=patient,marker_min=depth,lineage=cls,n_cells=int(mask.sum()),panel_umi=int(val.sum()),**dict(zip(PANEL,val))))
    return res
def bladder():
    rs=[];rank_records=[]
    for mat in sorted(D.glob('GSM*_Patient*Tumor_matrix.mtx.gz')):
        ap=str(mat).replace('matrix.mtx.gz','')
        idx=mat.name.split('_')[1].replace('Tumor','')
        gs=pd.read_csv(ap+'genes.tsv.gz',sep='\t',header=None)
        bar=pd.read_csv(ap+'barcodes.tsv.gz',sep='\t',header=None)
        # 7A pre-treatment, 7B post-treatment; both preserved, use 7A in patient summary.
        with gzip.open(mat,'rb') as fh:counts=mmread(fh).tocsr()
        assert counts.shape==(len(gs),len(bar)) and not bar[0].duplicated().any()
        if gs.shape[1]>2:
            good=gs.iloc[:,2].eq('Gene Expression');counts=counts[good.to_numpy()];gs=gs[good]
        rs.extend(counts_by_marker(counts,gs.iloc[:,1],idx,re.sub('[AB]$','',idx),rank_records))
    result=pd.DataFrame(rs);assert result['sample'].nunique()==9
    summarize(result,'bladder')
    pd.concat(rank_records).to_csv(D/'bladder_marker_rank.tsv',sep='\t',index=False)
def summarize(result,prefix):
    den=result.groupby(['sample','marker_min']).panel_umi.transform('sum')
    result['share']=result.panel_umi/den
    result.to_csv(D/(prefix+'_marker_attribution.tsv'),sep='\t',index=False)
    main=result[(result['marker_min']==2)&(result['sample']!='Patient7B')]
    print(main.groupby('lineage').agg(cells=('n_cells','sum'),median=('share','median')).round(4))
    print(main.pivot(index='patient',columns='lineage',values='share').round(3))
    print('n_cells=',main.n_cells.sum(),'n_patients=',main.patient.nunique(),'panel_umi=',main.panel_umi.sum(),'per patient detected=',main.groupby('patient')[PANEL].sum().gt(0).sum(axis=1).value_counts().to_dict())
if __name__=='__main__':bladder()

