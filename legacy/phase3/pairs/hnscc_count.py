from pathlib import Path
import gzip,re
import numpy as np,pandas as pd

r=Path(__file__).resolve().parent
genes='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
gset=[s for s in (r.parents[1]/'phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt').read_text(encoding='utf8').splitlines() if s.startswith('HALLMARK_INTERFERON_ALPHA_RESPONSE\t')][0].split('\t')[2:]
panels={'IFN15':genes,'IFNalpha_without_15':[g for g in gset if g not in genes],'IFNgamma6':'IDO1 CXCL10 CXCL9 HLA-DRA STAT1 IFNG'.split()}
markers={'core':'FCGR3B CSF3R CXCR1 CXCR2 CEACAM8'.split(),'support':'FPR1 FPR2 VNN2 MME G0S2 PGLYRP1'.split(),'mac':'C1QA C1QB C1QC APOE CD163 CSF1R'.split(),'other':'CD3D CD3E TRAC MS4A1 CD79A EPCAM KRT8 KRT18 KRT19'.split()}
if __name__=='__main__':
    meta=pd.read_csv(r/'181919_meta.gz',sep='\t',compression='gzip')
    target=set(sum(list(panels.values())+list(markers.values()),[]))
    aliases={'WARS':'WARS1','FAM46A':'TENT5A'}
    target.update(aliases)
    wanted={s.encode() for s in target}
    rows={}
    with gzip.open(r/'GSE181919_UMI_counts.txt.gz','rb') as src:
        header=src.readline().decode().strip().split('\t')
        ids=pd.Index([x.replace('.','-') for x in header])
        assert ids.equals(meta.index)
        for line in src:
            gene,_,rest=line.partition(b'\t')
            if gene in wanted:
                name=aliases.get(gene.decode(),gene.decode())
                assert name not in rows
                vals=np.fromstring(rest,sep='\t',dtype=np.int32)
                assert len(vals)==len(meta) and vals.min()>=0
                rows[name]=vals
    data=pd.DataFrame(rows,index=meta.index)
    missing_markers=sorted(set(sum(list(markers.values()),[]))-set(data.columns))
    print('absent marker rows',missing_markers)
    assert set(genes).issubset(data.columns)
    for name,marks in markers.items():meta[name]=(data[[g for g in marks if g in data]]>0).sum(axis=1)
    screen=(meta.core+meta.support>=3)&(meta.mac<2)&(meta.other<2)
    meta['strict']=(meta.core>=2)&screen
    meta['relaxed']=(meta.core>=1)&screen
    for k,panel in panels.items():meta[k]=data[[g for g in panel if g in rows]].sum(axis=1)
    print('coverage',[(k,len(set(p)&set(rows)),len(p)) for k,p in panels.items()])
    print('positives',meta.groupby('cell.type')[['strict','relaxed']].sum().to_dict())
    meta.to_csv(r/'Choi_GSE181919_fixed_markers_cells.tsv.gz',sep='\t')
    results=[]
    for (patient,tissue),grp in meta.groupby(['patient.id','tissue.type']):
        for rule in ['strict','relaxed']:
            ids=grp[rule]
            md=grp['cell.type'].isin(['Macrophages','Dendritic.cells'])&~ids
            imm=grp['cell.type'].isin(['Macrophages','Dendritic.cells','B_Plasma.cells','T.cells','Mast.cells'])|ids
            for den,keep in [('all',pd.Series(True,index=grp.index)),('immune',imm)]:
                for k in panels:
                    t=grp.loc[keep,k].sum(); n=grp.loc[ids&keep,k].sum()
                    results.append(dict(patient=patient,tissue=tissue,rule=rule,denominator=den,panel=k,n_cells=keep.sum(),
                                    n_neu=ids.sum(),n_mmd=md.sum(),target=t,neu_target=n,neu_share=(n/t if t else np.nan)))
    out=pd.DataFrame(results);out.to_csv(r/'Choi_GSE181919_by_sample.tsv',sep='\t',index=False)
    pairs=[]
    for (ru,d,p),g in out.groupby(['rule','denominator','panel']):
        w=g.pivot(index='patient',columns='tissue',values=['n_neu','n_mmd','neu_share']).dropna(subset=[('n_neu','CA'),('n_neu','NL')])
        w.columns=['_'.join(i) for i in w.columns];w=w[[f'{m}_{tis}' for m in ['n_neu','n_mmd','neu_share'] for tis in ['CA','NL']]].copy()
        for threshold in [10,25,50]:w['eligible_'+str(threshold)]=w[['n_neu_CA','n_neu_NL','n_mmd_CA','n_mmd_NL']].min(axis=1)>=threshold
        w['delta']=w.neu_share_CA-w.neu_share_NL;w['rule']=ru;w['denominator']=d;w['panel']=p;pairs.append(w)
    p=pd.concat(pairs);p.to_csv(r/'Choi_GSE181919_paired.tsv',sep='\t')
    print(p[(p.rule=='strict')&(p.denominator=='all')&(p.panel=='IFN15')].to_string())
