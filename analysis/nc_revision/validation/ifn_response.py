"""Within-donor perturbation readout for two tumor-derived IFN panels (enriched or author-labelled cells)."""
from common import *
from scipy.io import mmread
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import gzip,csv,json,re
PAIRS=tab('r1m2_derived_paired_signatures')
def defined(i):
    r=PAIRS.loc[i];assert r.state_name=='IFN'
    out={k:r[k+'_genes'].split(';') for k in ('within','cross')}
    assert all(len(set(v))==20 for v in out.values())
    out['NeutIFN15']=members['NeutIFN-15']
    return out
def kang():
    src=D/'GSE96583'
    meta=pd.read_table(src/'GSE96583_batch2.total.tsne.df.tsv.gz')
    g=pd.read_table(src/'GSE96583_batch2.genes.tsv.gz',header=None)[1]
    assert len(g)==35635 and not g.isna().any()
    t=['CD4 T cells','CD8 T cells'];my=['CD14+ Monocytes','FCGR3A+ Monocytes']
    labels={'T_NK':t+['NK cells'],'myeloid':my+['Dendritic cells'],'Tonly':t,'Monocytes':my,'B':'B cells'.split(';'),'NK':['NK cells']}
    arrays=[];details=[]
    status=meta.assign(cell=meta.cell.fillna('missing')).groupby(['stim','multiplets','cell']).size().reset_index(name='n')
    save(status,'GSE96583_qc')
    assert len(meta)==29065 and (meta.multiplets=='singlet').sum()==24679
    allbc=set()
    for gsm,idx,kind in [(248,1,'ctrl'),(249,2,'stim')]:
        z=meta.loc[meta.stim==kind].copy()
        b=pd.read_table(src/f'GSM2560{gsm}_barcodes.tsv.gz',header=None)[0].to_numpy()
        # Author metadata appends a literal 1 to collisions across conditions. Validate row by row.
        assert len(b)==len(z) and len(set(b))==len(b)
        desired=[i+'1' if i in allbc else i for i in b]
        assert np.array_equal(desired,z.index)
        print(kind,len(b),'shared barcodes',sum(i in allbc for i in b))
        allbc.update(b)
        with threadpool_limits(limits=2):
            m=mmread(str(src/f'GSM2560{gsm}_2.{idx}.mtx.gz')).tocsr()
        assert m.shape==(len(g),len(b)) and m.min()>=0 and np.array_equal(m.data.astype('int64'),m.data)
        z=z.reset_index(drop=True)
        groups=z[(z.multiplets=='singlet')&z.cell.notna()].groupby('ind')
        for donor,q in groups:
            for tag,ls in labels.items():
                a=q.index[q.cell.isin(ls)].to_numpy()
                assert len(a)>0
                total=np.asarray(m[:,a].sum(axis=1)).ravel()
                key=f'{tag}_{donor}_{kind}'
                arrays.append(pd.Series(total,index=g,name=key))
                details.append(dict(key=key,group=tag,donor=str(donor),condition=kind,cells=len(a),counts=total.sum(),gsm=f'GSM2560{gsm}'))
    d=pd.DataFrame(details).set_index('key')
    e=pd.concat(arrays,axis=1).groupby(level=0).sum()
    assert d[d.group.isin(['T_NK','myeloid','B'])].cells.sum()==24679-122-138-6
    save(d.reset_index(),'GSE96583_inclusion')
    return e,d
def read_geo(path,tag='!series_matrix_table_begin'):
    notes=[];j=None
    with gzip.open(path,'rt',encoding='utf8',errors='replace') as h:
        for i,line in enumerate(h):
            if line.startswith(tag):
                j=i+1;break
            if line.startswith('!Sample_'):notes.append(list(csv.reader([line],delimiter='\t'))[0])
    return j,notes
def array():
    folder=D/'GSE34627'
    j,notes=read_geo(folder/'meta.txt.gz')
    raw=pd.read_csv(folder/'meta.txt.gz',sep='\t',skiprows=j,comment='!',index_col=0)
    anno=folder/'GPL6884.annot.gz';st,_=read_geo(anno,'!platform_table_begin')
    g=pd.read_csv(anno,sep='\t',skiprows=st,comment='!',encoding_errors='replace',usecols=['ID','Gene symbol'],index_col=0,quoting=csv.QUOTE_NONE)['Gene symbol'].dropna()
    g=g[g.str.fullmatch(r'[A-Za-z0-9_.-]+')]
    s=raw.join(g,how='inner')
    m=s.groupby('Gene symbol').mean()
    inf={r[1].split(': ')[0]:[j.split(': ',1)[1] for j in r[1:]] for r in notes if r[0]=='!Sample_characteristics_ch1'}
    gs=next(r[1:] for r in notes if r[0]=='!Sample_geo_accession')
    tit=next(r[1:] for r in notes if r[0]=='!Sample_title')
    d=pd.DataFrame(inf,index=gs)
    d=d.rename(columns={'cell type':'group','treated':'condition'})
    d['group']=d.group.map({'T lymphocytes':'Tonly','Monocytes':'Monocytes'})
    d['condition']=d.condition.map({'No':'ctrl','Yes':'stim'})
    assert np.array_equal(raw.columns,d.index) and d.notna().all().all() and (len(d)==12)
    assert all(s.endswith(p[-1]) and (('not treated' in s)==(k=='ctrl')) and (('Monocytes' in s)==(gg=='Monocytes')) for s,p,k,gg in zip(tit,d.donor,d.condition,d.group))
    assert m.notna().all().all() and m.index.is_unique
    print('array',len(raw),len(g),len(s),len(m),m.min().min(),m.max().max())
    save(d.reset_index(names='key').assign(probes=len(raw),kept_probes=len(s),genes=len(m)),'GSE34627_inclusion')
    return m,d
def score_exp(e,d,tag,isb=True):
    assert e.columns.equals(d.index) and not e.isna().any().any()
    summaries=[];patients=[]
    data={'rank':e.rank(pct=True)}
    if isb:data['logCPM']=np.log2(e.div(e.sum())*1e6+1)
    else:data['provider']=e
    for name,w in data.items():
        for group,r in d.groupby('group'):
            ii=[6,7] if group=='B' else [6] if group in ['Tonly','T_NK','NK','Tcell'] else [8] if group=='Fibroblast' else [7]
            for i in ii:
                vals=pd.DataFrame(index=r.index);covered={}
                for key,lst in defined(i).items():
                    use=w.index.intersection(lst);covered['genes_'+key]=len(use)
                    assert len(use)>=5
                    vals[key]=w.loc[use,r.index].mean()
                base=dict(tag=tag,group=group,pair=i,method=name,**covered)
                ctrl=vals[r.condition=='ctrl'].set_axis(r.loc[r.condition=='ctrl','donor']).sort_index()
                stim=vals[r.condition=='stim'].set_axis(r.loc[r.condition=='stim','donor']).sort_index()
                assert ctrl.index.equals(stim.index) and ctrl.index.is_unique
                dif=stim-ctrl
                dif['change']=dif.cross-dif.within
                patients.append(pd.concat([ctrl.add_prefix('control_'),stim.add_prefix('exposure_'),dif],axis=1).reset_index().assign(**base))
                for nm,values in dif.items():
                    a=stats(values.to_numpy())
                    summaries.append(dict(**base,endpoint=nm,**a))
    return pd.DataFrame(summaries),pd.concat(patients,ignore_index=True)
def neut():
    data=pd.read_csv(D/'GSE288312/GSE288312_Gene_counts_Wright_2025.csv.gz',index_col=0)
    assert (data.iloc[:,1:]>=0).all().all()
    e=data.groupby('GeneID').sum()
    assert len(e)>10000 and len(e.columns)==29
    rows=[]
    for name,dd in [('rank',e.rank(pct=True)),('logCPM',np.log2(1+e.div(e.sum())*1e6))]:
        for key,ls in defined(18).items():
            gl=dd.index.intersection(ls);assert len(gl)>=10
            q=dd.loc[gl].mean()
            for k,v in q.items():
                rows.append(dict(tag='GSE288312',method=name,program=key,matched=len(gl),sample=k,condition=k.split('_')[0],value=v))
    d=pd.DataFrame(rows)
    save(d,'GSE288312_neutrophils')
    z=d.groupby(['method','program','matched','condition']).value.agg(['median','size']).reset_index()
    base=z[z.condition=='UT'].set_index(['method','program'])['median'].to_dict()
    z['difference_to_UT']=z['median']-[base[a,b] for a,b in zip(z.method,z.program)]
    save(z,'GSE288312_summary')
    print(z[z.condition.isin(['IFNA','IFNG'])].round(4).to_string(index=False))
def main():
    data=[]
    for tag,fun in [('GSE96583',kang),('GSE34627',array)]:
        a,d=fun()
        data.append(score_exp(a,d,tag,tag!='GSE34627'))
    sm=pd.concat([z[0] for z in data]);pat=pd.concat([z[1] for z in data])
    save(sm,'independent_ifn_summary');save(pat,'independent_ifn_paired')
    print(sm.query("group!='B' and group!='NK'")[['tag','group','method','genes_within','genes_cross','endpoint','n','n_positive','n_negative','median','boot_lo','boot_hi']].round(5).to_string(index=False))
    neut()
if __name__=='__main__':main()
