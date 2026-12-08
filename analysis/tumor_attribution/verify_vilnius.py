"""Verify every author-annotated tumor count vector against individual GEO library files."""
from collections import Counter
from pathlib import Path
import h5py,numpy as np,pandas as pd,tarfile,gzip,hashlib,re,requests,io,json,sys
from scipy.sparse import csr_matrix
from scipy.io import mmread
from fetch_atlas import D
def signatures(X,rows):
    X.sort_indices(); result=[]
    for r in rows:
        a,b=X.indptr[r:r+2]
        z=hashlib.sha256()
        z.update(X.indices[a:b].astype('<i4',copy=False).tobytes())
        z.update(X.data[a:b].astype('<i4',copy=False).tobytes())
        result.append(z.digest())
    return Counter(result)
def run():
    archive=D/'GSE242299_RAW.tar'
    if not archive.exists():
        u='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE242nnn/GSE242299/suppl/GSE242299_RAW.tar'
        with requests.get(u,stream=True,timeout=180) as r,archive.with_suffix('.part').open('wb') as f:
            r.raise_for_status()
            for block in r.iter_content(1024**2):f.write(block)
        assert archive.with_suffix('.part').stat().st_size==312565760;archive.with_suffix('.part').replace(archive)
    assert archive.stat().st_size==312565760
    rows=[];cross=[]
    with h5py.File(D/'vilnius_atlas.h5ad') as h,tarfile.open(archive) as tar:
        x=h['X'];m=csr_matrix((x['data'][:],x['indices'][:],x['indptr'][:]),shape=x.attrs['shape'])
        o=h['obs'];libs=o['__categories/library_name'].asstr()[:][o['library_name'][:]]
        var=h['var/_index'].asstr()[:]
        author={k:signatures(m,np.flatnonzero(libs==k)) for k in sorted(set(libs)) if k.startswith('T')}
        min_umi=int(np.asarray(m[np.flatnonzero(np.char.startswith(np.asarray(libs,dtype=str),'T'))].sum(axis=1)).min())
        for name in sorted(set(libs)):
            if not name.startswith('T'):continue
            pre=next(p.name.split('_matrix')[0] for p in tar.getmembers() if p.name.endswith('_'+name+'_matrix.mtx.gz'))
            reads=pd.read_csv(gzip.open(tar.extractfile(pre+'_features.tsv.gz'),'rt'),sep='\t',header=None)
            assert all(v==g or re.fullmatch(re.escape(g)+r'-\d+',v) for v,g in zip(var,reads.iloc[:,1]))
            payload=gzip.decompress(tar.extractfile(pre+'_matrix.mtx.gz').read())
            header,remark,dim,body=payload.split(b'\n',3)
            genes,barcodes,expected=map(int,dim.split())
            observed=body.count(b'\n')
            complete=(expected==observed and body.endswith(b'\n'))
            if not complete:
                # In GSM7757833 the deposited gzip decompresses cleanly, but its text ends
                # inside a coordinate. Exclude the final partial barcode from raw fingerprints.
                assert pre.startswith('GSM7757833_') and observed<expected
                body=body.rsplit(b'\n',1)[0]+b'\n'
                last_barcode=int(body.rstrip().rsplit(b'\n',1)[-1].split()[1])-1
                payload=b'\n'.join([header,remark,f"{genes} {barcodes} {observed}".encode(),body])
            raw=mmread(io.BytesIO(payload)).T.tocsr()
            vals=np.asarray(raw.sum(axis=1)).ravel();ix=np.flatnonzero(libs==name)
            h1=author[name];cutoff=min_umi
            kept=vals>=cutoff
            if not complete:kept[last_barcode:]=False
            h2=signatures(raw,np.flatnonzero(kept))
            for a,vec in author.items():cross.append((a,name,sum((vec&h2).values())))
            match=sum((h1&h2).values());rows.append((name,len(ix),match,raw.shape[1],cutoff,complete,expected,observed));print(name,len(ix),match,flush=True)
    result=pd.DataFrame(rows,columns=['library','author_cells','exact_raw_vectors','features_compared','min_umi','complete_raw_file','declared_entries','complete_entries'])
    result.to_csv(D/'renal_Vilnius_raw_crosscheck.tsv',sep='\t',index=False)
    pd.DataFrame(cross,columns=['author_library','geo_raw_library','exact_vectors']).to_csv(D/'renal_Vilnius_cross_library.tsv',sep='\t',index=False)
    result['patient']=result.library.str.extract(r'^T(\d+)')[0].map(lambda x:'P'+x)
    result['concordant']=result.complete_raw_file & result.author_cells.eq(result.exact_raw_vectors)
    keep=result.groupby('patient').concordant.all()
    for n in ['patient_sources','rank_sources']:
        summary=pd.read_csv(D/('renal_Vilnius_'+n+'.tsv'),sep='\t')
        summary.loc[summary.patient.isin(keep[keep].index)].to_csv(D/('renal_Vilnius_verified_'+n+'.tsv'),sep='\t',index=False)
    status='COMPLETE' if result.concordant.all() else 'PARTIAL'
    missing=result.loc[~result.concordant,['library','author_cells','exact_raw_vectors','complete_raw_file','declared_entries','complete_entries']]
    report={'status':status,'matched_same_library_vectors':int(result.exact_raw_vectors.sum()),'total_tumor_cells':int(result.author_cells.sum()),'fully_concordant_libraries':int(result.concordant.sum()),'fully_concordant_patient_ids':list(keep[keep].index),'excluded_whole_patient_ids':list(keep[~keep].index),'exceptions':missing.to_dict(orient='records')}
    (D/'renal_Vilnius_concordance.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report))
    if status!='COMPLETE':sys.exit(2)
if __name__=='__main__':run()
