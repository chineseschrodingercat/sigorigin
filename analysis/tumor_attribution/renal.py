"""Apply the same raw-UMI gates to GEO-tagged clear-cell kidney tumors."""
import gzip,re,tarfile
from pathlib import Path
import h5py, pandas as pd, requests
from scipy.sparse import csc_matrix
from marker_attribution import D, counts_by_marker, summarize
def run():
    archive=D/'GSE159115_RAW.tar'
    meta=D/'GSE159115_family.soft.gz'
    if not meta.exists():meta.write_bytes(requests.get('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159115/soft/GSE159115_family.soft.gz',timeout=50).content)
    if not archive.exists():
        u='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159115/suppl/GSE159115_RAW.tar'
        with requests.get(u,stream=True,timeout=120) as r,archive.open('wb') as f:
            r.raise_for_status()
            for block in r.iter_content(1024**2):f.write(block)
    assert archive.stat().st_size==120535040
    samples=gzip.decompress(meta.read_bytes()).decode().split('^SAMPLE = ')[1:]
    rows=[];rank_records=[]
    with tarfile.open(archive) as tar:
        for s in samples:
            gsm=s.splitlines()[0]
            chars=dict(x.split(': ',1) for x in re.findall(r'!Sample_characteristics_ch1 = (.*)',s) if ': ' in x)
            if chars.get('tissue')!='Tumor' or chars.get('tumor subtype')!='Clear Cell RCC':continue
            item=next(m for m in tar.getmembers() if m.name.startswith(gsm+'_'))
            p=D/item.name
            if not p.exists():p.write_bytes(tar.extractfile(item).read())
            with h5py.File(p,'r') as h:
                g=h['GRCh38'];counts=csc_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=g['shape'][:])
                rows.extend(counts_by_marker(counts.tocsr(),g['gene_names'].asstr()[:],gsm,chars['individual'],rank_records))
    a=pd.DataFrame(rows);assert a.patient.nunique()==7
    summarize(a,'renal_GSE159115')
    pd.concat(rank_records).to_csv(D/'renal_GSE159115_marker_rank.tsv',sep='\t',index=False)
if __name__=='__main__':run()

