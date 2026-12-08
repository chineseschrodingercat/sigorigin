"""Fetch the public CRC count matrix in resumable verified byte ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import sleep
import hashlib
import requests


HERE=Path(__file__).resolve().parent
SOURCE='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE236nnn/GSE236581/suppl/GSE236581_counts.mtx.gz'
ALTERNATE='https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSE236581&format=file&file=GSE236581%5Fcounts%2Emtx%2Egz'
BASE=SOURCE.rsplit('/',1)[0]+'/'
EXPECTED='360a81fd6a5c0414b243269539cd6936347696fa71c3789b42b5d7690db3f63b'
SUPPORT={
    'GSE236581_CRC-ICB_metadata.txt.gz':(BASE+'GSE236581_CRC-ICB_metadata.txt.gz','7ecdb3b24e7e40e41676fd18f2b4ef5615506c06cb218c0a961dcfbe49e622c6'),
    'GSE236581_barcodes.tsv.gz':(BASE+'GSE236581_barcodes.tsv.gz','c43723bb3ace3df055c6d1d6716a43e8cf81ab182ee7219ee92c60af5bee71d5'),
    'GSE236581_features.tsv.gz':(BASE+'GSE236581_features.tsv.gz','9fa791c7c082a66d2a7567620dd66dbbc82bcda1dbb0ceb145a4ce1c25540fc4'),
    'GSE236581_CancerCell_mmc2.xlsx':('https://ars.els-cdn.com/content/image/1-s2.0-S1535610824002344-mmc2.xlsx','cd6e0eb2bb7eac349c891f017ac130ae02aa385ce7c069e6853368af408f31e3')}


def main():
    dest=HERE/'sources'/'GSE236581_counts.mtx.gz'
    dest.parent.mkdir(exist_ok=True);(HERE/'results').mkdir(exist_ok=True)
    for name,(url,expected) in SUPPORT.items():
        file=dest.parent/name
        if not file.exists():
            r=requests.get(url,timeout=(15,90));r.raise_for_status();assert hashlib.sha256(r.content).hexdigest()==expected
            file.write_bytes(r.content)
        with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==expected
    if dest.exists() and dest.stat().st_size==4232498668:
        with dest.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED
        return
    folder=HERE/'sources'/'crc_count_parts'
    folder.mkdir(exist_ok=True)
    probe=requests.get(SOURCE,headers={'Range':'bytes=0-0'},timeout=25)
    probe.raise_for_status()
    total=int(probe.headers['Content-Range'].split('/')[-1]);assert total==4232498668
    size=16*2**20
    blocks=[(i,j,min(total-1,j+size-1)) for i,j in enumerate(range(0,total,size))]
    def fetch(job):
        i,start,end=job; path=folder/f'part_{i:03d}'
        if path.exists() and path.stat().st_size==end-start+1:return
        for trial in range(6):
            tmp=path.with_suffix('.tmp')
            try:
                granularity=size if trial==0 else (2**21 if trial<3 else 2**19)
                # Some larger byte ranges are intermittently rejected by the public FTP mirror.
                with tmp.open('wb') as fh:
                    for a in range(start,end+1,granularity):
                        b=min(end,a+granularity-1);address=SOURCE if trial==0 else ALTERNATE
                        with requests.get(address,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},stream=True,timeout=(10,35)) as r:
                            r.raise_for_status();assert r.status_code==206
                            assert r.headers['Content-Range']==f'bytes {a}-{b}/{total}'
                            for chunk in r.iter_content(2**20):fh.write(chunk)
                assert tmp.stat().st_size==end-start+1
                tmp.replace(path)
                return
            except (requests.RequestException,OSError,AssertionError):
                if trial==5:raise
                sleep(2+trial)
    with ThreadPoolExecutor(10) as ex:
        futures=[ex.submit(fetch,j) for j in blocks]
        for j,f in enumerate(as_completed(futures),1):
            f.result()
            if j%30==0:print(j,'/',len(blocks),flush=True)
    tmp=dest.with_suffix('.assembling');digest=hashlib.sha256()
    with tmp.open('wb') as output:
        for i,start,end in blocks:
            chunk=(folder/f'part_{i:03d}').read_bytes();output.write(chunk);digest.update(chunk)
    assert tmp.stat().st_size==total and digest.hexdigest()==EXPECTED;tmp.replace(dest)
    print('sha256',digest.hexdigest(),flush=True)
    for i,start,end in blocks:
        (folder/f'part_{i:03d}').unlink()
        (folder/f'part_{i:03d}.tmp').unlink(missing_ok=True)
    folder.rmdir()


if __name__=='__main__': main()
