"""Retrieve the large unselected Vilnius tumor atlas via eight-MiB HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,gzip,shutil,time
from fetch_atlas import D
URL='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE242nnn/GSE242299/suppl/GSE242299_all_cells_50236_33538.h5ad.gz'
SIZE=5350598000
def run():
    destination=D/'vilnius_atlas.h5ad'
    if destination.exists():return
    compressed=D/'vilnius_atlas.gz'
    if not compressed.exists():
        folder=D/'vilnius_atlas.parts';folder.mkdir(exist_ok=True)
        big=32*1024**2;fine=8*1024**2
        def load(i):
            p=folder/str(i);size=min(big,SIZE-big*i)
            if p.exists() and p.stat().st_size==size:return
            temp=p.with_suffix('.work')
            with temp.open('wb') as out:
                for off in range(0,size,fine):
                    a=i*big+off;b=a+min(fine,size-off)-1
                    for retry in range(8):
                        try:
                            with requests.get(URL,headers={'Range':f'bytes={a}-{b}'},timeout=28) as r:
                                r.raise_for_status();assert r.headers.get('Content-Range')==f'bytes {a}-{b}/{SIZE}' and len(r.content)==b-a+1
                                out.write(r.content)
                            break
                        except Exception:
                            if retry==7:raise
                            time.sleep(min(30,3*(retry+1)))
            assert temp.stat().st_size==size;temp.replace(p)
        n=(SIZE+big-1)//big
        with ThreadPoolExecutor(3) as e:list(e.map(load,range(n)))
        tmp=compressed.with_suffix('.partial')
        with tmp.open('wb') as output:
            for i in range(n):
                with (folder/str(i)).open('rb') as part:shutil.copyfileobj(part,output,2**20)
        assert tmp.stat().st_size==SIZE;tmp.replace(compressed)
        for i in range(n):(folder/str(i)).unlink()
        folder.rmdir()
    with gzip.open(compressed,'rb') as f,destination.with_suffix('.building').open('wb') as out:shutil.copyfileobj(f,out,8*1024**2)
    destination.with_suffix('.building').replace(destination)
if __name__=='__main__':run()

