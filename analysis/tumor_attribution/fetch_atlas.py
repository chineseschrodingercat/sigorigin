"""Download versioned atlas assets with resumable parallel ranges and verify byte counts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, json, time, requests, os
ROOT = Path(__file__).resolve().parents[2]
D = Path(os.environ.get('NEUTIFN_ATTRIBUTION_DATA', ROOT/'data/tumor_attribution')).resolve()
D.mkdir(exist_ok=True,parents=True)
def fetch(name,url,size,extension=".h5ad"):
    out = D/(name+extension)
    if out.exists() and out.stat().st_size==size: return
    chunk=32*1024**2
    parts=D/(name+'.parts');parts.mkdir(exist_ok=True)
    def part(i):
        left=i*chunk;right=min(size-1,left+chunk-1)
        target=parts/str(i)
        if target.exists() and target.stat().st_size==right+1-left:return
        for attempt in range(6):
            try:
                # The query distinguishes byte ranges even behind caching proxies.
                with requests.get(url+f'?part={i}&retry={attempt}',headers={'Range':f'bytes={left}-{right}'},timeout=120,stream=True) as r:
                    r.raise_for_status()
                    assert r.headers.get('Content-Range','').startswith(f'bytes {left}-{right}/')
                    with target.open('wb') as f:
                        for b in r.iter_content(1024**2): f.write(b)
                    assert target.stat().st_size==right-left+1
                return
            except Exception:
                if attempt==5:raise
                time.sleep(min(10,2**attempt))
    n=(size+chunk-1)//chunk
    with ThreadPoolExecutor(10) as ex:list(ex.map(part,range(n)))
    import shutil
    with out.with_suffix('.building').open('wb') as f:
        for i in range(n):
            with (parts/str(i)).open('rb') as g:shutil.copyfileobj(g,f,4*1024**2)
    out.with_suffix('.building').replace(out)
    for i in range(n):(parts/str(i)).unlink()
    parts.rmdir()
if __name__=='__main__':
    import sys
    ids={'renal':'5af90777-6760-4003-9dba-8f945fec6fdf','lung':'232f6a5a-a04c-4758-a6e8-88ab2e3a6e69','lung_extended':'1e6a6ef9-7ec9-4c90-bbfb-2ad3c3165fd1'}
    catalog=json.loads(Path(__file__).with_name('pinned_czi_assets.json').read_text())
    for n in sys.argv[1:]:
        asset=next(x for x in catalog if x['dataset_id']==ids[n])['assets'][0]
        print(n,asset,flush=True);fetch(n,asset['url'],asset['filesize']);print('finished',n,flush=True)


