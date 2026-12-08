"""Read only complete barcode members and the Matrix Market header of each stored RAR member."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import csv
import gzip
import json
import re
import time
import zlib

import requests


root=Path(__file__).resolve().parent/'escc_sources'
manifest=json.loads((root/'zenodo.json').read_text(encoding='utf8'))
headers={v['archive']:v for v in json.loads((root/'archive_members.json').read_text(encoding='utf8'))}


def small_range(url,start,end,expected_size):
    for retry in range(5):
        q=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(8,18),stream=True)
        if q.status_code in (429,500,502,503,504):
            q.close();time.sleep(2**retry+1);continue
        q.raise_for_status()
        if q.status_code!=206 or q.headers.get('Content-Range')!=f'bytes {start}-{end}/{expected_size}':
            q.close();raise ValueError('Server did not return the requested bounded range')
        data=q.content;q.close();assert len(data)==end-start+1
        return data
    raise RuntimeError('Server rate limit')


def inspect(item):
    name=item['key'];url=item['links']['self'];total=item['size']
    bc,ft,mt=[v for v in headers[name]['members'] if v['size']>0]
    assert all(v['compression']==48 for v in (bc,ft,mt))
    assert [v['name'].split('/')[-1] for v in (bc,ft,mt)]==['barcodes.tsv.gz','features.tsv.gz','matrix.mtx.gz']
    b=small_range(url,0,bc['size']+1023,total)
    i=b.index(b'\x1f\x8b',b.index(b'barcodes.tsv.gz')+len('barcodes.tsv.gz'))
    barcodes=gzip.decompress(b[i:i+bc['size']]).decode().splitlines()
    marker=bc['size']+ft['size']
    window=small_range(url,marker,marker+32767,total)
    i=window.index(b'\x1f\x8b',window.index(b'matrix.mtx.gz')+len('matrix.mtx.gz'))
    lines=zlib.decompressobj(16+zlib.MAX_WBITS).decompress(window[i:],10000).decode().splitlines()
    assert lines[0].startswith('%%MatrixMarket')
    dimension_index=next(i for i,s in enumerate(lines) if not s.startswith('%'))
    dimensions=[int(x) for x in lines[dimension_index].split()]
    unusual=[x for x in barcodes if not re.fullmatch(r'[ACGTN]+-\d+',x)]
    return {'archive':name,'n_barcodes':len(barcodes),'n_nonstandard_barcodes':len(unusual),'example_nonstandard':';'.join(unusual[:2]),'example_barcode':barcodes[0],'matrix_columns':dimensions[1],'matrix_comments':' '.join(lines[1:dimension_index]),'bytes_read':len(b)+len(window)}


if __name__=='__main__':
    fp=root/'barcode_and_matrix_headers.csv';rows={}
    if fp.exists():
        with fp.open(encoding='utf8') as h:rows={r['archive']:r for r in csv.DictReader(h)}
    sel=[x for x in manifest['files'] if x['key'].startswith('10X') and x['key'] not in rows]
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending={pool.submit(inspect,item):item['key'] for item in sel}
        for future in as_completed(pending):
            k=pending[future]
            try:
                row=future.result();rows[k]=row
                with fp.open('w',newline='',encoding='utf8') as h:
                    w=csv.DictWriter(h,fieldnames=list(row));w.writeheader();w.writerows(rows.values())
            except Exception as exc:print(k,str(exc)[:130],flush=True)
    print('archives',len(rows),'nonstandard',sum(int(x['n_nonstandard_barcodes']) for x in rows.values()),'cells',sum(int(x['n_barcodes']) for x in rows.values()),'all concordant',all(int(x['matrix_columns'])==int(x['n_barcodes']) for x in rows.values()),'bytes',sum(int(x['bytes_read']) for x in rows.values()),'comments',set(x['matrix_comments'] for x in rows.values()),flush=True)
