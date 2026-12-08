"""Inspect public RAR headers by HTTP byte ranges without fetching expression matrices.

Dependency: rarfile 4.2 or later. Reads an optional RARFILE_PYTHONPATH directory.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import json
import os
import sys
import time

import requests

if os.environ.get('RARFILE_PYTHONPATH'):
    sys.path.insert(0, os.environ['RARFILE_PYTHONPATH'])
import rarfile

root=Path(__file__).resolve().parent
manifest=json.loads((root/'escc_sources'/'zenodo.json').read_text(encoding='utf8'))


class RemoteArchive(io.RawIOBase):
    def __init__(self,url,size):
        self.url=url
        self.size=size
        self.offset=0
        self.cache={}
        self.received=0
        self.session=requests.Session()

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.offset

    def seek(self,pos,whence=0):
        if whence==1: pos+=self.offset
        if whence==2: pos+=self.size
        self.offset=pos
        return pos

    def read(self,n=-1):
        if n<0: n=self.size-self.offset
        n=max(0,min(n,self.size-self.offset))
        result=bytearray()
        while n:
            start=(self.offset//16384)*16384
            if start not in self.cache:
                end=min(start+16384,self.size)-1
                for trial in range(5):
                    response=self.session.get(self.url,headers={'Range':f'bytes={start}-{end}'},timeout=(6,15),stream=True)
                    if response.status_code==429 or response.status_code>=500:
                        response.close();time.sleep(2+2*trial);continue
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        response.close();raise RuntimeError(f'Unexpected HTTP range at {self.offset}')
                    block=response.content;response.close()
                    assert len(block)==end-start+1
                    self.cache[start]=block;self.received+=len(block)
                    break
                if start not in self.cache: raise RuntimeError('HTTP range temporarily unavailable')
            avail=self.cache[start][self.offset-start:self.offset-start+n]
            result.extend(avail);self.offset+=len(avail);n-=len(avail)
        return bytes(result)


def inspect(record):
    with RemoteArchive(record['links']['self'],record['size']) as remote:
        with rarfile.RarFile(remote) as arc:
            files=[{'name':m.filename,'size':m.file_size,'compression':m.compress_type} for m in arc.infolist()]
        return {'archive':record['key'],'bytes_received':remote.received,'members':files}


if __name__=='__main__':
    targets=manifest['files']
    if len(sys.argv)>1: targets=[x for x in targets if x['key'] in sys.argv[1:]]
    output=root/'escc_sources'/'archive_members.json'
    records={x['archive']:x for x in json.loads(output.read_text(encoding='utf8'))} if output.exists() else {}
    targets=[x for x in targets if x['key'] not in records]
    with ThreadPoolExecutor(max_workers=3) as exe:
        futures=[exe.submit(inspect,rec) for rec in targets]
        for rec, fut in zip(targets,futures):
            try:
                result=fut.result(); records[result['archive']]=result
                output.write_text(json.dumps(list(records.values()),indent=2),encoding='utf8')
                print(rec['key'],result['bytes_received'],len(result['members']),[m['name'] for m in result['members'][:5]],flush=True)
            except Exception as exc:
                print(rec['key'],type(exc).__name__,str(exc)[:180],flush=True)
