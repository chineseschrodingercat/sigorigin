from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import time

import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
SRC=HERE/"sources";RAW=HERE/"data";RAW.mkdir(exist_ok=True)
manifest=json.loads((SRC/"GSE234933_download_manifest.json").read_text(encoding="utf8"))
CHUNK=24*1024*1024


def getpart(task):
    url,path,start,end,total=task
    amount=end-start+1
    if path.exists() and path.stat().st_size==amount:
        return
    for a in range(5):
        try:
            headers={"Range":f"bytes={start}-{end}"}
            request_url=url if a==0 else url+"&range_part="+str(start)+"&attempt="+str(a)
            with requests.get(request_url,headers=headers,timeout=(15,50),stream=True) as r:
                r.raise_for_status()
                if headers and r.headers.get("Content-Range")!=f"bytes {start}-{end}/{total}":
                    raise ValueError(f"Unexpected {r.status_code}: "+str(r.headers.get("Content-Range")))
                temp=path.with_suffix(path.suffix+".tmp")
                with temp.open("wb") as f:
                    for block in r.raw.stream(1048576,decode_content=False):
                        if block:f.write(block)
                if temp.stat().st_size!=amount:raise ValueError(str(temp.stat().st_size))
                os.replace(temp,path)
            return
        except Exception:
            if a==4:raise
            time.sleep(1.4**a)


def main():
    tasks=[]; full=[]
    for d in manifest:
        name,size=d["file"],d["size"];dest=RAW/name
        if dest.exists() and dest.stat().st_size==size:continue
        if size<CHUNK:
            tasks.append((d["url"],dest,0,size-1,size));continue
        chunks=RAW/(name+".parts");chunks.mkdir(exist_ok=True)
        parts=[]
        for i in range(0,size,CHUNK):
            path=chunks/f"{i:012d}.part";parts.append(path)
            tasks.append((d["url"],path,i,min(i+CHUNK,size)-1,size))
        full.append((dest,parts,size))
    with ThreadPoolExecutor(max_workers=9)as ex:
        fut={ex.submit(getpart,t):t for t in tasks}
        for i,q in enumerate(as_completed(fut),1):
            q.result()
            if i%8==0 or i==len(fut):print(i,"/",len(fut),flush=True)
    for dest,parts,size in full:
        tmp=dest.with_suffix(dest.suffix+".tmp")
        with tmp.open("wb")as ou:
            for f in parts:
                with f.open("rb")as r:
                    for piece in iter(lambda:r.read(1048576),b""):ou.write(piece)
        assert tmp.stat().st_size==size
        os.replace(tmp,dest)
    result=[]
    for d in manifest:
        path=RAW/d["file"]
        with path.open("rb")as r:sha=hashlib.file_digest(r,"sha256").hexdigest()
        result.append(dict(file=d['file'],url=d['url'],bytes=path.stat().st_size,sha256=sha))
    pd.DataFrame(result).to_csv(SRC/"downloaded_files.tsv",sep="\t",index=False)
    print("Verified files",len(result),flush=True)


if __name__=="__main__":main()
