"""Read the public LuCA observation metadata with HTTP ranges; expression stays unopened."""
from collections import OrderedDict
import io
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

URL="https://datasets.cellxgene.cziscience.com/46e0287b-9a33-4e83-99f3-8c044131bfdc.h5ad"
ROOT=Path(__file__).resolve().parent

class RemoteFile(io.RawIOBase):
    blocksize=1024*512

    def __init__(self,url):
        self.url=url
        self.conn=requests.Session()
        self.conn.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
                         status_forcelist=[429,500,502,503,504])))
        r=self.conn.get(url,headers={"Range":"bytes=0-0"},timeout=30)
        r.raise_for_status()
        self.length=int(r.headers["Content-Range"].split("/")[-1])
        self.pos=0
        self.cache=OrderedDict()

    def tell(self):
        return self.pos

    def seek(self,offset,whence=0):
        self.pos={0:0,1:self.pos,2:self.length}[whence]+offset
        return self.pos

    def readinto(self,buf):
        available=min(len(buf),self.length-self.pos)
        completed=0
        while completed<available:
            index,offset=divmod(self.pos,self.blocksize)
            if index not in self.cache:
                lo=index*self.blocksize
                hi=min(lo+self.blocksize,self.length)-1
                res=self.conn.get(self.url,headers={"Range":f"bytes={lo}-{hi}"},timeout=50)
                if res.status_code!=206 or len(res.content)!=hi-lo+1:
                    raise IOError(f"Incorrect HTTP range {lo}-{hi}: {res.status_code}")
                self.cache[index]=res.content
                if len(self.cache)>100:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(index)
            block=self.cache[index]
            size=min(len(block)-offset,available-completed)
            buf[completed:completed+size]=block[offset:offset+size]
            self.pos+=size
            completed+=size
        return completed

def as_column(group):
    if isinstance(group,h5py.Dataset):
        return group.asstr()[:] if group.dtype.kind in "SO" else group[:]
    cats=group["categories"].asstr()[:]
    return pd.Categorical.from_codes(group["codes"][:],cats)

def main():
    with h5py.File(RemoteFile(URL),"r") as f:
        obs=f["obs"]
        print("columns",list(obs.keys()),flush=True)
        for group in ("study","dataset","dataset_origin","dataset_id","sample_type","tissue","tissue_type",
                      "tissue_or_organ_of_origin","cell_type_coarse","cell_type","condition"):
            if group in obs:
                print(group,pd.Series(as_column(obs[group])).value_counts().head(60).to_dict(),flush=True)
        # Exact source-specific names are present in the released core atlas.
        keys=[n for n in ("dataset","study","dataset_origin","donor_id","patient","sample_type","origin",
                          "condition","tissue","tissue_type","cell_type","cell_type_major","cell_type_coarse","cell_type_tumor") if n in obs]
        a=pd.DataFrame({n:as_column(obs[n]) for n in keys})
        primary=a.loc[a.origin.eq("tumor_primary"),["study","donor_id","cell_type"]].copy()
        labels=primary["cell_type"].astype("string")
        primary["neut"]=labels.eq("neutrophil")
        primary["other_myeloid"]=labels.str.contains("monocyte|macrophage|dendritic",case=False,na=False)
        donor=primary.groupby(["study","donor_id"],observed=True)[["neut","other_myeloid"]].sum()
        donor["eligible_25"]=donor.neut.ge(25)&donor.other_myeloid.ge(25)
        per_study=donor.groupby(level=0).agg(n_primary_patients=("neut","size"),
                   adequate_neut_and_comparator=("eligible_25","sum"),neutrophils=("neut","sum"))
        per_study.to_csv(ROOT/"luca_primary_coverage.tsv",sep="\t")
        select=np.zeros(len(a),dtype=bool)
        for col in ("study","dataset","dataset_origin","donor_id","patient"):
            if col in a:
                select|=a[col].astype(str).str.contains(r"UKIM[-_ ]?V|Salcher",case=False,regex=True).values
        a=a.loc[select]
        if a.empty:
            print("Source field requires inspection",flush=True)
            return
        out=a.groupby(keys,observed=True,dropna=False).size().reset_index(name="cells")
        out.to_csv(ROOT/"luca_source_counts.tsv",sep="\t",index=False)
        print("selected",len(a),keys,flush=True)

if __name__=="__main__":
    main()
