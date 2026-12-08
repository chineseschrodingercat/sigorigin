import requests,time,concurrent.futures,hashlib,pandas as pd
from pathlib import Path
from fetch_atlas import D, fetch as ranged_fetch
def fetch(x):
 n,url,sz=x;p=D/n
 if p.exists() and p.stat().st_size==sz:return
 for attempt in range(3):
  try:
   with requests.get(url,stream=True,timeout=(25,180)) as r:
    r.raise_for_status()
    with p.with_suffix('.partial').open('wb') as f:
     for b in r.iter_content(1024*1024):f.write(b)
   assert p.with_suffix('.partial').stat().st_size==sz;p.with_suffix('.partial').replace(p);print(n,sz,flush=True);return
  except Exception as exc:
   if attempt==2:raise
   print(n,str(exc)[:180],flush=True)
items=[]
for g in ['GSE267718']:
 file_list=D/(g+'_files.txt')
 if not file_list.exists():
  u=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{g[:-3]}nnn/{g}/suppl/filelist.txt';r=requests.get(u,timeout=40);r.raise_for_status();file_list.write_bytes(r.content)
 tab=pd.read_csv(D/(g+'_files.txt'),sep='\t')
 for r in tab.itertuples(index=False,name=None):
  _,n,_,sz,_=r
  if 'Tumor' in n:
   gsm=n.split('_')[0];items.append((n,f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{n}',sz))
with concurrent.futures.ThreadPoolExecutor(6) as e:list(e.map(fetch,items))
ranged_fetch('melanoma','https://rdr.kuleuven.be/api/access/datafile/210951',2718597537,'.rds')

ranged_fetch('melanoma_malignant','https://rdr.kuleuven.be/api/access/datafile/28868',864438613,'.rds')
for n,h in [('melanoma','fbb62e4c67f02d34c16eaa077e27d846'),('melanoma_malignant','f94e6421eaf685954f8c07719ebcc32a')]:
 with (D/(n+'.rds')).open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==h
