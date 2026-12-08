"""Fetch the three large public sources for the revision, verifying each byte stream."""
from pathlib import Path
import json,hashlib
import requests
root=Path(__file__).resolve().parents[2]
manifest=root/'phase6/inputs/reviewer_downloads.json'
for row in json.loads(manifest.read_text()):
 dest=root/row['file'];dest.parent.mkdir(parents=True,exist_ok=True)
 def digest(p):
  with p.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
 if dest.is_file() and digest(dest)==row['sha256']:continue
 with requests.get(row['url'],stream=True,timeout=(20,180)) as res:
  res.raise_for_status();tmp=dest.with_suffix(dest.suffix+'.part')
  with tmp.open('wb') as f:
   for block in res.iter_content(2**20):f.write(block)
 assert digest(tmp)==row['sha256'],dest.name
 tmp.replace(dest)
 print(dest.name,flush=True)
