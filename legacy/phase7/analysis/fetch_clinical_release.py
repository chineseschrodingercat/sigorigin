from pathlib import Path
import hashlib,json,requests
root=Path(__file__).resolve().parents[2];h=root/'phase7';d=json.loads((h/'inputs/IMvigor_cds_provenance.json').read_text())[0]
url='https://raw.githubusercontent.com/'+d['repo']+'/'+d['commit']+'/'+d['path']
out=h/'inputs/IMvigor_cds.RData'
def verify(p):
 if not p.exists() or p.stat().st_size!=d['bytes']:return False
 digest=hashlib.sha1(b'blob '+str(d['bytes']).encode()+b'\0')
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):digest.update(chunk)
 return digest.hexdigest()==d['blob']
if not verify(out):
 tmp=out.with_suffix('.part')
 with requests.get(url,stream=True,timeout=(15,120)) as rs:
  rs.raise_for_status()
  with tmp.open('wb') as f:
   for chunk in rs.iter_content(2**20):f.write(chunk)
 assert verify(tmp)
 tmp.replace(out)
print('Verified released study object',d['blob'])
clinical=root/'lanes/capture/data_clinical_sample.txt'
clinical.parent.mkdir(parents=True,exist_ok=True)
expected='e21ff3efb00ecf583a90a804551cf0122aff0dc5819d9d8f6af6c2d9af064eb1'
if not clinical.exists() or hashlib.sha256(clinical.read_bytes()).hexdigest()!=expected:
 url=('https://media.githubusercontent.com/media/cBioPortal/datahub/1da5c747e4fdb6125e46410e61842a786e134833/'
      'public/blca_iatlas_imvigor210_2017/data_clinical_sample.txt')
 response=requests.get(url,timeout=(15,60))
 response.raise_for_status()
 if hashlib.sha256(response.content).hexdigest()!=expected:
  raise ValueError('Clinical response table differs from the release')
 tmp=clinical.with_suffix('.part')
 tmp.write_bytes(response.content)
 tmp.replace(clinical)
(h/'results').mkdir(parents=True,exist_ok=True)
