import requests,concurrent.futures,time,json
from pathlib import Path
import pandas as pd
from fetch_atlas import D
def go(pair):
 n,d=pair
 qs={ 'pubmed':f'({d}) AND ("single-cell"[tiab] OR "single cell"[tiab] OR scRNAseq[tiab]) AND (neutrophil*[tiab] OR granulocyte*[tiab] OR "BD Rhapsody"[tiab]) AND (atlas[tiab] OR microenvironment[tiab] OR tumor[tiab])','gds':f'({d}) AND ("single cell" OR "single-cell" OR "scRNA-seq") AND "Homo sapiens"[Organism]'}
 rows=[]
 for db,query in qs.items():
  try:
   r=requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi',params={'db':db,'retmode':'json','term':query,'retmax':10000},timeout=20);r.raise_for_status();a=r.json()['esearchresult'];rows.append({'db':db,'disease':n,'query':query,'count':a['count'],'returned_ids':a['idlist']});print(db,n,a['count'],flush=True)
  except Exception as e:rows.append({'db':db,'disease':n,'query':query,'error':str(e)})
 (D/(n+'_entrez.json')).write_text(json.dumps(rows,indent=2))
for task in [('bladder','"bladder cancer" OR "urothelial carcinoma"'),('renal','"renal cell carcinoma" OR "kidney cancer"'),('lung','"non-small cell lung cancer" OR NSCLC'),('melanoma','melanoma')]:go(task)
