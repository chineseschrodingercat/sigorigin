"""Fetch full PubMed title and abstract records for the four Entrez discovery inventories."""
import json
from xml.etree import ElementTree
import pandas as pd
import requests
from fetch_atlas import D
def text(element):
    return '' if element is None else ''.join(element.itertext()).strip()
def run():
    items=[]
    for disease in ['bladder','renal','lung','melanoma']:
        inventory=json.loads((D/(disease+'_entrez.json')).read_text(encoding='utf8'))
        ids=next(s for s in inventory if s['db']=='pubmed')['returned_ids']
        r=requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',params={'db':'pubmed','id':','.join(ids),'retmode':'xml'},timeout=40)
        r.raise_for_status()
        for record in ElementTree.fromstring(r.content).findall('PubmedArticle'):
            items.append((disease,text(record.find('MedlineCitation/PMID')),text(record.find('.//ArticleTitle')),' '.join(text(t) for t in record.findall('.//AbstractText'))))
    pd.DataFrame(items,columns=['query','PMID','title','abstract']).to_csv(D/'PubMed_titles_abstracts.tsv',index=False,sep='\t')
if __name__=='__main__':run()
