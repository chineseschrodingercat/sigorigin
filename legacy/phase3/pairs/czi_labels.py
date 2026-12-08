from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,re
import fsspec,h5py,pandas as pd,numpy as np

root=Path(__file__).resolve().parent

def decode(node):
    if isinstance(node,h5py.Group):
        s=node['categories'].asstr()[()] if node['categories'].dtype.kind in ['O','S','U'] else node['categories'][()]
        ix=node['codes'][()]
        return pd.Categorical.from_codes(ix,categories=s)
    if node.dtype.kind in ['O','S','U']: return node.asstr()[()]
    return node[()]

def run(k):
    study=json.loads((root/(k+'_collection.json')).read_text(encoding='utf8'))
    ds=max(study['datasets'],key=lambda d:d['cell_count'])
    geo=ds['assets'][0]['url']
    with fsspec.open(geo,block_size=2*1024**2,cache_type='blockcache',mode='rb').open() as fp,h5py.File(fp,'r') as h:
        obs=h['obs']; print(k, list(obs),flush=True)
        result={}
        for name in obs:
            if name.endswith('ontology_term_id') or name in ['observation_joinid','_index']: continue
            if re.search(r'cell.?type|cluster|donor|sample|patient|orig|subtype|tissue|site|categor|specimen|granul|study|source|lineage|disease|state|annot|id\.patient',name,re.I):
                try: result[name]=decode(obs[name])
                except Exception as er: print(k,name,er,flush=True)
        result=pd.DataFrame(result)
        result.to_csv(root/(k+'_all_cell_metadata.tsv.gz'),sep='\t',index_label='row')
        print(k,[(name,str(result[name].value_counts().head(15).to_dict())[:220]) for name in result if 'cell_type' in name or 'tissue' in name],flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(4) as ex:list(ex.map(run,['jenkins','guim','kidney_k','kidney_li']))
