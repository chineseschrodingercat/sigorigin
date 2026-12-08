"""Log publicly returned records for the focused CRC spatial/protein search."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import requests
import pandas as pd
from fetch import RAW
queries={
    'CRC_spatial_full_panel': '(TITLE_ABS:colorectal OR TITLE_ABS:"colon cancer" OR TITLE_ABS:"colon carcinoma") AND ("Visium HD" OR "whole transcriptome spatial" OR "CosMx" OR "GeoMx WTA" OR "spatial whole transcriptome")',
    'CRC_spatial_panel_protein': '(TITLE_ABS:colorectal OR TITLE_ABS:"colon cancer" OR TITLE_ABS:"colon carcinoma") AND (MX1 OR MxA OR ISG15 OR IFIT3 OR IFIT2 OR GBP1 OR "GBP-1" OR HERC5 OR UBE2L6 OR XAF1 OR PARP9 OR PARP14 OR APOL6 OR IFI6 OR IRF7 OR RSAD2 OR IFIT1) AND (TITLE_ABS:immunohistochem* OR TITLE_ABS:immunofluorescen* OR TITLE_ABS:"imaging mass cytometry" OR TITLE_ABS:"spatial proteom*" OR TITLE_ABS:CODEX)',
    'CRC_joint_lineage_protein': '(TITLE_ABS:colorectal OR TITLE_ABS:"colon cancer") AND (MX1 OR ISG15 OR IFIT3 OR GBP1 OR "MxA") AND (neutrophil* OR granulocyte* OR CD66b) AND ("imaging mass cytometry" OR CODEX OR "multiplex immunofluorescence" OR CyCIF)',
}
def execute(task):
    name,query=task
    cursor='*'
    rows=[]
    while cursor:
        response=requests.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',params={'query':query,'format':'json','pageSize':1000,'cursorMark':cursor},timeout=55)
        response.raise_for_status()
        data=response.json()
        entries=data['resultList']['result']
        rows.extend(entries)
        if not entries or not data.get('nextCursorMark') or len(rows)>=data['hitCount']:break
        cursor=data['nextCursorMark']
    return {'query':name,'string':query,'total':data['hitCount'],'retrieved':len(rows),'when_utc':datetime.now(timezone.utc).isoformat()},[dict(query=name,id=x['id'],source=x['source'],title=x.get('title'),doi=x.get('doi'),pmcid=x.get('pmcid')) for x in rows]
if __name__=='__main__':
    dest=RAW.parent/'search'
    dest.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        result=list(pool.map(execute,queries.items()))
    pd.DataFrame([x[0] for x in result]).to_csv(dest/'europepmc_queries.tsv',sep='\t',index=False)
    pd.DataFrame([r for x in result for r in x[1]]).to_csv(dest/'europepmc_records.tsv',sep='\t',index=False)
    print([x[0] for x in result])
