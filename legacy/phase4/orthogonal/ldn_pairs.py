from pathlib import Path
import gzip
import tarfile
import re
import numpy as np
import pandas as pd
from gbm_paired import IFN,IFN4,GAMMA,ANCHORS

base=Path(__file__).resolve().parent
src=base/'sources'
counts=pd.read_csv(src/'GSE234164_Dataset_1_matrix_ub_fcounts.txt.gz',sep='\t',comment='#')
with tarfile.open(src/'GSE271618_RAW.tar') as tar:
    file=next(k for k in tar.getnames() if 'PBN_features' in k)
    features=pd.read_csv(gzip.GzipFile(fileobj=tar.extractfile(file)),sep='\t',header=None)
programs={'IFN15':IFN,'CRC4':IFN4,'IFNG6':GAMMA,**{g:[g] for g in dict.fromkeys(IFN+GAMMA+ANCHORS)}}
genes=set(sum(programs.values(),[]))
ens=features[features[1].isin(genes)][[0,1]].set_index(0)[1]
samples=[c for c in counts if c.endswith('.bam')]
counts=counts.set_index('Geneid')[samples]
assert len(samples)==10 and counts.index.is_unique and (counts>=0).all().all()
symbols=counts.index.str.split('.').str[0].map(ens)
totals=counts.sum()
gene=counts.loc[symbols.notna()].groupby(symbols[symbols.notna()]).sum()
assert set(IFN+GAMMA).issubset(gene.index)
rows=[]
for pt,cancer in [('MYKA','ovarian'),('P17C','lung')]:
    for gate in ['45hi','45low']:
        tc=next(c for c in samples if f'{pt}-gMDSC-Tumor' in c)
        bc=next(c for c in samples if f'{pt}-gMDSC-{gate}-Blood' in c)
        for name,gs in programs.items():
            gs=[g for g in gs if g in gene.index]
            if not gs: continue
            tumor=np.log2(1+gene.loc[gs,tc]*1e6/totals[tc])
            blood=np.log2(1+gene.loc[gs,bc]*1e6/totals[bc])
            rows.append(dict(patient=pt,cancer=cancer,blood_LDN_gate=gate,endpoint=name,n_genes=len(gs),tumor_library_reads=totals[tc],blood_library_reads=totals[bc],
                             tumor_mean_log2cpm=tumor.mean(),blood_mean_log2cpm=blood.mean(),delta_log2=tumor.mean()-blood.mean()))
out=pd.DataFrame(rows)
out.to_csv(base/'results/ldn_pairs.tsv',sep='\t',index=False)
print(out[out.endpoint.isin(['IFN15','CRC4','IFNG6'])][['patient','blood_LDN_gate','endpoint','delta_log2']].to_string(index=False))
