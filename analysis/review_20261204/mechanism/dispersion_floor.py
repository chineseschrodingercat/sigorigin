"""Count observed-label Poisson floors under the archived bulk CV construction."""
import numpy as np
import pandas as pd
from closed_form import BASE,P15,save
from dependence import group_estimates,SEED


def main():
    genes=pd.read_csv(BASE/'open_group_gene_universe.txt',header=None)[0]
    mat=pd.read_csv(BASE/'inputs/IM210_blinded_linear_TPM_298.tsv.gz',sep='\t',index_col=0).loc[genes]
    df=pd.read_csv(BASE/'inputs/design_membership.tsv',sep='\t').query("draw=='observed'")
    rng=np.random.default_rng(SEED+int.from_bytes(b'observed','little')%10**7)
    result=[]
    for label, name in ((1,'R'),(0,'NR')):
        x=mat.loc[:,df.loc[df.label==label,'blind']].to_numpy().T
        mu,ecv,pcv=group_estimates(None,x,rng,'bulk')
        for mode,cv in [('estimate',ecv),('patient',pcv)]:
            floor=mu*(cv**2)<=1
            for subset,which in [('NeutIFN15',genes.isin(P15)),('all',np.ones(len(genes),dtype=bool))]:
                result.append(dict(group=name,dispersion=mode,subset=subset,genes=int(which.sum()),
                                   poisson_floor=int(np.sum(floor&which)),zero_mean=int(np.sum((mu==0)&which))))
    out=pd.DataFrame(result)
    save(out,'observed_poisson_floor.tsv')
    print(out.to_string(index=False))


if __name__=='__main__':
    main()
