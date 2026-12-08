"""Post hoc robustness audit of the prespecified donor-level IFN15 correlation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

root=Path(__file__).resolve().parent
inputs=pd.read_csv(root/'Wu_pseudobulk.csv')
genes='IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6'.split()
coverage=pd.read_csv(root/'Wu_paired_coverage.csv')
people=coverage.loc[coverage.protocol.eq('main_CD66b')&coverage.blood.ge(20)&coverage.tumor.ge(20),'clinical_patient'].to_list()
b=inputs[inputs.compartment.eq('Circulating')].set_index('patient').loc[people]
t=inputs[inputs.compartment.eq('Cancer')].set_index('patient').loc[people]
assert (b.cancer==t.cancer).all() and len(people)==17

def rho(a,b):return float(spearmanr(a,b).statistic)
leave_gene=[]
for gene in genes:
    others=[g for g in genes if g!=gene]
    leave_gene.append({'omitted':gene,'rho':rho(b[others].mean(axis=1),t[others].mean(axis=1))})
pd.DataFrame(leave_gene).to_csv(root/'Wu_leave_one_gene_out.csv',index=False)
leave_person=[rho(b.IFN15.drop(p),t.IFN15.drop(p)) for p in people]

def residual_ranks(frame):
    # Each blood or tumor readout is adjusted against the depth of that same preparation.
    count=frame.n_cells.to_numpy(); depth=frame.total_library_UMI_if_verified.to_numpy()/count
    X=np.column_stack([np.ones(len(count)),rankdata(count),rankdata(depth)])
    y=rankdata(frame.IFN15);return y-X@np.linalg.lstsq(X,y,rcond=None)[0]

result={'participants':len(b),'observed_rho':rho(b.IFN15,t.IFN15),
        'alternate_target_UMI_fraction_rho':rho(b.target_percent_library_if_verified,t.target_percent_library_if_verified),
        'leave_one_gene_rho_range':[min(x['rho'] for x in leave_gene),max(x['rho'] for x in leave_gene)],
        'leave_one_patient_rho_range':[min(leave_person),max(leave_person)],
        'own_depth_adjusted_partial_rank_association':float(np.corrcoef(residual_ranks(b),residual_ranks(t))[0,1]),
        'rho_blood_IFN15_vs_recovered_cells':rho(b.IFN15,b.n_cells),'rho_tumor_IFN15_vs_recovered_cells':rho(t.IFN15,t.n_cells),
        'rho_blood_IFN15_vs_mean_UMI_per_cell':rho(b.IFN15,b.total_library_UMI_if_verified/b.n_cells),'rho_tumor_IFN15_vs_mean_UMI_per_cell':rho(t.IFN15,t.total_library_UMI_if_verified/t.n_cells)}
(root/'Wu_patient_pairing_robustness.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
