"""Post-plan source-population check, restricted by author-released S17 IDs without selecting outcomes."""
import numpy as np
from openpyxl import load_workbook
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.duration.hazard_regression import PHReg

from javelin_inputs import BOOK, OUT, MARKERS


wb=load_workbook(BOOK,read_only=True,data_only=True)
hla={row[0] for row in wb["S17_HLA_subtypes"].iter_rows(min_row=3,max_col=1,values_only=True)}
all_patients=pd.read_csv(OUT/"JAVELIN_linked_patients.csv")
d=all_patients[all_patients.PATIENT_ID.isin(hla)].reset_index(drop=True)
assert len(hla)==len(d)==720
z=(d[MARKERS]-d[MARKERS].mean())/d[MARKERS].std(ddof=1)
is_combo=d.arm.eq("avelumab_axitinib").to_numpy()
arm_columns=np.column_stack([~is_combo,is_combo]).astype(float)
assert np.all(arm_columns.sum(axis=0)==[370,350])
six=all_patients.loc[~all_patients.PATIENT_ID.isin(hla),["arm","PFS_MONTHS","event"]].copy()
first_event=d[d.event.eq(1)].groupby("arm").PFS_MONTHS.min()
six["first_event_in_arm_months"]=six.arm.map(first_event)
assert six.event.eq(0).all() and six.PFS_MONTHS.lt(six.first_event_in_arm_months).all()
six.to_csv(OUT/"S13_six_additional_rows.csv",index=False)


def fit(x):
    return PHReg(d.PFS_MONTHS,x,status=d.event,strata=d.arm,ties="efron").fit(disp=False)


def compare(name,small,big,df):
    stat=2*(big.llf-small.llf)
    return {"comparison":name,"n":len(d),"events":int(d.event.sum()),"LR":float(stat),"df":df,"p":float(chi2.sf(stat,df))}


m=z["NeutIFN15"].to_numpy()[:,None]
sep=arm_columns*m
base=np.column_stack([arm_columns*z[name].to_numpy()[:,None] for name in MARKERS[1:]])
shared,ind=fit(m),fit(sep)
reference,full=fit(base),fit(np.column_stack([base,sep]))
cond_common=fit(np.column_stack([base,m]))
checks=[compare("interaction",shared,ind,1),compare("conditional_2df_increment",reference,full,2),
        compare("conditional_1df_interaction",cond_common,full,1)]
rstd=[]
for label,mod in [("standalone",ind),("with_references",full)]:
    v=np.zeros(len(mod.params));v[-2:]=[-1,1]
    contrast=float(v@mod.params);se=float(np.sqrt(v@mod.cov_params()@v))
    rstd.append({"model":label,"HR_ratio":np.exp(contrast),"low":np.exp(contrast-norm.ppf(.975)*se),
                 "high":np.exp(contrast+norm.ppf(.975)*se)})
pd.DataFrame(checks).to_csv(OUT/"S17_720_sensitivity_tests.csv",index=False)
pd.DataFrame(rstd).to_csv(OUT/"S17_720_sensitivity_interactions.csv",index=False)
source_ctl=pd.read_csv(OUT/"original_signature_control.csv")
ctrl=source_ctl[source_ctl.ID.isin(hla)].copy()
ctrl["high"]=ctrl.original_26_gene_score.ge(ctrl.original_26_gene_score.median()).astype(float)
published=[]
for arm,group in ctrl.groupby("TRT01P"):
    cox=PHReg(group.PFS_P,group[["high"]],status=group.event,ties="efron").fit()
    published.append({"arm":arm,"n":len(group),"events":int(group.event.sum()),"hr":np.exp(cox.params[0]),
                      "low":np.exp(cox.conf_int()[0,0]),"high":np.exp(cox.conf_int()[0,1])})
pd.DataFrame(published).to_csv(OUT/"S17_720_published_control.csv",index=False)
print(pd.DataFrame(checks).to_string(index=False))
print(pd.DataFrame(rstd).to_string(index=False))
print(pd.DataFrame(published).to_string(index=False))
