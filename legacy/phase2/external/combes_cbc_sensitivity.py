"""CBC-reweighted IFN15 in captured leukocytes, conditional on stable per-cell yield."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root = Path(__file__).resolve().parent
df = pd.read_csv(root/'Combes_donor_summary.tsv',sep='\t').set_index('sample')
by = pd.read_csv(root/'Combes_donor_lineages.tsv',sep='\t')
leuk = by[~by.lineage.isin(['RBC','platelets'])].groupby('sample')[['cells','IFN15']].sum()
q = df.loc[(df.neut_cells>=25)&(df.mono_dc_cells>=25)&df.cbc_neut_fraction.notna()].copy()
q['IFN15_per_captured_neut'] = q.neut_IFN15/q.neut_cells
q['IFN15_per_other_captured_leuk'] = (leuk.IFN15-q.neut_IFN15)/(leuk.cells-q.neut_cells)
p = q.cbc_neut_fraction
q['cbc_weighted_leukocyte_IFN15'] = (p*q.IFN15_per_captured_neut)/(p*q.IFN15_per_captured_neut+(1-p)*q.IFN15_per_other_captured_leuk)
q['paired_change'] = q.cbc_weighted_leukocyte_IFN15-q.neut_frac_leuk_IFN15
q[['patient','group','cbc_neut_fraction','neut_frac_leuk_cells','neut_frac_leuk_IFN15','IFN15_per_captured_neut','IFN15_per_other_captured_leuk','cbc_weighted_leukocyte_IFN15','paired_change']].to_csv(root/'Combes_CBC_weighted_leukocyte_sensitivity.tsv',sep='\t')
for group,d in [('all',q)]+list(q.groupby('group')):
    print(group,len(d),d[['neut_frac_leuk_IFN15','cbc_weighted_leukocyte_IFN15','paired_change']].median().round(5).to_dict(),
          'majority',int((d.neut_frac_leuk_IFN15>.5).sum()),int((d.cbc_weighted_leukocyte_IFN15>.5).sum()),
          'correlation',spearmanr(d.neut_frac_leuk_IFN15,d.cbc_weighted_leukocyte_IFN15).statistic)
