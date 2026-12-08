from pathlib import Path
import pandas as pd
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.formatting.rule import ColorScaleRule
h=Path(__file__).resolve().parents[1];out=h/'results'
summary=pd.read_csv(out/'lineage_resource_summary.tsv',sep='\t')
p=summary[summary.tissue.eq('tumor')].pivot(index=['signature','annotated_parent','listed','available'],columns='cohort',values=['source_leads','patients','median_score_share','median_molecular_share','median_equal_gene_share'])
p.columns=[' '.join(x) for x in p.columns];p=p.reset_index()
tables=[('Tumor overview',p),('Cohort summaries',summary),('Patient contributions',pd.read_csv(out/'lineage_resource_patients.tsv',sep='\t')),('Marker membership',pd.read_csv(out/'lineage_resource_membership.tsv',sep='\t')),('IFN gene screen',pd.read_csv(out/'IFN_source_gene_summary.tsv',sep='\t')),('15 gene partition',pd.read_csv(out/'NeutIFN15_partition.tsv',sep='\t'))]
w=Workbook();ws=w.active;ws.title='Read me';ws.column_dimensions['A'].width=30;ws.column_dimensions['B'].width=92
info=[('NeutIFN-15 source resource','Cellular contributions to marker signatures in matched human blood and tumors.'),('Start here','Tumor overview reports the observed contribution of the annotated parent lineage in each cohort. Patient contributions has one row per patient, compartment, signature and coarse lineage.'),('Cohorts','Eleven CRC and five NSCLC paired blood and tumor samples. The cohorts are reported separately.'),('Score share','Fraction of a within-sample rank-score increase assigned to a lineage by averaging its marginal contribution over all seven lineage orders. Each patient is an independent observation.'),('Molecule share','Fraction of captured target transcripts supplied by each lineage. Equal-gene share averages fractions over detected genes. Absent transcripts are recorded through the coverage columns.'),('Parent assignment','Fibroblasts map to broad stroma, monocyte/macrophage states to other myeloid cells. The seven-class measurement combines the named subset with other members of its broad parent.'),('Marker sets','All eight fibroblast and nine monocyte/macrophage carcinoma state marker lists from the EcoTyper author repository. Two neutrophil panels provide comparators. This is an audit of marker transcripts; the NMF abundance algorithm was not applied.'),('Clinical scope','The 216-gene IFN screen used lineage RNA only. The nine CRC-selected genes did not retain the specified tumor-neutrophil criteria in NSCLC. The workbook is a source reference, not a calibrated tumor neutrophil-state predictor.'),('EcoTyper source','https://github.com/digitalcytometry/ecotyper'),('Data access','Zenodo record 17878122 and GEO GSE127465. Membership and shared-universe coverage for every marker appear in Marker membership.')]
for row in info:ws.append(row)
for row in ws:row[0].font=Font(name='Arial',bold=True,color='173E42');row[1].alignment=Alignment(wrap_text=True,vertical='center');ws.row_dimensions[row[0].row].height=43
for i,(name,df) in enumerate(tables):
 s=w.create_sheet(name);s.append(list(df.columns))
 for row in df.itertuples(index=False,name=None):s.append([None if pd.isna(v) else v for v in row])
 s.freeze_panes='C2';s.sheet_view.showGridLines=False;s.row_dimensions[1].height=43
 for k,col in enumerate(df.columns,1):
  letter=get_column_letter(k);s.column_dimensions[letter].width=min(32,max(13,len(col)+2,len(str(df.iloc[0,k-1]))+1))
  cell=s.cell(1,k);cell.fill=PatternFill('solid',fgColor='24565B');cell.font=Font(name='Arial',bold=True,color='FFFFFF');cell.alignment=Alignment(wrap_text=True,vertical='center')
  if 'share' in col and 'shared' not in col or col in ['Neutrophil','epithelial','myeloid_total','myeloid','stroma','T_NK','B','other','detected']:
   for c in s[letter][1:]:c.number_format='0.0%'
   if name=='Tumor overview':s.conditional_formatting.add(f'{letter}2:{letter}{s.max_row}',ColorScaleRule(start_type='num',start_value=0,start_color='FFFFFF',end_type='num',end_value=1,end_color='65ADA5'))
 s.auto_filter.ref=s.dimensions
target=h/'Signature_source_resource.xlsx';w.save(target)
check=load_workbook(target,read_only=True);assert len(check.sheetnames)==7 and check['Tumor overview'].max_row==20
print(check.sheetnames)
