"""Match each primary CRC biopsy's tumor MHC-II IHC to its own organoid's IFN response."""
from pathlib import Path
from zipfile import ZipFile

from bs4 import BeautifulSoup
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    xml = BeautifulSoup((ROOT/'PMC10411481.1.xml').read_bytes(), 'xml')
    table = xml.select_one('table-wrap table')
    rows = [[x.get_text(' ', strip=True) for x in tr.find_all(['td','th'], recursive=False)] for tr in table.find_all('tr')]
    fields = {r[0]: r[1:] for r in rows[1:]}
    models = fields['Organoid line']
    assert len(models) == len(set(models)) == 15
    flow = pd.to_numeric(fields['24 hour flow class II (% cells)'])
    # The XML header leaves one cell blank. Apply the published 24-hour flow categories to Table 1's values.
    cats = pd.cut(flow, [-float('inf'),10,50,float('inf')],labels=['Negative','Weak','Strong'],right=False)
    assert list(pd.Series(cats).value_counts().reindex(['Negative','Weak','Strong'])) == [3,4,8]
    d = pd.DataFrame({'organoid':models, 'published_class':cats,
        'tumor_IHC_MHCII_pct':pd.to_numeric(fields['Class II primary IHC (%)']),
        'organoid_24h_IFNg_flow_MHCII_pct':flow,
        'MMR':fields['MMR'], 'CMS':fields['CMS']})
    # Named genotype assignments are taken from the publication's WGS results paragraph.
    d['author_reported_deleterious_JAK1'] = d.organoid.isin(['376','557','964'])
    with ZipFile(ROOT/'crc-23-0091-s02.docx') as zz:
        supplement = BeautifulSoup(zz.read('word/document.xml'), 'xml')
    qp = [[cell.get_text(' ',strip=True) for cell in row.find_all('w:tc')] for row in supplement.find_all('w:tr')]
    q = pd.DataFrame(qp[1:], columns=['organoid','CIITA_fold','CIITA_mean_Ct_IFNg','CIITA_mean_Ct_control'])
    for col in q.columns[1:]: q[col] = pd.to_numeric(q[col])
    d = d.merge(q, on='organoid', how='left', validate='one_to_one')
    d.to_csv(ROOT/'crc_tissue_and_organoid_phenotypes.tsv',sep='\t',index=False)
    summary = d.groupby('author_reported_deleterious_JAK1').agg(models=('organoid','size'), n_CIITA=('CIITA_fold','count'), median_CIITA_fold=('CIITA_fold','median'), min_CIITA_fold=('CIITA_fold','min'), max_CIITA_fold=('CIITA_fold','max'), median_MHCII_flow=('organoid_24h_IFNg_flow_MHCII_pct','median'), min_MHCII_flow=('organoid_24h_IFNg_flow_MHCII_pct','min'), max_MHCII_flow=('organoid_24h_IFNg_flow_MHCII_pct','max'))
    summary.to_csv(ROOT/'crc_jak1_phenotype_summary.tsv',sep='\t')
    print(summary.round(2).to_string())
    print(d.loc[d.tumor_IHC_MHCII_pct.eq(0),['organoid','published_class','author_reported_deleterious_JAK1','organoid_24h_IFNg_flow_MHCII_pct']].to_string(index=False))


if __name__ == '__main__':
    main()
