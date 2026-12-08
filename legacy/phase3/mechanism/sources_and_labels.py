"""Record verified source files, sample counts, and public access paths."""
import hashlib
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
PMC = 'https://pmc-oa-opendata.s3.amazonaws.com/'
GEO = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='
LOFT = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE233nnn/GSE233468/suppl/GSE233468_hs.gene.'


def main():
    inp = []
    def add(file, url, role):
        p = ROOT / file
        with p.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        inp.append({'file':file,'bytes':p.stat().st_size,'sha256':digest,'source':url,'role':role})

    for doi in ['PMC10411481','PMC10655636','PMC10863487','PMC6463631','PMC6859637']:
        fname = doi + '.1.xml'
        add(fname, PMC + doi + '.1/' + fname, 'Primary article XML, includes original methods and tables')
    for i in range(1,4):
        file = f'crc-23-0121-s0{i}.xlsx'
        add(file, PMC + 'PMC10655636.1/' + file, 'Named organoid paired peptide-associated source table; verified against Figshare MD5')
    add('2019_CRC_organoid_supplement.zip', PMC + 'PMC6859637.1/40425_2019_769_MOESM1_ESM.zip', 'Supplementary Table 4 inside original archive; unscreened gene expression in four matched organoids')
    add('crc-23-0091-s02.docx', PMC + 'PMC10411481.1/crc-23-0091-s02.docx', 'Original CIITA qPCR fold change and Ct by patient organoid')
    for typ in ['count','TPM']:
        add('lung_' + typ.lower() + '.tsv.gz', LOFT+typ+'.annotated.tsv.gz','Human GSE233468, author gene-level full count or TPM matrix')
    add('lung_gsm.soft', GEO+'GSE233468&targ=gsm&form=text&view=full','GSE233468 sample annotations, labels, identifiers, treatment, organism')
    add('pride_PXD031634_files.json','https://www.ebi.ac.uk/pride/ws/archive/v3/projects/PXD031634/files?size=100','PRIDE project file metadata')
    f = 'AN02B_TMT8plex_All28_Proteins.xlsx'
    add(f,'https://ftp.pride.ebi.ac.uk/pride/data/archive/2023/09/PXD031634/'+f,'PRIDE unfiltered-by-HLA-peptidome protein-level paired quantitative exports')
    for kind, filename in [('self','rectal_316027_series.soft'),('gsm','rectal_316027_gsm.soft')]:
        add(filename,GEO+'GSE316027&targ='+kind+'&form=text&view=full','Eligibility screening only; no outcome analysis')
    add('frozen_gene_sets.tsv','../../phase2/epithelial/frozen_gene_sets.tsv','Exact previous project frozen panels; unmodified copy')
    pd.DataFrame(inp).to_csv(ROOT/'source_manifest.tsv',sep='\t',index=False)

    meta = (ROOT/'rectal_316027_gsm.soft').read_text(encoding='utf8')
    entries=[]
    for b in meta.split('^SAMPLE = ')[1:]:
        ls=b.splitlines()
        title=next(x.split(' = ',1)[1] for x in ls if x.startswith('!Sample_title'))
        donor,time=re.search(r'Donor\s*(\d+).*\b(T[123])',title).groups()
        entries.append({'GSM':ls[0],'donor':donor,'time':time,'title':title})
    pd.DataFrame(entries).to_csv(ROOT/'rectal_316027_sample_audit.tsv',sep='\t',index=False)


if __name__ == '__main__':
    main()
