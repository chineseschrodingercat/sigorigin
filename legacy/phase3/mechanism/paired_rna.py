"""Donor-specific paired IFN response in colorectal and lung tumor organoids."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PANELS = pd.read_csv(ROOT / 'frozen_gene_sets.tsv', sep='\t').groupby('panel', sort=False).symbol.apply(list).to_dict()
PREVIOUS = {'FAM46A': 'TENT5A', 'WARS': 'WARS1', 'FTSJD2': 'CMTR1'}


def by_symbol(frame):
    for old, new in PREVIOUS.items():
        if old in frame.index and new not in frame.index:
            frame = frame.rename(index={old: new})
    return frame.groupby(level=0, sort=False).sum(min_count=1)


def score(study, expression, identities, scale):
    output = []
    effects = []
    genes = []
    for name, wanted in PANELS.items():
        seen = [g for g in wanted if g in expression.index]
        if name in ('NeutIFN15', 'Alpha88'):
            assert len(seen) == len(wanted), (study, name, set(wanted) - set(seen))
        log = np.log2(1 + expression.loc[seen])
        for model, columns in identities.items():
            for condition, col in columns.items():
                output.append({'study': study, 'model': model, 'condition': condition, 'panel': name, 'coverage': len(seen), 'score': log[col].mean(), 'scale': scale})
            base = columns['control']
            stim = columns['IFNg']
            delta = log[stim] - log[base]
            effects.append({'study': study, 'model': model, 'panel': name, 'baseline': log[base].mean(), 'stimulated': log[stim].mean(), 'change': delta.mean(), 'n_positive': int((delta > 0).sum()), 'n_genes': len(delta), 'scale': scale})
            if name == 'NeutIFN15':
                genes.extend({'study': study, 'model': model, 'gene': g, 'change': d, 'scale': scale} for g, d in delta.items())
    return pd.DataFrame(output), pd.DataFrame(effects), pd.DataFrame(genes)


def colorectal():
    with ZipFile(ROOT / '2019_CRC_organoid_supplement.zip') as archive:
        d = pd.read_excel(BytesIO(archive.read('Supplementary Table 4.xlsx')))
    models = [col.split('_')[0] for col in d if col.endswith('_UT')]
    assert set(models) == {'CRC01', 'CRC04', 'CRC05', 'CRC08'}
    labels = {m: {'control': m + '_UT', 'IFNg': m + '_IFNg'} for m in models}
    cols = [c for lookup in labels.values() for c in lookup.values()]
    d = by_symbol(d.set_index('hgnc_symbol')[cols])
    return score('Colorectal 2019', d, labels, 'author BlueBee normalized expression')


def lung(filename, scale):
    source = (ROOT / 'lung_gsm.soft').read_text(encoding='utf-8')
    ids = {}
    mapping = []
    conditions = {'Vehicle': 'control', 'IFNy': 'IFNg', 'GSK126': 'GSK', 'EPZ6438': 'EPZ', 'IFNy + GSK126': 'GSK+IFNg', 'IFNy + EPZ6438': 'EPZ+IFNg'}
    for block in source.split('^SAMPLE = ')[1:]:
        ls = block.splitlines()
        field = lambda label: [a.split(' = ', 1)[1] for a in ls if a.startswith('!Sample_' + label + ' = ')]
        title, = field('title')
        if not title.startswith('UK') or 'ChIP' in title:
            continue
        fields = dict(v.split(': ', 1) for v in field('characteristics_ch1'))
        assert fields['cell type'] == 'malignant epithelial' and field('library_strategy') == ['RNA-Seq']
        model = fields['cell line']
        short = field('description')[-1]
        condition = conditions[fields['treatment']]
        prefix = model.removeprefix('UK').lstrip('0')
        assert short.lower().startswith(prefix)
        suffix = {'control': 'V', 'IFNg': 'i', 'GSK': 'G', 'EPZ': 'E', 'GSK+IFNg': 'Gi', 'EPZ+IFNg': 'Ei'}[condition]
        accession_suffix = short[len(prefix):].lower().replace('gsk', 'g').replace('epz', 'e')
        assert accession_suffix == suffix.lower()
        expr_col = prefix + '_' + suffix
        ids.setdefault(model, {})[condition] = expr_col
        mapping.append([ls[0], title, model, condition, expr_col])
    assert sorted(map(len, ids.values())) == [6, 6]
    pd.DataFrame(mapping, columns=['GSM','title','patient_model','condition','matrix_column']).to_csv(ROOT / 'lung_sample_map.tsv',sep='\t', index=False)
    cols = [c for d in ids.values() for c in d.values()]
    frame = pd.read_csv(ROOT / filename, sep='\t', keep_default_na=False)
    assert frame.gene_id.is_unique
    values = frame[cols].apply(pd.to_numeric)
    if scale == 'CPM':
        values = values.div(values.sum(axis=0), axis=1) * 1e6
    values.index = frame.hgnc_symbol
    return score('Lung squamous GSE233468', by_symbol(values), ids, scale)


def main():
    sets = [colorectal(), lung('lung_count.tsv.gz', 'CPM'), lung('lung_tpm.tsv.gz', 'TPM')]
    samples, effects, genes = [pd.concat([x[i] for x in sets], ignore_index=True) for i in range(3)]
    for table, name in [(samples,'rna_sample_scores'), (effects,'rna_paired_effects'), (genes,'rna_per_gene')]:
        table.to_csv(ROOT / (name + '.tsv'), sep='\t', index=False)
    d = samples.loc[samples.study.eq('Lung squamous GSE233468')].pivot(index=['model','panel','scale'], columns='condition', values='score')
    for drug in ['EPZ', 'GSK']:
        d[drug + '_interaction'] = (d[drug + '+IFNg'] - d[drug]) - (d['IFNg'] - d['control'])
    d.to_csv(ROOT / 'lung_drug_contrasts.tsv', sep='\t')
    print(effects[effects.panel.isin(['NeutIFN15','Alpha88'])].round(3).to_string(index=False))
    print(d.loc[d.index.get_level_values('panel') == 'NeutIFN15', ['EPZ_interaction','GSK_interaction']].round(3))


if __name__ == '__main__':
    main()
