"""Link published CRC organoid labels to PRIDE's global proteome using non-panel proteins."""
import re
import numpy as np
import pandas as pd

from paired_rna import ROOT, PANELS


def protein_data():
    source = pd.read_excel(ROOT / 'AN02B_TMT8plex_All28_Proteins.xlsx')
    source = source.loc[source['Protein FDR Confidence'].eq('High') & source.Contaminant.isna() & source['# Unique Peptides'].ge(1)].copy()
    ratio_cols = {c: re.search(r'\(([^()]+)_IFNg\)', c).group(1) for c in source if c.startswith('Abundance Ratio:')}
    src = source.set_index('Gene Symbol')[list(ratio_cols)].rename(columns=ratio_cols).apply(pd.to_numeric, errors='coerce')
    full = np.log2(src.where(src > 0)).groupby(level=0).median()
    published = {}
    for i, model in enumerate(['CRC01', 'CRC04', 'CRC05'], start=1):
        sheet = pd.read_excel(ROOT / f'crc-23-0121-s0{i}.xlsx', usecols=['Gene.names', 'Proteomics_FC'])
        # Repeated peptide rows carry identical precursor-gene data and cannot count as independent proteins.
        unique = sheet.dropna().drop_duplicates().groupby('Gene.names').Proteomics_FC.median()
        published[model] = np.log2(unique.where(unique > 0)).rename(model)
    return full, pd.DataFrame(published)


def main():
    full, published = protein_data()
    excluded = set().union(*PANELS.values())
    matches = []
    for name in published.columns:
        for channel in full.columns:
            pair = pd.concat([published[name], full[channel]], axis=1).drop(index=excluded, errors='ignore').dropna()
            residual = pair[name] - pair[channel]
            matches.append({'published_model': name, 'PRIDE_channel': channel, 'background_genes': len(pair), 'spearman_rho': pair[name].corr(pair[channel], method='spearman'), 'median_abs_log2_difference': residual.abs().median()})
    corr = pd.DataFrame(matches).sort_values(['published_model','spearman_rho'], ascending=[True,False])
    corr.to_csv(ROOT / 'protein_channel_identity.tsv', sep='\t', index=False)
    picked = {}
    for name, rows in corr.groupby('published_model'):
        best, runner = rows.iloc[0], rows.iloc[1]
        if best.background_genes >= 250 and best.spearman_rho > 0.95 and best.spearman_rho - runner.spearman_rho > 0.10:
            picked[name] = best.PRIDE_channel
    assert len(set(picked.values())) == len(picked)
    tables = {'published peptide-associated subset': published}
    if picked:
        tables['global protein quantification'] = pd.DataFrame({k: full[v] for k,v in picked.items()})
    changes = []
    summary = []
    for source, wide in tables.items():
        target = wide.reindex(PANELS['NeutIFN15'])
        common = target.dropna()
        for model in wide:
            for gene, v in target[model].items():
                changes.append({'source': source, 'model': model, 'gene': gene, 'protein_log2FC': v})
            for mode, rows in [('common across linked models', common), ('available in this model', target[[model]].dropna())]:
                values = rows[model].dropna()
                summary.append({'source':source, 'model':model, 'coverage_rule':mode, 'n_proteins':len(values), 'n_up':int((values>0).sum()), 'mean_log2FC':values.mean(), 'median_log2FC':values.median(), 'missing':','.join(sorted(set(target.index)-set(values.index)))})
    out = pd.DataFrame(summary)
    out.to_csv(ROOT / 'crc_protein_paired.tsv', sep='\t', index=False)
    genes = pd.DataFrame(changes)
    genes.to_csv(ROOT / 'crc_protein_per_gene.tsv', sep='\t', index=False)
    rna = pd.read_csv(ROOT / 'rna_per_gene.tsv', sep='\t')
    rna = rna.loc[rna.study.eq('Colorectal 2019'), ['model','gene','change']]
    linked = genes.loc[genes.source.eq('global protein quantification')].dropna().merge(rna, on=['model','gene'], validate='one_to_one')
    linked = linked.rename(columns={'change':'RNA_delta_log2_1plus_author_normalized'})
    linked.to_csv(ROOT / 'crc_matched_rna_protein.tsv', sep='\t',index=False)
    agreement = linked.groupby('model').apply(lambda group: group['RNA_delta_log2_1plus_author_normalized'].corr(group.protein_log2FC, method='spearman'), include_groups=False)
    agreement.rename('spearman_rho_across_paired_genes').to_csv(ROOT / 'crc_gene_level_rna_protein_correlation.tsv',sep='\t')
    print(corr.round(4).to_string(index=False))
    print(out.drop(columns='missing').round(3).to_string(index=False))


if __name__ == '__main__':
    main()
