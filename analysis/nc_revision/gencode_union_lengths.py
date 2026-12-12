"""Recreate the gene-symbol union-exon lengths used for the GENCODE v22 TPM analysis."""
from pathlib import Path
import argparse,gzip
import pandas as pd
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('gencode_v22_gtf_gz',type=Path)
p.add_argument('output_tsv',type=Path)
args=p.parse_args()
gtf_gz=args.gencode_v22_gtf_gz
len_tsv=args.output_tsv
exons_by_gene = {}
with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if not line or line[0] == "#":
            continue
        parts = line.split("\t")
        if len(parts) < 9 or parts[2] != "exon":
            continue
        s, e = int(parts[3]), int(parts[4])
        attr = parts[8]
        pos = attr.find('gene_name "')
        if pos < 0:
            continue
        pos += 11
        end_q = attr.find('"', pos)
        gname = attr[pos:end_q]
        exons_by_gene.setdefault(gname, []).append((s, e))

rows_l = []
for gname, ivs in exons_by_gene.items():
    ivs.sort()
    tot = 0
    cs, ce = ivs[0]
    for s, e in ivs[1:]:
        if s <= ce + 1:
            if e > ce:
                ce = e
        else:
            tot += (ce - cs + 1)
            cs, ce = s, e
    tot += (ce - cs + 1)
    rows_l.append((gname, tot))
pd.DataFrame(rows_l, columns=["gene", "union_exon_bp"]).to_csv(len_tsv, sep="\t", index=False)
