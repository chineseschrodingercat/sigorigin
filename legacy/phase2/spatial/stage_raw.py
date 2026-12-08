from pathlib import Path, PurePosixPath
import gzip
import json
import shutil
import tarfile

HERE=Path(__file__).resolve().parent
RAW=HERE/"data"
GENE_SET=HERE.parents[1]/"phase1/spatial/results/model_feature_lists.json"
features=json.loads(GENE_SET.read_text(encoding="utf8"))["features"]["CRC"]
(HERE/"sources/reference_features.txt").write_text("\n".join(features)+"\n",encoding="utf8")
proteins=sorted(RAW.glob("*_totalseq_raw_counts.rds"))
samples={p.name.removeprefix("GSE234933_").split("_totalseq")[0] for p in proteins}
assert len(samples)==11
dest=RAW/"gex_11";dest.mkdir(exist_ok=True)
got=set()
with tarfile.open(RAW/"GSE234933_MGH_HNSCC_gex_raw_counts.tar.gz","r|gz") as tar:
    for member in tar:
        if not member.isfile():continue
        name=PurePosixPath(member.name).name
        sample=name.removesuffix("_gex_raw_counts.rds")
        if sample not in samples:continue
        target=dest/name
        if not target.exists() or target.stat().st_size!=member.size:
            with target.open("wb") as fh:shutil.copyfileobj(tar.extractfile(member),fh)
        assert target.stat().st_size==member.size
        got.add(sample)
assert got==samples,got
print("11 matched raw file pairs",sorted(got))
