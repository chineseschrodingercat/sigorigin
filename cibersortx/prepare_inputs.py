"""Prepare the fixed clinical inputs locally from the original cohort tables or input archive."""
import argparse
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd
from cohort import FILES, HOME, verify_input_digest

MIXTURE, LABELS, CROSSWALK = FILES


def build(directory, legacy):
    raw = pd.read_table(legacy / "phase7/inputs/IMvigor_package_counts.tsv.gz")
    key = pd.read_table(legacy / "phase7/results/IMvigor_348_specimen_crosswalk.tsv", dtype={"patient":str})
    observations = key[key.source_response.isin(["CR","PR","SD","PD"])]
    assert len(key) == 348 and len(observations) == observations.patient.nunique() == 298
    assert observations.portal_response.equals(observations.source_response)
    normalized = raw[key["sample"]].div(raw.length, axis=0)
    tpm = normalized.div(normalized.sum(), axis=1).mul(1e6).groupby(raw.symbol, sort=False).sum()
    ids = observations["sample"]
    tpm[ids].rename_axis("gene").to_csv(directory/MIXTURE, sep="\t", float_format="%.8g",
                                        compression={"method":"gzip","mtime":0}, lineterminator="\r\n")
    outcome = observations.source_response.isin(["CR","PR"]).astype(int).to_numpy()
    assignments = {"sample":ids, "observed":outcome}
    generator = np.random.default_rng(20261124)
    for i in range(1,200):
        assignments[f"permutation_{i:03d}"] = generator.permutation(outcome)
    pd.DataFrame(assignments).to_csv(directory/LABELS, sep="\t", index=False, lineterminator="\r\n")
    key.to_csv(directory/CROSSWALK, sep="\t", index=False, lineterminator="\r\n")


def main(args):
    out = HOME / "data"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        if args.archive:
            with zipfile.ZipFile(args.archive) as bundle:
                for name in FILES:
                    with bundle.open(name) as src, (tmp/name).open("wb") as dest:
                        shutil.copyfileobj(src,dest)
        else:
            build(tmp,args.legacy_root.resolve())
        for name in FILES:
            verify_input_digest(tmp/name)
            if (out/name).exists():
                verify_input_digest(out/name)
        for name in FILES:
            if not (out/name).exists():
                (tmp/name).replace(out/name)
    print("Three frozen inputs verified and staged for the workflow.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="The article's CIBERSORTx inputs archive with the three frozen files")
    source.add_argument("--legacy-root", type=Path, help="Prepared legacy directory containing IMvigor extracted count and clinical tables")
    main(parser.parse_args())
