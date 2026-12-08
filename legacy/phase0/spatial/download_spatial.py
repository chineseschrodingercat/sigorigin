"""Download the raw count matrices and cell metadata for the two frozen panels."""
import csv
import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode

import requests

HERE = Path(__file__).resolve().parent
PREV = HERE.parents[1] / "lanes" / "metastasis"
RAW = HERE / "raw"
BASE = "https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/208/S-BIAD2208/Files/"


def geo(sid, name):
    return "https://www.ncbi.nlm.nih.gov/geo/download/?" + urlencode(
        {"acc": sid, "format": "file", "file": name}
    )


def make_tasks():
    tasks = []
    for f in json.loads((PREV / "Marteau_xenium_files.json").read_bytes()):
        key = f["path"]
        end = key.rsplit("/", 1)[-1]
        if "/run2_crc_f_c/" in key and end == "cell_feature_matrix.h5":
            # The FTP entry is an empty directory. Use the original equivalent MEX triplet.
            continue
        fallback_mex = "/run2_crc_f_c/cell_feature_matrix/" in key and end in {
            "features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"
        }
        if fallback_mex or end in {"cell_feature_matrix.h5", "cells.parquet", "xenium_explorer_annotations.csv"}:
            dest = RAW / "CRC" / Path(key).relative_to("xenium")
            tasks.append((BASE + key, dest, int(f["size"])))
    with gzip.open(PREV / "GSE311609_spatial_metadata.txt.gz", "rt", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle, delimiter="\t") if row]
    titles = next(row for row in rows if row[0] == "!Sample_title")
    gsms = next(row for row in rows if row[0] == "!Sample_geo_accession")
    for row in rows:
        if not row[0].startswith("!Sample_supplementary"):
            continue
        for j, url in enumerate(row[1:], 1):
            if "NSCLC" not in titles[j] or "5K" not in titles[j]:
                continue
            nm = url.split("/")[-1]
            if not nm.endswith(("cell_feature_matrix.h5", "_cells.parquet.gz")):
                continue
            patient = titles[j].split("(")[1].split(")")[0]
            tasks.append((geo(gsms[j], nm), RAW / "NSCLC" / patient / nm, None))
    tasks.append(("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE311nnn/GSE311609/suppl/GSE311609_README.txt",
                  RAW / "NSCLC" / "GSE311609_README.txt", None))
    return tasks


def fetch(item):
    url, dest, expected = item
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    complete = dest.exists() and dest.stat().st_size > 0
    if complete and expected is not None:
        complete = dest.stat().st_size == expected
    if not complete:
        for attempt in range(5):
            current = part.stat().st_size if part.exists() and dest.suffix != ".txt" else 0
            headers = {"Range": "bytes=" + str(current) + "-"} if current else {}
            try:
                with requests.get(url, stream=True, timeout=(15, 65), headers=headers) as resp:
                    resp.raise_for_status()
                    resume = current > 0 and resp.status_code == 206
                    if resp.status_code == 206:
                        cr = resp.headers.get("Content-Range", "")
                        if not cr.startswith("bytes " + str(current) + "-"):
                            raise ValueError("Unexpected partial response " + cr)
                        server_size = int(cr.split("/")[-1])
                    else:
                        server_size = (0 if resp.headers.get("Content-Encoding") or dest.suffix == ".txt"
                                       else int(resp.headers.get("Content-Length", "0")))
                    size = expected or server_size
                    with part.open("ab" if resume else "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1048576):
                            if chunk:
                                fh.write(chunk)
                    if size and part.stat().st_size != size:
                        raise ValueError(f"Received {part.stat().st_size} bytes vs {size}")
                    os.replace(part, dest)
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 ** attempt)
    with dest.open("rb") as handle:
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return [str(dest.relative_to(HERE)), dest.stat().st_size, sha, url]


def main():
    tasks = make_tasks()
    print("Downloading", len(tasks), "files", flush=True)
    manifest = []
    errors = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(fetch, t): t for t in tasks}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as err:
                errors.append([futures[future][0],str(err)])
                print("FAILED",errors[-1],flush=True)
                continue
            manifest.append(row)
            print(f"{len(manifest)}/{len(tasks)} {row[0]} {row[1]}", flush=True)
            with (HERE / "downloads.tsv").open("w", encoding="utf-8", newline="") as file:
                w = csv.writer(file, delimiter="\t")
                w.writerow(["local_path","bytes","sha256","url"])
                w.writerows(sorted(manifest))
    if errors:
        raise RuntimeError(str(errors))


if __name__ == "__main__":
    main()
