"""Verify the archived inputs and, optionally, fetch missing public files."""
import argparse
import csv
import hashlib
from pathlib import Path

import requests


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    with (root / "source_manifest.tsv").open(encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream, delimiter="\t"))
    for src in sources:
        path = root / src["file"]
        if not path.exists() and args.fetch_missing and not src["role"].startswith("locally bundled"):
            tmp = path.with_name(path.name + ".partial")
            with requests.get(src["official_source"], stream=True, timeout=(12, 180)) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for chunk in response.iter_content(1024 * 1024):
                        out.write(chunk)
            if digest(tmp) != src["sha256"]:
                raise ValueError(f"Downloaded copy differs from the frozen file: {path.name}")
            tmp.replace(path)
        if not path.exists() or path.stat().st_size != int(src["size_bytes"]) or digest(path) != src["sha256"]:
            raise ValueError(f"Missing or modified input: {path.name}")
    print(f"Verified file sizes and SHA-256 for {len(sources)} inputs.")


if __name__ == "__main__":
    main()
