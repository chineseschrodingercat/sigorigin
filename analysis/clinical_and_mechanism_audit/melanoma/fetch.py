"""Fetch the two additional public Pozniak source files and validate their contents."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/clinical_and_mechanism_audit/melanoma"
TABLE_URL = "https://ars.els-cdn.com/content/image/1-s2.0-S0092867423013223-mmc1.xlsx"
IMMUNE_URL = "https://rdr.kuleuven.be/api/access/datafile/266111"
SIZE = 991078732
MD5 = "f22a97a5f70cd5f28113159bde5e37a9"
CHUNK = 8 * 1024 ** 2


def download_immune():
    path = OUT / "GC_all_immune_sharing.rds"
    if path.exists():
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "md5").hexdigest() == MD5
        return
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        stream.truncate(SIZE)

    def part(start):
        stop = min(SIZE, start + CHUNK) - 1
        for attempt in range(4):
            try:
                response = requests.get(IMMUNE_URL, params={"chunk": start},
                                        headers={"Range": f"bytes={start}-{stop}"}, timeout=90)
                response.raise_for_status()
                assert response.headers["Content-Range"] == f"bytes {start}-{stop}/{SIZE}"
                assert len(response.content) == stop - start + 1
                with temp.open("r+b") as stream:
                    stream.seek(start)
                    stream.write(response.content)
                return
            except (requests.RequestException, AssertionError, KeyError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(part, range(0, SIZE, CHUNK)))
    with temp.open("rb") as stream:
        assert hashlib.file_digest(stream, "md5").hexdigest() == MD5
    temp.replace(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    table = requests.get(TABLE_URL, timeout=40)
    table.raise_for_status()
    assert hashlib.sha256(table.content).hexdigest() == "ce8597674c02dc2e349e597b36fef69c7ae46a846556b9d69cee0654fd8b44bf"
    (OUT / "Pozniak_Table_S1.xlsx").write_bytes(table.content)
    download_immune()
