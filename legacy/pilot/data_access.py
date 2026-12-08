"""Download only the human annotation and published input matrices used in the pilot."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE127nnn/GSE127465/suppl/"
FILES = ["GSE127465_gene_names_human_41861.tsv.gz", "GSE127465_human_cell_metadata_54773x25.tsv.gz",
         "GSE127465_RAW.tar", "GSE127465_load_human_data_align_with_unfiltered.html.gz"]

def get(url):
    out = ROOT / "sources" / Path(urlparse(url).path).name
    out.parent.mkdir(exist_ok=True)
    if not out.is_file():
        with requests.Session() as sess:
            retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
            sess.mount("https://", HTTPAdapter(max_retries=retry))
            with sess.get(url, stream=True, timeout=(15, 95)) as res:
                res.raise_for_status()
                with out.with_suffix(out.suffix+".part").open("wb") as stream:
                    for chunk in res.iter_content(chunk_size=1024*1024):
                        stream.write(chunk)
                announced = res.headers.get("Content-Length")
                partial = out.with_suffix(out.suffix+".part")
                if announced and not res.headers.get("content-encoding") and partial.stat().st_size != int(announced):
                    raise IOError("Incomplete download: "+url)
                partial.replace(out)
    with out.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    print(out.name, out.stat().st_size,flush=True)
    return dict(file=out.name, bytes=out.stat().st_size, sha256=digest, url=url)

if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(get,[BASE+name for name in FILES]))
    (ROOT/"access_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
