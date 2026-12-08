"""Retrieve the two clinical objects from Zhang et al.'s published ZIP by byte range."""
import concurrent.futures
from pathlib import Path
import re
import struct
import time
import zlib
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/clinical_reanalysis/raw"
URL = "https://ndownloader.figshare.com/files/34067072"

def fetch_part(bounds):
    start, end = bounds
    for attempt in range(4):
        try:
            r = requests.get(URL, params={"slice": f"{start}_{end}"}, headers={"Range": f"bytes={start}-{end}"}, timeout=90)
            r.raise_for_status()
            assert r.status_code == 206 and len(r.content) == end-start+1
            assert r.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
            return r.content
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise
            time.sleep(1+attempt)

def member(name, offset, compressed):
    header = fetch_part((offset, offset+255))
    assert header.startswith(b"PK\x03\x04")
    method = struct.unpack_from("<H", header, 8)[0]
    crc = struct.unpack_from("<I", header, 14)[0]
    namelen, extra = struct.unpack_from("<HH", header,26)
    assert header[30:30+namelen].decode() == name
    start = offset+30+namelen+extra
    size = 2**21
    ranges = [(i,min(i+size-1,start+compressed-1)) for i in range(start,start+compressed,size)]
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        data = b"".join(pool.map(fetch_part, ranges))
    raw=zlib.decompress(data,-15) if method == 8 else data
    assert (zlib.crc32(raw)&0xFFFFFFFF) == crc
    dest=OUT/Path(name).name
    dest.write_bytes(raw)
    print(dest.name,len(raw),flush=True)

if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    member("GM/data/ios/ls_meta.Rdata",324999652,11907)
    member("GM/data/ios/ios.Rdata",181925611,143073990)
