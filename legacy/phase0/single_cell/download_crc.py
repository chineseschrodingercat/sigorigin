"""Resume verified byte ranges and assemble the public Zenodo release."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Lock
import time

import requests

DIRECTORY=Path(__file__).resolve().parent/"data"
NAME="MUI_Innsbruck-adata.h5ad"
URL="https://zenodo.org/api/records/17878122/files/"+NAME+"/content"
SIZE=2204969840
MD5="4bbe1687d323c735512223df983269e5"
BLOCK=64*1024*1024
COOLDOWN=Lock()
WAIT_UNTIL=0.0


def wait_for_service():
    while True:
        with COOLDOWN:
            delay=WAIT_UNTIL-time.monotonic()
        if delay<=0:
            return
        time.sleep(min(delay,10))


def honor_retry(headers):
    global WAIT_UNTIL
    delay=max(float(headers.get("Retry-After","10")),
              float(headers.get("X-RateLimit-Reset","0"))-time.time(),2)
    with COOLDOWN:
        WAIT_UNTIL=max(WAIT_UNTIL,time.monotonic()+delay+2)
    print(f"Repository asked to retry in {delay:.0f} seconds.",flush=True)


def fetch(bounds):
    lo, hi=bounds
    out=DIRECTORY/"blocks"/f"{lo:012d}.block"
    size=hi-lo+1
    if out.is_file() and out.stat().st_size==size:
        return out
    temp=out.with_suffix(".part")
    for attempt in range(8):
        try:
            current=temp.stat().st_size if temp.is_file() else 0
            if current==size:
                temp.replace(out)
                return out
            if current>size:
                raise IOError(f"Oversized partial range {lo} to {hi}")
            start=lo+current
            content_range=f"bytes {start}-{hi}/{SIZE}"
            wait_for_service()
            with requests.get(URL,headers={"Range":f"bytes={start}-{hi}"},
                              timeout=(22,55),stream=True) as response:
                if response.status_code==429:
                    honor_retry(response.headers)
                    continue
                if response.status_code!=206 or response.headers.get("Content-Range")!=content_range:
                    raise IOError(f"Expected {content_range} and got HTTP {response.status_code}, {response.headers.get('Content-Range')}")
                with temp.open("ab") as target:
                    for chunk in response.iter_content(chunk_size=1024*1024):
                        target.write(chunk)
            if temp.stat().st_size!=size:
                raise IOError(f"Partial range {lo} to {hi}")
            temp.replace(out)
            return out
        except (OSError,requests.RequestException) as exc:
            print(f"Range {lo} to {hi}, attempt {attempt+1}: {exc}",flush=True)
            if attempt==7:
                raise
            time.sleep(2**attempt)
    raise IOError(f"Repository rate limit persisted at {lo}-{hi}")


def main():
    (DIRECTORY/"blocks").mkdir(parents=True,exist_ok=True)
    final=DIRECTORY/NAME
    md5=hashlib.md5()
    sha256=hashlib.sha256()
    if not final.exists():
        ranges=[(lo,min(lo+BLOCK,SIZE)-1) for lo in range(0,SIZE,BLOCK)]
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures=[executor.submit(fetch,bounds) for bounds in ranges]
            for completed,job in enumerate(as_completed(futures),start=1):
                job.result()
                if completed%8==0 or completed==len(ranges):
                    print(f"Completed {completed}/{len(ranges)} ranges",flush=True)
        assembly=final.with_suffix(".assembling")
        with assembly.open("wb") as target:
            for job in futures:
                with job.result().open("rb") as source:
                    while chunk:=source.read(4*1024*1024):
                        target.write(chunk)
                        md5.update(chunk)
                        sha256.update(chunk)
        if assembly.stat().st_size!=SIZE or md5.hexdigest()!=MD5:
            raise IOError("Assembled file failed the repository checksum")
        assembly.replace(final)
    else:
        with final.open("rb") as data:
            while chunk:=data.read(4*1024*1024):
                md5.update(chunk)
                sha256.update(chunk)
    if md5.hexdigest()!=MD5 or final.stat().st_size!=SIZE:
        raise IOError("Local file failed the repository checksum")
    (DIRECTORY/"source.json").write_text(json.dumps({"url":URL,"file":NAME,"bytes":SIZE,"md5":md5.hexdigest(),
        "sha256":sha256.hexdigest(),"verified_utc":datetime.now(timezone.utc).isoformat()},indent=2),encoding="utf-8")
    for block in (DIRECTORY/"blocks").glob("*.block"):
        block.unlink()
    print(f"Verified {SIZE} bytes and published MD5.",flush=True)


if __name__=="__main__":
    main()
