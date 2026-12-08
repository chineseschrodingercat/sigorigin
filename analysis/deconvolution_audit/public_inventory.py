"""Read public vendor/study metadata; do not submit jobs or read authentication material."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json

import requests

BASE = "https://api.github.com/repos/ShakedLab/Ly6E_Biomarker"
TITLE = "Interferon-stimulated neutrophils as a predictor of immunotherapy response"
OUTPUT = Path(__file__).resolve().parents[2] / "data/deconvolution_audit/public_inventory.json"
URLS = {
    "author_repository": (BASE, {}),
    "author_tree": (BASE + "/git/trees/main", {"recursive":1}),
    "releases": (BASE + "/releases", {}),
    "branches": (BASE + "/branches", {}),
    "tags": (BASE + "/tags", {}),
    "forks": (BASE + "/forks", {}),
    "issues": (BASE + "/issues", {"state":"all"}),
    "zenodo_title": ("https://zenodo.org/api/records", {"q":f'metadata.title:"{TITLE}"', "size":25}),
    "zenodo_signature": ("https://zenodo.org/api/records", {"q":'"NeutIFN-15"', "size":25}),
    "datacite_title": ("https://api.datacite.org/dois", {"query":f'titles.title:"{TITLE}"', "page[size]":100}),
    "datacite_signature": ("https://api.datacite.org/dois", {"query":'"NeutIFN-15"', "page[size]":100}),
    "stanford_token_page": ("https://cibersortx.stanford.edu/getoken.php", {}),
}


def inspect(item):
    label,(url,params) = item
    try:
        res = requests.get(url,params=params,timeout=25)
        record = {"query_url":res.request.url,"status":res.status_code,"final_url":res.url}
        if not res.ok:
            return label,record
        if label == "stanford_token_page":
            record["requires_sign_in_text"] = any(s in res.text.lower() for s in ["log in","login","loggin","sign in"])
            return label,record
        body = res.json()
        if label == "author_tree":
            record.update(tree_sha=body["sha"],truncated=body["truncated"],paths=[t["path"] for t in body["tree"]])
        elif label == "author_repository":
            record.update(default_branch=body["default_branch"],pushed_at=body["pushed_at"])
        elif label.startswith("zenodo"):
            record.update(total=body["hits"]["total"],titles=[h["metadata"]["title"] for h in body["hits"]["hits"]])
        elif label.startswith("datacite"):
            record.update(total=body["meta"]["total"],dois=[r["id"] for r in body["data"]],
                          titles=[r["attributes"]["titles"][0]["title"] for r in body["data"]])
        else:
            record["entries"] = [row.get("name",row.get("title",row.get("full_name"))) for row in body]
    except (requests.RequestException,KeyError,ValueError) as err:
        record = {"query_url":url,"parameters":params,"error":str(err)}
    return label,record


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        inventory = dict(pool.map(inspect,URLS.items()))
    inventory["retrieved_utc"] = datetime.now(timezone.utc).isoformat()
    OUTPUT.write_text(json.dumps(inventory,indent=2,ensure_ascii=False),encoding="utf8")
    for label,record in inventory.items():
        if isinstance(record,dict):
            print(label,record.get("status"),record.get("total"),str(record.get("entries",""))[:100])
