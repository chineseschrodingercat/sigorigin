"""Record survey coverage for datasets beyond the established paired cohorts."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import requests

HERE = Path(__file__).resolve().parent
DAY = "2026-11-22"
EP = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
GEO = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SOLID = '(TITLE_ABS:cancer OR TITLE_ABS:carcinoma OR TITLE_ABS:melanoma OR TITLE_ABS:tumor OR TITLE_ABS:tumour)'
CELL = '(TITLE_ABS:"single-cell" OR TITLE_ABS:"single cell")'
PAIRS = '("paired blood" OR "matched blood" OR "matched peripheral blood" OR "paired peripheral blood" OR "matched tumor and blood" OR "blood and tumor from the same")'
GRAN = "(TITLE_ABS:neutrophil* OR TITLE_ABS:granulocyte*)"

EUROPE = {
    "rhapsody": f'"BD Rhapsody" AND {SOLID} AND {CELL} AND (TITLE_ABS:blood OR TITLE_ABS:circulating OR {PAIRS})',
    "lysis": f'("red blood cell lysis" OR "erythrocyte depletion" OR "ACK lysis" OR "buffy coat") AND {SOLID} AND {CELL} AND {PAIRS}',
    "granulocyte_matched": f'{GRAN} AND {SOLID} AND {CELL} AND {PAIRS}',
    "granulocyte_both": f'{GRAN} AND {SOLID} AND {CELL} AND (TITLE_ABS:blood OR TITLE_ABS:circulating) AND (TITLE_ABS:matched OR TITLE_ABS:paired OR TITLE_ABS:operative OR TITLE_ABS:metastasis)',
    "protein": f'{GRAN} AND {SOLID} AND {PAIRS} AND (TITLE_ABS:proteom* OR TITLE_ABS:CyTOF OR TITLE_ABS:"flow cytometry")',
    "new_technologies": f'{SOLID} AND {PAIRS} AND ("Chromium Flex" OR "Seq-Well" OR "Parse Biosciences" OR "inDrop" OR "Microwell-seq" OR "DNBelab" OR "fixed RNA profiling") AND {CELL}',
    "public_annotation": f'{SOLID} AND {GRAN} AND {CELL} AND ("whole blood" OR "blood leukocytes") AND ("GEO" OR "Genome Sequence Archive" OR "National Omics Data Encyclopedia" OR "Zenodo" OR "BioStudies")',
}
GDS = {
    "geo_pairs": '(tumor OR tumour OR cancer OR carcinoma) AND ("paired blood" OR "matched blood" OR "matched peripheral blood" OR "paired peripheral blood") AND ("single-cell" OR "single cell") AND "gse"[Filter]',
    "geo_granulocytes": '(tumor OR tumour OR cancer OR carcinoma) AND (neutrophil OR neutrophils OR granulocyte OR granulocytes) AND (blood OR circulating) AND ("single-cell" OR "single cell") AND "gse"[Filter]',
    "geo_protocol": '(tumor OR tumour OR cancer OR carcinoma) AND ("whole blood" OR "buffy coat" OR "erythrocyte lysis" OR "BD Rhapsody") AND ("single-cell" OR "single cell") AND "gse"[Filter]',
}


def get_json(url, params):
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, timeout=(7, 20))
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def write_table(name, fields, rows):
    with (HERE / name).open("w", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def europe_route(item):
    name, term = item
    query = f"{term} AND FIRST_PDATE:[2009-01-01 TO {DAY}]"
    hits, total, cursor, status = [], None, "*", "ok"
    try:
        for _ in range(3):
            response = get_json(EP, {
                "query": query, "format": "json", "pageSize": 250,
                "cursorMark": cursor, "resultType": "core",
            })
            total = response["hitCount"]
            hits.extend(response["resultList"]["result"])
            new_cursor = response.get("nextCursorMark")
            if len(hits) >= total or not new_cursor or new_cursor == cursor:
                break
            cursor = new_cursor
    except (requests.RequestException, ValueError) as error:
        status = type(error).__name__
    records = [dict(route=name, source=hit.get("source"), id=hit.get("id"),
                    doi=hit.get("doi"), pmcid=hit.get("pmcid"),
                    title=hit.get("title"), abstract=(hit.get("abstractText") or ""))
               for hit in hits]
    return dict(route=name, repository="Europe PMC", query=query,
                hits=total, retrieved=len(records), status=status), records


def geo_route(name, query):
    result = get_json(GEO + "esearch.fcgi", {
        "db": "gds", "term": query, "retmode": "json", "retmax": 500,
    })["esearchresult"]
    hits = result["idlist"]
    records = []
    for start in range(0, len(hits), 100):
        time.sleep(0.4)
        response = get_json(GEO + "esummary.fcgi", {
            "db": "gds", "id": ",".join(hits[start:start+100]), "retmode": "json",
        })["result"]
        for uid in response["uids"]:
            hit = response[uid]
            records.append(dict(route=name, accession=hit.get("accession"),
                                title=hit.get("title"), summary=hit.get("summary")))
    return dict(route=name, repository="GEO DataSets", query=query,
                hits=result["count"], retrieved=len(records), status="ok"), records


def main():
    log, articles, series = [], [], []
    with ThreadPoolExecutor(4) as pool:
        for entry, rows in pool.map(europe_route, EUROPE.items()):
            log.append(entry)
            articles.extend(rows)
    for name, query in GDS.items():
        try:
            entry, rows = geo_route(name, query)
        except (requests.RequestException, ValueError) as error:
            entry = dict(route=name, repository="GEO DataSets", query=query,
                         hits=None, retrieved=0, status=type(error).__name__)
            rows = []
        log.append(entry)
        series.extend(rows)
    write_table("routes.tsv", ["route", "repository", "query", "hits", "retrieved", "status"], log)
    write_table("europepmc_candidates.tsv", ["route", "source", "id", "doi", "pmcid", "title", "abstract"], articles)
    write_table("geo_candidates.tsv", ["route", "accession", "title", "summary"], series)
    print([(item["route"], item["hits"], item["retrieved"], item["status"]) for item in log])
    for field, rows in (("id", articles), ("accession", series)):
        print(field, len({row[field] for row in rows if row[field]}))


if __name__ == "__main__":
    main()
