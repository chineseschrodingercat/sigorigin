import urllib.request, re, shutil, os

print("Rscript:", shutil.which("Rscript"))
for cand in [r"C:\Program Files\R", r"C:\Users\liumi\AppData\Local\Programs"]:
    if os.path.exists(cand):
        print("Check R dir:", cand, os.listdir(cand))

for gse, prefix in [("GSE176078", "GSE176nnn"), ("GSE155698", "GSE155nnn"), ("GSE183904", "GSE183nnn"), ("GSE165897", "GSE165nnn")]:
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/"
    try:
        html = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", "ignore")
        files = re.findall(r'href="([^"]+)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html)
        print(f"=== {gse} ===")
        for fn, sz in files:
            if not fn.startswith("/") and fn != "../":
                print(f"  {fn}  ({sz})")
    except Exception as e:
        print(gse, "ERR:", e)
