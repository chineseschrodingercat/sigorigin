# Dump Gavish 2023 3CA MP_list.RDS.gz and IOBR signature_collection.rda to clean JSON in oa_sources/
library(jsonlite)
oa <- "e:/public_oncology_ideas_20261121/data/pan_literature_20261209/oa_sources"

# 1. Gavish 2023 3CA MP_list
mp <- readRDS(gzfile(file.path(oa, "Gavish_2023_3CA_MP_list.RDS.gz")))
cat("3CA MP_list class:", class(mp), "len:", length(mp), "names:", paste(head(names(mp), 15), collapse=", "), "\n")
if (is.list(mp)) {
  if (all(sapply(mp, is.list))) {
    for (nm in names(mp)) cat("  sub:", nm, "len=", length(mp[[nm]]), "names=", paste(head(names(mp[[nm]]), 8), collapse=","), "\n")
  }
  write_json(mp, file.path(oa, "Gavish_2023_3CA_MP_list.json"), auto_unbox = TRUE)
}

# 2. IOBR signature_collection.rda
env <- new.env()
load(file.path(oa, "suppl_tables/IOBR_signature_collection.rda"), envir = env)
sc <- env$signature_collection
cat("IOBR signature_collection len:", length(sc), "\n")
cat("IOBR neutrophil/NET/CAF/TAM/T_cell/TLS/EMT matching names:\n")
nms <- names(sc)
hits <- nms[grepl("neut|net|caf|fibro|tam|mac|myel|tls|b_cell|t_cell|exhaust|emt|ifn|cyt|pan_f|ecm|mdsc|dc|endo|angio|stress|treg|nk", nms, ignore.case = TRUE)]
cat(paste(hits, collapse = "\n"), "\n")
write_json(sc, file.path(oa, "suppl_tables/IOBR_signature_collection.json"), auto_unbox = FALSE)
