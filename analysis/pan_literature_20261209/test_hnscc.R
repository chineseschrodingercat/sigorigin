suppressPackageStartupMessages(library(Matrix))
td <- "e:/public_oncology_ideas_20261121/data/pan_literature_20261209/scratch_hnscc"
dir.create(td, recursive = TRUE, showWarnings = FALSE)
untar("e:/public_oncology_ideas_20261121/data/original_inputs/phase2/spatial/data/GSE234933_MGH_HNSCC_gex_raw_counts.tar.gz",
      files = "HN1_gex_raw_counts.rds", exdir = td)
m <- readRDS(file.path(td, "HN1_gex_raw_counts.rds"))
cat("Class:", paste(class(m), collapse = ","), "Dim:", dim(m), "\n")
cat("Head rownames:", paste(head(rownames(m), 5), collapse = ", "), "\n")
cat("Head colnames:", paste(head(colnames(m), 5), collapse = ", "), "\n")
