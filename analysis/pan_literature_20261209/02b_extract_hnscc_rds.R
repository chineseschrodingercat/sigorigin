# Extract 7-lineage raw-UMI pseudobulks for Primary HNSCC tumors (Bill et al., Science 2023, GSE234933)
# Strictly read-only on data/original_inputs; writes only inside data/pan_literature_20261209/atlas_pseudobulks/
suppressPackageStartupMessages({
  library(Matrix)
})

base_in <- "e:/public_oncology_ideas_20261121/data/original_inputs/phase2/spatial/data"
out_dir <- "e:/public_oncology_ideas_20261121/data/pan_literature_20261209/atlas_pseudobulks"
tmp_dir <- "e:/public_oncology_ideas_20261121/data/pan_literature_20261209/scratch_hnscc"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)

samp <- read.delim(gzfile(file.path(base_in, "GSE234933_MGH_HNSCC_sample_annotation.txt.gz")), stringsAsFactors = FALSE, check.names = FALSE)
cells <- read.delim(gzfile(file.path(base_in, "GSE234933_MGH_HNSCC_cell_annotation.txt.gz")), stringsAsFactors = FALSE, check.names = FALSE)

# Keep Primary HNSCC tumors (n = 23) for clean primary solid-tumor comparability
prim_samples <- samp$Sample[samp[["Anatomic location of scRNA-seq specimen"]] == "Primary"]
cat("Primary HNSCC samples:", length(prim_samples), "\n")

lin_map <- c(
  "Neutrophils" = "Neutrophil",
  "Macrophages" = "myeloid",
  "Monocytes" = "myeloid",
  "Dendritic_cells" = "myeloid",
  "Tumor" = "epithelial",
  "NormalEpith" = "epithelial",
  "T_cells" = "T_NK",
  "B_cells" = "B",
  "Endothelial_cells" = "stroma",
  "Fibroblasts" = "stroma",
  "Mast_cells" = "other"
)
lineages <- c("Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other")

tar_path <- file.path(base_in, "GSE234933_MGH_HNSCC_gex_raw_counts.tar.gz")
tar_files <- paste0(prim_samples, "_gex_raw_counts.rds")
cat("Extracting", length(tar_files), "primary HNSCC RDS files...\n")
untar(tar_path, files = tar_files, exdir = tmp_dir)

all_cols <- list()
meta_rows <- list()
ref_genes <- NULL

for (s in prim_samples) {
  rds_p <- file.path(tmp_dir, paste0(s, "_gex_raw_counts.rds"))
  if (!file.exists(rds_p)) {
    cat("  [MISS]", s, "\n")
    next
  }
  m <- readRDS(rds_p)
  if (is.null(ref_genes)) {
    ref_genes <- rownames(m)
  } else {
    stopifnot(identical(rownames(m), ref_genes))
  }
  sub_c <- cells[cells$sample == s, , drop = FALSE]
  keep <- intersect(sub_c$sample_barcode, colnames(m))
  if (length(keep) < 100) {
    cat("  [LOW CELLS]", s, length(keep), "\n")
    next
  }
  sub_c <- sub_c[match(keep, sub_c$sample_barcode), , drop = FALSE]
  sub_c$lin7 <- unname(lin_map[sub_c$major_state])
  sub_c$lin7[is.na(sub_c$lin7)] <- "other"
  m_sub <- m[, keep, drop = FALSE]

  for (lin in lineages) {
    idx <- which(sub_c$lin7 == lin)
    if (length(idx) > 0) {
      vec <- as.numeric(Matrix::rowSums(m_sub[, idx, drop = FALSE]))
    } else {
      vec <- numeric(length(ref_genes))
    }
    all_cols[[paste0(s, "__", lin)]] <- vec
    meta_rows[[length(meta_rows) + 1]] <- data.frame(
      patient = s, lineage = lin, n_cells = length(idx), total_umi = sum(vec),
      stringsAsFactors = FALSE
    )
  }
  unlink(rds_p)  # keep temp disk tidy
  cat(sprintf("  [OK] %s: %d annotated cells (Neut=%d, Epi=%d, Mye=%d, TNK=%d, B=%d, Str=%d)\n",
      s, length(keep), sum(sub_c$lin7 == "Neutrophil"), sum(sub_c$lin7 == "epithelial"),
      sum(sub_c$lin7 == "myeloid"), sum(sub_c$lin7 == "T_NK"), sum(sub_c$lin7 == "B"),
      sum(sub_c$lin7 == "stroma")))
}

pb_mat <- do.call(cbind, all_cols)
rownames(pb_mat) <- ref_genes
# Drop all-zero genes across all 23 patients to save space? No, keep full gene universe!
gz_out <- gzfile(file.path(out_dir, "HNSCC_Bill_primary_7lin_pseudobulk.tsv.gz"), "w")
write.table(data.frame(gene = rownames(pb_mat), pb_mat, check.names = FALSE),
            file = gz_out, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz_out)

meta_df <- do.call(rbind, meta_rows)
write.table(meta_df, file.path(out_dir, "HNSCC_Bill_primary_meta.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("DONE HNSCC Bill Primary:", length(unique(meta_df$patient)), "patients,", nrow(pb_mat), "genes.\n")
