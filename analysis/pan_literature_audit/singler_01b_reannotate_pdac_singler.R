suppressPackageStartupMessages({
  library(Matrix)
  library(SingleR)
  library(celldex)
  library(scuttle)
  library(BiocParallel)
})

cat("Loading BlueprintEncodeData + HumanPrimaryCellAtlasData...\n")
bp <- BlueprintEncodeData()
hpca <- HumanPrimaryCellAtlasData()
bpp <- SnowParam(workers = 4)

LINEAGES <- c("Neutrophil", "myeloid", "epithelial", "T_NK", "B", "stroma", "other")

map_singler_to_lin7 <- function(lbl) {
  out <- rep("other", length(lbl))
  out[lbl %in% c("Neutrophils")] <- "Neutrophil"
  out[lbl %in% c("Macrophages", "Macrophage", "Monocytes", "Monocyte", "DC", "Myelocyte", "Pro-Myelocyte")] <- "myeloid"
  out[lbl %in% c("Epithelial cells", "Epithelial_cells", "Keratinocytes")] <- "epithelial"
  out[lbl %in% c("CD4+ T-cells", "CD8+ T-cells", "T_cells", "NK cells", "NK_cell")] <- "T_NK"
  out[lbl %in% c("B-cells", "B_cell", "Pre-B_cell_CD34-", "Pro-B_cell_CD34+")] <- "B"
  out[lbl %in% c("Fibroblasts", "Endothelial cells", "Endothelial_cells", "Pericytes",
                 "Smooth muscle", "Smooth_muscle_cells", "MSC", "Tissue_stem_cells",
                 "Myocytes", "Skeletal muscle", "Chondrocytes", "Mesangial cells",
                 "Adipocytes", "Osteoblasts")] <- "stroma"
  out
}

out_dir <- "e:/public_oncology_ideas_20261121/temp/rev2_20261211/singler_pseudobulks"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
pdac14_dir <- "e:/public_oncology_ideas_20261121/temp/rev2_20261211/pdac14_mtx"

annotate_and_aggregate <- function(mat, genes_raw, sample_id, cancer_name) {
  umi <- colSums(mat)
  keep_c <- umi >= 500
  mat <- mat[, keep_c, drop = FALSE]
  umi <- umi[keep_c]

  ug <- sort(unique(genes_raw))
  if (length(ug) < length(genes_raw)) {
    grp <- match(genes_raw, ug)
    S <- sparseMatrix(i = grp, j = seq_along(genes_raw), x = 1, dims = c(length(ug), length(genes_raw)))
    mat <- S %*% mat
    rownames(mat) <- ug
  } else {
    ord <- order(genes_raw)
    mat <- mat[ord, , drop = FALSE]
    rownames(mat) <- genes_raw[ord]
  }
  colnames(mat) <- paste0("C", seq_len(ncol(mat)))

  lmat <- normalizeCounts(mat, log = TRUE)
  pred <- SingleR(test = lmat, ref = list(BP = bp, HPCA = hpca),
                  labels = list(bp$label.main, hpca$label.main),
                  de.method = "classic", BPPARAM = bpp)
  pruned <- pred$pruned.labels
  lin7 <- map_singler_to_lin7(ifelse(is.na(pruned), "PRUNED_NA", pruned))

  res <- matrix(0, nrow = 7, ncol = nrow(mat), dimnames = list(LINEAGES, rownames(mat)))
  for (li in seq_along(LINEAGES)) {
    ix <- which(lin7 == LINEAGES[li])
    if (length(ix) > 0) res[li, ] <- as.numeric(rowSums(mat[, ix, drop = FALSE]))
  }
  tot_u <- rowSums(res)
  frac <- tot_u / max(sum(tot_u), 1)
  pna <- 100 * sum(umi[is.na(pruned)]) / max(sum(umi), 1)
  cat(sprintf("  [%s | %s] cells=%d | RNA%%: Neut=%.2f Myel=%.2f Epi=%.2f TNK=%.2f B=%.2f Str=%.2f Other=%.2f (prunedNA=%.2f%%)\n",
              cancer_name, sample_id, ncol(mat),
              100*frac[1], 100*frac[2], 100*frac[3], 100*frac[4], 100*frac[5], 100*frac[6], 100*frac[7], pna))
  flush.console()
  list(counts = res, genes = rownames(mat), frac = frac, pruned_na_rna_pct = pna, total_cells = ncol(mat))
}

cat("\n=== ANNOTATING PDAC STEELE (16 PRIMARY TUMORS, 4 WORKERS) ===\n")
pdac_tar <- "e:/public_oncology_ideas_20261121/data/pan_literature_audit/oa_sc_downloads/GSE155698_RAW.tar"
pdac_tmp <- file.path(out_dir, "pdac_extract_clean")
unlink(pdac_tmp, recursive = TRUE)
dir.create(pdac_tmp, recursive = TRUE, showWarnings = FALSE)
all_mems <- untar(pdac_tar, list = TRUE)
t_mems <- sort(all_mems[grepl("PDAC_TISSUE_.*\\.tar\\.gz$", all_mems)])

pd_res <- list()
for (mem in t_mems) {
  m_num <- as.integer(sub(".*PDAC_TISSUE_([0-9]+).*", "\\1", mem))
  pat <- sprintf("PDAC_%02d", m_num)
  if (m_num == 14) {
    mat <- as(readMM(gzfile(file.path(pdac14_dir, "matrix.mtx.gz"))), "CsparseMatrix")
    gs <- read.delim(gzfile(file.path(pdac14_dir, "features.tsv.gz")), header = FALSE, stringsAsFactors = FALSE)
    if (ncol(gs) > 2) {
      keep <- gs[[3]] == "Gene Expression"
      mat <- mat[keep, , drop = FALSE]; gs <- gs[keep, , drop = FALSE]
    }
    genes_raw <- as.character(gs[[2]])
  } else {
    subd <- file.path(pdac_tmp, sub("\\.tar\\.gz$", "", basename(mem)))
    dir.create(subd, recursive = TRUE, showWarnings = FALSE)
    untar(pdac_tar, files = mem, exdir = pdac_tmp)
    untar(file.path(pdac_tmp, mem), exdir = subd)
    files <- list.files(subd, recursive = TRUE, full.names = TRUE)
    mtx_f <- files[grepl("matrix\\.mtx", files)][1]
    feat_f <- files[grepl("(features|genes)\\.tsv", files)][1]
    mat <- as(readMM(if (grepl("\\.gz$", mtx_f)) gzfile(mtx_f) else mtx_f), "CsparseMatrix")
    gs <- read.delim(if (grepl("\\.gz$", feat_f)) gzfile(feat_f) else feat_f, header = FALSE, stringsAsFactors = FALSE)
    if (ncol(gs) > 2) {
      keep <- gs[[3]] == "Gene Expression"
      mat <- mat[keep, , drop = FALSE]; gs <- gs[keep, , drop = FALSE]
    }
    genes_raw <- as.character(gs[[2]])
    unlink(subd, recursive = TRUE)
    unlink(file.path(pdac_tmp, mem))
  }
  out <- annotate_and_aggregate(mat, genes_raw, basename(mem), "PDAC")
  if (!is.null(pd_res[[pat]])) {
    cg <- intersect(pd_res[[pat]]$genes, out$genes)
    pd_res[[pat]]$counts <- pd_res[[pat]]$counts[, cg, drop = FALSE] + out$counts[, cg, drop = FALSE]
    pd_res[[pat]]$genes <- cg
    pd_res[[pat]]$total_cells <- pd_res[[pat]]$total_cells + out$total_cells
    tot_u <- rowSums(pd_res[[pat]]$counts)
    pd_res[[pat]]$frac <- tot_u / max(sum(tot_u), 1)
  } else {
    pd_res[[pat]] <- out
  }
}

qc_pd <- do.call(rbind, lapply(sort(names(pd_res)), function(pat) {
  out <- pd_res[[pat]]
  data.frame(cancer = "PDAC", cohort = "PDAC_Steele", patient = pat,
             total_cells = out$total_cells, pruned_na_rna_pct = round(out$pruned_na_rna_pct, 3),
             t(round(out$frac * 100, 3)), check.names = FALSE)
}))

common_pd <- Reduce(intersect, lapply(pd_res, function(x) x$genes))
pd_mat <- do.call(cbind, lapply(sort(names(pd_res)), function(p) {
  m <- t(pd_res[[p]]$counts[, common_pd, drop = FALSE])
  colnames(m) <- paste0(p, "__", LINEAGES)
  m
}))
rownames(pd_mat) <- common_pd
gz2 <- gzfile(file.path(out_dir, "PDAC_Steele_SingleR_7lin.tsv.gz"), "wt")
write.table(cbind(gene = rownames(pd_mat), as.data.frame(pd_mat)), gz2, sep = "\t", quote = FALSE, row.names = FALSE)
close(gz2)
cat("Saved PDAC_Steele_SingleR_7lin.tsv.gz (", nrow(pd_mat), "genes x", ncol(pd_mat), "cols)\n")
write.table(qc_pd, file.path(out_dir, "singler_pdac_qc.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
cat("\n=== PDAC MEDIAN RNA% (SingleR Blueprint+HPCA) ===\n")
print(apply(qc_pd[, LINEAGES], 2, median))
cat("DONE!\n")
