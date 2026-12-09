# Module 2A: Extract GeoMx WTA (10 CRC patients, CORE + INV segments, PanCK+ vs PanCK-)
# for Fibroblast S05, Fibroblast S03, Pan-F-TBRS (CAF), and NeutIFN-15.
# Strictly read-only access to data/spatial_validation/raw/geomx_exp2_target_Data_norm.RDS.
# All outputs written exclusively to data/fibroblast_s05_validation/.

root <- Sys.getenv("NEUTIFN_ROOT", unset = ".")
raw_rds <- file.path(root, "data/spatial_validation/raw/geomx_exp2_target_Data_norm.RDS")
mem_path <- file.path(root, "data/clinical_pancohort_benchmark/source_fidelity_28sigs_membership.tsv")
out_dir <- file.path(Sys.getenv("NEUTIFN_DATA", unset = file.path(root, "data")), "fibroblast_s05_validation")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("Loading GeoMx RDS...\n")
object <- readRDS(raw_rds)
patient_data <- attr(attr(object, "phenoData"), "data")
raw_counts <- attr(object, "assayData")[["exprs"]]
q3_normalized <- attr(object, "assayData")[["q_norm"]]
stopifnot(identical(colnames(raw_counts), rownames(patient_data)))
stopifnot(identical(rownames(raw_counts), rownames(q3_normalized)))

# Exact same CORE + INV filter as source code/spatial_validation/geomx.R
index <- which(patient_data$tissueRegion %in% c("CORE", "INV"))
meta <- patient_data[index, ]
raw_sub <- raw_counts[, index, drop = FALSE]
q3_sub <- q3_normalized[, index, drop = FALSE]
threshold <- as.numeric(unlist(meta$LOQ, use.names = FALSE))
stopifnot(!anyNA(threshold))

cat(sprintf("GeoMx WTA matrix: %d genes x %d CORE/INV segments across %d patients\n",
            nrow(raw_sub), ncol(raw_sub), length(unique(meta$Patient_ID))))

# Compute within-segment midrank percentile matrix across all WTA genes using Q3-normalized values
n_genes_all <- nrow(q3_sub)
pct_mat <- apply(q3_sub, 2, function(v) rank(v, ties.method = "average") / n_genes_all)
rownames(pct_mat) <- rownames(q3_sub)

# Load signature memberships
mem <- read.delim(mem_path, stringsAsFactors = FALSE)
target_sigs <- c("Fibroblast S05", "Fibroblast S03", "Pan-F-TBRS (CAF)", "NeutIFN-15")

# Alias check dictionary (report both strict and alias-expanded coverage)
alias_map <- c(
  "KRTAP5.7" = "KRTAP5-7",
  "BORCS8.MEF2B" = "BORCS8-MEF2B",
  "C6orf203" = "MTRES1",
  "CASC1" = "DNAAF10",
  "NKX3.2" = "NKX3-2",
  "FAM26E" = "CALHM5",
  "GPR1" = "CMKLR2",
  "CTGF" = "CCN2",
  "FAM101B" = "RFLNB"
)

all_genes <- rownames(raw_sub)
seg_rows <- list()
gene_rows <- list()
cov_rows <- list()

spec_base <- data.frame(
  patient = as.character(meta$Patient_ID),
  region = as.character(meta$tissueRegion),
  mask = as.character(meta$segment),
  roi = sub(" [|] PanCK[+-]$", "", as.character(meta$SegmentDisplayName)),
  dcc = rownames(meta),
  nuclei = as.numeric(meta$nuclei),
  LOQ = threshold,
  stringsAsFactors = FALSE
)

for (sig in target_sigs) {
  glist <- unique(mem$gene[mem$signature == sig])
  strict_hits <- intersect(glist, all_genes)
  # Check alias expansion
  exp_hits <- strict_hits
  aliases_used <- c()
  for (g in setdiff(glist, all_genes)) {
    if (g %in% names(alias_map) && alias_map[[g]] %in% all_genes) {
      if (!(alias_map[[g]] %in% exp_hits)) {
        exp_hits <- c(exp_hits, alias_map[[g]])
        aliases_used <- c(aliases_used, paste0(g, "->", alias_map[[g]]))
      }
    }
  }
  cov_rows[[length(cov_rows) + 1]] <- data.frame(
    signature = sig,
    genes_in_list = length(glist),
    strict_covered = length(strict_hits),
    alias_expanded_covered = length(exp_hits),
    aliases_used = paste(aliases_used, collapse = ";"),
    missing_strict = paste(setdiff(glist, all_genes), collapse = ";"),
    stringsAsFactors = FALSE
  )
  cat(sprintf("  %-18s: strict=%d/%d, expanded=%d/%d (aliases: %s)\n",
              sig, length(strict_hits), length(glist), length(exp_hits), length(glist),
              paste(aliases_used, collapse = ", ")))

  # Run strict_frozen AND alias_expanded (if different)
  modes <- list(strict_frozen = strict_hits)
  if (length(exp_hits) != length(strict_hits)) {
    modes[["alias_expanded"]] <- exp_hits
  }
  for (mname in names(modes)) {
    hits <- modes[[mname]]
    rna <- raw_sub[hits, , drop = FALSE]
    q3 <- q3_sub[hits, , drop = FALSE]
    pct <- pct_mat[hits, , drop = FALSE]
    det <- sweep(rna, 2, threshold, FUN = ">")
    log_q3 <- log2(1 + q3)

    seg_df <- spec_base
    seg_df$signature <- sig
    seg_df$mapping_mode <- mname
    seg_df$genes_covered <- length(hits)
    seg_df$n_above_LOQ <- colSums(det)
    seg_df$frac_above_LOQ <- colMeans(det)
    seg_df$mean_log2_q3 <- colMeans(log_q3)
    seg_df$median_log2_q3 <- apply(log_q3, 2, median)
    seg_df$sum_q3 <- colSums(q3)
    seg_df$midrank_pct <- colMeans(pct)
    seg_rows[[length(seg_rows) + 1]] <- seg_df

    # Save per-gene PanCK+ vs PanCK- summary for strict_frozen
    if (mname == "strict_frozen") {
      pos_i <- which(spec_base$mask == "PanCK+")
      neg_i <- which(spec_base$mask == "PanCK-")
      gdf <- data.frame(
        signature = sig,
        gene = hits,
        panck_pos_loq_rate = rowMeans(det[, pos_i, drop = FALSE]),
        panck_neg_loq_rate = rowMeans(det[, neg_i, drop = FALSE]),
        panck_pos_med_log2_q3 = apply(log_q3[, pos_i, drop = FALSE], 1, median),
        panck_neg_med_log2_q3 = apply(log_q3[, neg_i, drop = FALSE], 1, median),
        panck_pos_mean_log2_q3 = rowMeans(log_q3[, pos_i, drop = FALSE]),
        panck_neg_mean_log2_q3 = rowMeans(log_q3[, neg_i, drop = FALSE]),
        stringsAsFactors = FALSE
      )
      gdf$diff_med_log2_q3_pos_minus_neg <- gdf$panck_pos_med_log2_q3 - gdf$panck_neg_med_log2_q3
      gene_rows[[length(gene_rows) + 1]] <- gdf
    }
  }
}

seg_all <- do.call(rbind, seg_rows)
gene_all <- do.call(rbind, gene_rows)
cov_all <- do.call(rbind, cov_rows)

write.table(seg_all, file.path(out_dir, "module2_geomx_segments_raw.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
write.table(gene_all, file.path(out_dir, "module2_geomx_per_gene.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
write.table(cov_all, file.path(out_dir, "module2_geomx_coverage.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
cat("GeoMx extraction complete.\n")
