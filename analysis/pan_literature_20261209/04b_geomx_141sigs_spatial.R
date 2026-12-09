# Score ALL 141 OA Compendium signatures in intact CRC GeoMx WTA (10 patients, PanCK+ vs PanCK-)
# Strictly read-only access to data/spatial_validation/raw/geomx_exp2_target_Data_norm.RDS.
# Writes exclusively to data/pan_literature_20261209/results/geomx_141sigs_spatial_polarity.tsv.

root <- "e:/public_oncology_ideas_20261121"
raw_rds <- file.path(root, "data/spatial_validation/raw/geomx_exp2_target_Data_norm.RDS")
mem_path <- file.path(root, "data/pan_literature_20261209/results/oa_compendium_membership.tsv")
cat_path <- file.path(root, "data/pan_literature_20261209/results/oa_compendium_catalog.tsv")
out_path <- file.path(root, "data/pan_literature_20261209/results/geomx_141sigs_spatial_polarity.tsv")

cat("Loading GeoMx RDS...\n")
object <- readRDS(raw_rds)
patient_data <- attr(attr(object, "phenoData"), "data")
raw_counts <- attr(object, "assayData")[["exprs"]]
q3_normalized <- attr(object, "assayData")[["q_norm"]]

index <- which(patient_data$tissueRegion %in% c("CORE", "INV"))
meta <- patient_data[index, ]
raw_sub <- raw_counts[, index, drop = FALSE]
q3_sub <- q3_normalized[, index, drop = FALSE]
threshold <- as.numeric(unlist(meta$LOQ, use.names = FALSE))

n_genes_all <- nrow(q3_sub)
pct_mat <- apply(q3_sub, 2, function(v) rank(v, ties.method = "average") / n_genes_all)
rownames(pct_mat) <- rownames(q3_sub)
log_q3_mat <- log2(1 + q3_sub)
det_mat <- sweep(raw_sub, 2, threshold, FUN = ">")

mem <- read.delim(mem_path, stringsAsFactors = FALSE)
cat_df <- read.delim(cat_path, stringsAsFactors = FALSE)
all_genes <- rownames(raw_sub)
patients <- unique(as.character(meta$Patient_ID))

rows <- list()
for (i in seq_len(nrow(cat_df))) {
  sig <- cat_df$signature[i]
  glist <- unique(mem$gene[mem$signature == sig])
  hits <- intersect(glist, all_genes)
  if (length(hits) == 0) next

  pct_s <- colMeans(pct_mat[hits, , drop = FALSE])
  log_s <- colMeans(log_q3_mat[hits, , drop = FALSE])
  loq_s <- colMeans(det_mat[hits, , drop = FALSE])

  # Patient-level paired means for PanCK+ vs PanCK-
  pos_pct <- numeric(length(patients))
  neg_pct <- numeric(length(patients))
  pos_log <- numeric(length(patients))
  neg_log <- numeric(length(patients))
  pos_loq <- numeric(length(patients))
  neg_loq <- numeric(length(patients))

  for (p_idx in seq_along(patients)) {
    p <- patients[p_idx]
    ip <- which(meta$Patient_ID == p & meta$segment == "PanCK+")
    in_ <- which(meta$Patient_ID == p & meta$segment == "PanCK-")
    pos_pct[p_idx] <- mean(pct_s[ip])
    neg_pct[p_idx] <- mean(pct_s[in_])
    pos_log[p_idx] <- mean(log_s[ip])
    neg_log[p_idx] <- mean(log_s[in_])
    pos_loq[p_idx] <- mean(loq_s[ip])
    neg_loq[p_idx] <- mean(loq_s[in_])
  }

  diff_pct <- pos_pct - neg_pct
  diff_log <- pos_log - neg_log
  diff_loq <- pos_loq - neg_loq
  n_pos_gt_neg_pct <- sum(diff_pct > 0)
  n_pos_gt_neg_log <- sum(diff_log > 0)
  n_pos_gt_neg_loq <- sum(diff_loq > 0)
  w_p <- tryCatch(wilcox.test(pos_pct, neg_pct, paired = TRUE, exact = TRUE)$p.value, error = function(e) NA)
  w_log_p <- tryCatch(wilcox.test(pos_log, neg_log, paired = TRUE, exact = TRUE)$p.value, error = function(e) NA)

  rows[[length(rows) + 1]] <- data.frame(
    signature = sig,
    named_parent = cat_df$named_parent[i],
    domain_group = cat_df$domain_group[i],
    design_type = cat_df$design_type[i],
    source_paper = cat_df$source_paper[i],
    n_genes_covered = length(hits),
    n_genes_total = length(glist),
    panck_pos_med_pct = median(pos_pct),
    panck_neg_med_pct = median(neg_pct),
    diff_med_pct_pos_minus_neg = median(diff_pct),
    panck_pos_med_log2q3 = median(pos_log),
    panck_neg_med_log2q3 = median(neg_log),
    diff_med_log2q3_pos_minus_neg = median(diff_log),
    panck_pos_med_loq = median(pos_loq),
    panck_neg_med_loq = median(neg_loq),
    n_patients_panck_pos_gt_neg_pct = n_pos_gt_neg_pct,
    n_patients_panck_pos_gt_neg_log = n_pos_gt_neg_log,
    n_patients_panck_pos_gt_neg_loq = n_pos_gt_neg_loq,
    wilcox_p_pct = w_p,
    wilcox_p_log2q3 = w_log_p,
    stringsAsFactors = FALSE
  )
}

res <- do.call(rbind, rows)
write.table(res, out_path, sep = "\t", row.names = FALSE, quote = FALSE)
cat(sprintf("Saved %d signatures to %s\n", nrow(res), out_path))

# Print top non-epithelial signatures enriched in PanCK+ (intact tumor epithelium!)
non_epi <- res[res$named_parent != "epithelial", ]
non_epi <- non_epi[order(-non_epi$diff_med_pct_pos_minus_neg), ]
cat("\nTOP 20 NON-EPITHELIAL SIGNATURES ENRICHED IN INTACT PanCK+ TUMOR EPITHELIUM (10 CRC GeoMx):\n")
print(head(non_epi[, c("signature", "named_parent", "design_type", "n_genes_covered", "diff_med_pct_pos_minus_neg", "diff_med_log2q3_pos_minus_neg", "n_patients_panck_pos_gt_neg_pct", "panck_pos_med_loq")], 20), row.names = FALSE)

cat("\nBOTTOM 12 NON-EPITHELIAL SIGNATURES (FAITHFUL PanCK- STROMA/IMMUNE ENRICHED):\n")
print(tail(non_epi[, c("signature", "named_parent", "design_type", "n_genes_covered", "diff_med_pct_pos_minus_neg", "diff_med_log2q3_pos_minus_neg", "n_patients_panck_pos_gt_neg_pct", "panck_pos_med_loq")], 12), row.names = FALSE)
