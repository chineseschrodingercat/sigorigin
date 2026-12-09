# Validate strictly CRC-held-out LOCO-pruned signatures on intact FFPE CRC GeoMx (10 patients, PanCK+ vs PanCK-)
# Zero CRC data was used when selecting pruned genes!
root <- "e:/public_oncology_ideas_20261121"
raw_rds <- file.path(root, "data/spatial_validation/raw/geomx_exp2_target_Data_norm.RDS")
in_path <- file.path(root, "data/pan_literature_20261209/results/upgrade3_crc_heldout_pruned_genes.tsv")
out_path <- file.path(root, "data/pan_literature_20261209/results/upgrade3_geomx_pruning_validation.tsv")

object <- readRDS(raw_rds)
patient_data <- attr(attr(object, "phenoData"), "data")
q3_normalized <- attr(object, "assayData")[["q_norm"]]
index <- which(patient_data$tissueRegion %in% c("CORE", "INV"))
meta <- patient_data[index, ]
q3_sub <- q3_normalized[, index, drop = FALSE]

n_genes_all <- nrow(q3_sub)
pct_mat <- apply(q3_sub, 2, function(v) rank(v, ties.method = "average") / n_genes_all)
rownames(pct_mat) <- rownames(q3_sub)
log_q3 <- log2(1 + q3_sub)
all_genes <- rownames(q3_sub)
patients <- unique(as.character(meta$Patient_ID))

df <- read.delim(in_path, stringsAsFactors = FALSE)
sigs <- unique(df$signature)

score_geo <- function(glist) {
  hits <- intersect(unique(glist), all_genes)
  if (length(hits) < 2) return(list(n = length(hits), diff_pct = NA, diff_log = NA, n_pos = NA))
  pct_s <- colMeans(pct_mat[hits, , drop = FALSE])
  log_s <- colMeans(log_q3[hits, , drop = FALSE])
  dp <- numeric(length(patients))
  dl <- numeric(length(patients))
  for (i in seq_along(patients)) {
    p <- patients[i]
    ip <- which(meta$Patient_ID == p & meta$segment == "PanCK+")
    in_ <- which(meta$Patient_ID == p & meta$segment == "PanCK-")
    dp[i] <- mean(pct_s[ip]) - mean(pct_s[in_])
    dl[i] <- mean(log_s[ip]) - mean(log_s[in_])
  }
  list(n = length(hits), diff_pct = median(dp), diff_log = median(dl), n_pos = sum(dp > 0))
}

rows <- list()
for (s in sigs) {
  sub <- df[df$signature == s, ]
  par <- sub$named_parent[1]
  orig_g <- sub$gene[sub$mode == "original"]
  prun_g <- sub$gene[sub$mode == "pruned_noCRC"]
  o <- score_geo(orig_g)
  p <- score_geo(prun_g)
  rows[[length(rows) + 1]] <- data.frame(
    signature = s,
    named_parent = par,
    n_orig_geo = o$n,
    n_pruned_geo = p$n,
    orig_panck_diff_pct = o$diff_pct,
    pruned_panck_diff_pct = p$diff_pct,
    delta_panck_diff_pct = p$diff_pct - o$diff_pct,
    orig_panck_diff_log2 = o$diff_log,
    pruned_panck_diff_log2 = p$diff_log,
    orig_n_pos_of_10 = o$n_pos,
    pruned_n_pos_of_10 = p$n_pos,
    stringsAsFactors = FALSE
  )
}
res <- do.call(rbind, rows)
write.table(res, out_path, sep = "\t", row.names = FALSE, quote = FALSE)

ne <- res[res$named_parent != "epithelial" & !is.na(res$delta_panck_diff_pct), ]
wt <- wilcox.test(ne$pruned_panck_diff_pct, ne$orig_panck_diff_pct, paired = TRUE)
cat(sprintf("Intact CRC GeoMx (10 patients, strictly CRC-held-out pruning, n=%d non-epi rescued sigs):\n", nrow(ne)))
cat(sprintf("  PanCK+ minus PanCK- pct:  median %+.3f -> %+.3f (shift %+.3f toward PanCK- immune/stroma, Wilcoxon P = %.2e)\n",
            median(ne$orig_panck_diff_pct), median(ne$pruned_panck_diff_pct), median(ne$delta_panck_diff_pct), wt$p.value))
cat(sprintf("  PanCK+ minus PanCK- log2: median %+.3f -> %+.3f\n",
            median(ne$orig_panck_diff_log2), median(ne$pruned_panck_diff_log2)))
print(head(ne[order(ne$delta_panck_diff_pct), c("signature", "named_parent", "n_orig_geo", "n_pruned_geo", "orig_panck_diff_pct", "pruned_panck_diff_pct", "orig_n_pos_of_10", "pruned_n_pos_of_10")], 15), row.names = FALSE)
