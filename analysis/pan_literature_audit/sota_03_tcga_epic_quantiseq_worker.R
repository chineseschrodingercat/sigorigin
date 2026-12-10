# Single-chunk worker for official EPIC 1.1.7 + quantiseqr 1.22.0 on TCGA TPM chunk
args <- commandArgs(trailingOnly = TRUE)
ci <- as.integer(args[[1]])

lib <- normalizePath("temp/sota_baselines_20261210/rlib", winslash = "/")
.libPaths(c(lib, .libPaths()))
suppressWarnings(suppressPackageStartupMessages({
  library(EPIC)
  library(quantiseqr)
  library(data.table)
}))
setDTthreads(1)

chunk_dir <- normalizePath("temp/sota_baselines_20261210/tcga_chunks", winslash = "/")
out_dir   <- normalizePath("temp/sota_baselines_20261210/tcga_chunk_out", winslash = "/", mustWork = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

f <- file.path(chunk_dir, sprintf("tcga_tpm_chunk%d.tsv", ci))
dt <- fread(f, data.table = FALSE)
genes <- dt[[1]]; dt[[1]] <- NULL
mat <- as.matrix(dt); rownames(mat) <- genes; storage.mode(mat) <- "double"

t0 <- proc.time()[["elapsed"]]
res_epic <- suppressWarnings(EPIC(bulk = mat, reference = "TRef"))
t_e <- proc.time()[["elapsed"]] - t0
df_e <- as.data.frame(res_epic$cellFractions)
df_e$sample15 <- rownames(df_e)
df_em <- as.data.frame(res_epic$mRNAProportions)
colnames(df_em) <- paste0("mRNA_", colnames(df_em))
df_e <- cbind(df_e, df_em)
fwrite(df_e, file.path(out_dir, sprintf("epic_chunk%d.tsv", ci)), sep = "\t")

t1 <- proc.time()[["elapsed"]]
res_q <- suppressWarnings(run_quantiseq(
  expression_data = mat,
  signature_matrix = "TIL10",
  is_arraydata = FALSE,
  is_tumordata = TRUE,
  scale_mRNA = TRUE,
  method = "lsei",
  return_se = FALSE
))
t_q <- proc.time()[["elapsed"]] - t1
df_q <- as.data.frame(res_q)
if (!("Sample" %in% colnames(df_q))) df_q$Sample <- rownames(df_q)
fwrite(df_q, file.path(out_dir, sprintf("qseq_chunk%d.tsv", ci)), sep = "\t")

cat(sprintf("[CHUNK %d] n=%d DONE | EPIC=%.1fs | quanTIseq=%.1fs\n", ci, ncol(mat), t_e, t_q))
