# Equalize captured cell counts separately in each compartment of the matched analysis.
args <- commandArgs(trailingOnly=FALSE)
script <- normalizePath(sub("^--file=", "", grep("^--file=", args, value=TRUE)))
root <- normalizePath(file.path(dirname(script), "../../.."))
old <- file.path(root, "data", "tumor_attribution")
out <- file.path(root, "data", "clinical_and_mechanism_audit", "melanoma")
library(Matrix)
metadata <- read.delim(file.path(out, "patient_compartment_scores.tsv"), check.names=FALSE)
sub <- subset(metadata, assignment == "author" & n_cells >= 10)
matched <- names(which(table(sub$patient) == 4))
sub <- subset(sub, patient %in% matched)
ann <- read.delim(gzfile(file.path(out, "author_immune_metadata.tsv.gz")), check.names=FALSE)
labels <- read.delim(gzfile(file.path(old, "melanoma_BT_lineage_assignments.tsv.gz")), check.names=FALSE)
rds <- readRDS(file.path(old, "melanoma.rds"))
counts <- attr(attr(rds, "assays")[["RNA"]], "counts")
genes <- intersect(readLines(file.path(old, "paired_background_genes.txt")), rownames(counts))
panel <- strsplit("IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6", " ")[[1]]
idx <- match(panel, genes)
stopifnot(!anyNA(idx))
score <- function(column) {
    # Counting sort of integer UMI totals retains the average rank for every tie.
    bins <- tabulate(column + 1L)
    target <- column[idx] + 1L
    mean((cumsum(bins)[target] - (bins[target] - 1)/2) / length(column))
}
set.seed(21122028)
draws <- 200L
records <- list()
for (compartment in c("All captured", "Malignant", "Myeloid", "T/NK")) {
    set <- sub[sub$compartment == compartment, ]
    depth <- min(set$n_cells)
    scores <- matrix(NA_real_, draws, nrow(set))
    for (i in seq_len(nrow(set))) {
        p <- set$patient[i]
        bars <- switch(compartment,
                       "All captured" = labels$barcode[labels$patient == p],
                       "Malignant" = labels$barcode[labels$patient == p & labels$lineage == compartment],
                       ann$barcode[ann$patient_ID == p & ann$Timepoint == "BT" & ann$lineage == compartment])
        stopifnot(length(bars) == set$n_cells[i], !anyDuplicated(bars), all(bars %in% colnames(counts)))
        mat <- counts[genes, bars, drop=FALSE]
        stopifnot(abs(score(rowSums(mat)) - set$score[i]) < 1e-12)
        random_indices <- replicate(draws, sample.int(length(bars), depth, replace=FALSE))
        design <- sparseMatrix(i=as.vector(random_indices), j=rep(seq_len(draws), each=depth),
                               x=1, dims=c(length(bars), draws))
        sims <- as.matrix(mat %*% design)
        scores[, i] <- apply(sims, 2, score)
    }
    auc <- function(x) {
        d <- outer(x[set$response == 1], x[set$response == 0], "-")
        mean((d > 0) + 0.5*(d == 0))
    }
    records[[compartment]] <- data.frame(compartment=compartment, sampled_cells_per_patient=depth,
                                        iteration=seq_len(draws), auc=apply(scores, 1, auc))
}
result <- do.call(rbind, records)
write.table(result, file=file.path(out, "equal_cell_sensitivity_draws.tsv"), row.names=FALSE, sep="\t", quote=FALSE)
summary <- do.call(rbind, lapply(records, function(x) data.frame(
    compartment=x$compartment[1], sampled_cells_per_patient=x$sampled_cells_per_patient[1],
    n_patients=length(matched), technical_draws=nrow(x), median_auc=median(x$auc),
    technical_q025=quantile(x$auc, .025, names=FALSE), technical_q975=quantile(x$auc, .975, names=FALSE))))
write.table(summary, file=file.path(out, "equal_cell_sensitivity.tsv"), row.names=FALSE, sep="\t", quote=FALSE)
