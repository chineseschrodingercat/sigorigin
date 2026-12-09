# Read the deposited authors' immune labels and aggregate the original whole-object counts.
args <- commandArgs(trailingOnly=FALSE)
script <- normalizePath(sub("^--file=", "", grep("^--file=", args, value=TRUE)))
root <- normalizePath(file.path(dirname(script), "../../.."))
old <- file.path(root, "data", "tumor_attribution")
out <- file.path(root, "data", "clinical_and_mechanism_audit", "melanoma")
library(Matrix)

immune <- readRDS(file.path(out, "GC_all_immune_sharing.rds"))
ann <- attr(immune, "meta.data")
stopifnot(!anyDuplicated(rownames(ann)))
rm(immune)
invisible(gc())
all <- readRDS(file.path(old, "melanoma.rds"))
whole_meta <- attr(all, "meta.data")
counts <- attr(attr(all, "assays")[["RNA"]], "counts")
stopifnot(identical(rownames(whole_meta), colnames(counts)))
stopifnot(all(rownames(ann) %in% rownames(whole_meta)))
matched <- whole_meta[rownames(ann), , drop=FALSE]
stopifnot(all(as.character(matched[["orig.ident"]]) == as.character(ann$sample_ID)),
          all(as.character(matched[["GC number"]]) == as.character(ann$patient_ID)),
          all(as.character(matched[["BT/OT"]]) == as.character(ann$Timepoint)))
ann$lineage <- NA_character_
ann$lineage[ann$low_resolution_clusters %in% c("Myeloid_cells", "pDC")] <- "Myeloid"
ann$lineage[ann$low_resolution_clusters %in% c("CD8_Tcells", "CD4_Tcells", "CD8_Tcells/NKcells", "Tregs")] <- "T/NK"
ann$lineage[ann$high_resolution_clusters == "Doublets"] <- NA_character_
write.table(as.data.frame(table(ann$Timepoint, ann$low_resolution_clusters,
                                ann$high_resolution_clusters, useNA="ifany")) |>
              subset(Freq>0), file=file.path(out, "author_annotation_counts.tsv"),
            row.names=FALSE, sep="\t", quote=FALSE)
ann$barcode <- rownames(ann)
con <- gzfile(file.path(out, "author_immune_metadata.tsv.gz"), "wt")
write.table(ann[, c("barcode", "sample_ID", "patient_ID", "Timepoint", "Response",
                    "low_resolution_clusters", "high_resolution_clusters", "lineage")],
            con, row.names=FALSE, sep="\t", quote=FALSE, na="")
close(con)
eligible <- ann[ann$Timepoint == "BT" & !is.na(ann$lineage), ]
keys <- factor(paste(eligible$patient_ID, eligible$lineage, sep="__"))
background <- readLines(file.path(old, "paired_background_genes.txt"))
use <- intersect(background, rownames(counts))
design <- sparseMatrix(i=seq_along(keys), j=as.integer(keys), x=1,
                       dims=c(length(keys), nlevels(keys)))
profile <- as.matrix(counts[use, eligible$barcode, drop=FALSE] %*% design)
colnames(profile) <- levels(keys)
con <- gzfile(file.path(out, "author_immune_pseudobulk.tsv.gz"), "wt")
write.table(profile, con, sep="\t", quote=FALSE, col.names=NA)
close(con)
