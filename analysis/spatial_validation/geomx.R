# Extract morphology-defined epithelial and stromal regions from the authors' WTA object.
args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", grep("^--file=", args, value = TRUE))
root <- normalizePath(file.path(dirname(script), "../.."))
raw <- file.path(root, "data/spatial_validation/raw")
out <- file.path(root, "data/spatial_validation/results")
filename <- "geomx_exp2_target_Data_norm.RDS"
if (!file.exists(file.path(raw, filename))) {
    member <- paste0("Nanostring_GeoMx/exp2/r_object/", filename)
    unzip(file.path(raw, "Nanostring_GeoMx.zip"), member, exdir=raw, junkpaths=TRUE)
}
object <- readRDS(file.path(raw, filename))
patient_data <- attr(attr(object, "phenoData"), "data")
raw_counts <- attr(object, "assayData")[["exprs"]]
q3_normalized <- attr(object, "assayData")[["q_norm"]]
panel <- strsplit("APOL6 GBP1 HERC5 IFI6 IFIT1 IFIT2 IFIT3 IRF7 ISG15 MX1 PARP14 PARP9 RSAD2 UBE2L6 XAF1", " ")[[1]]
stopifnot(all(panel %in% rownames(raw_counts)), identical(colnames(raw_counts), rownames(patient_data)))
index <- which(patient_data$tissueRegion %in% c("CORE","INV"))
meta <- patient_data[index, ]
rna <- raw_counts[panel,index]
q3 <- q3_normalized[panel,index]
threshold <- as.numeric(unlist(meta$LOQ, use.names=FALSE))
detected <- sweep(rna, 2, threshold, FUN = ">")
stopifnot(!anyNA(detected))
spec <- data.frame(patient=meta$Patient_ID, region=meta$tissueRegion, mask=meta$segment,
                   roi=sub(" [|] PanCK[+-]$", "", meta$SegmentDisplayName),
                   dcc=rownames(meta), nuclei=meta$nuclei, LOQ=threshold,
                   detected_genes=colSums(detected), panel_counts=colSums(rna), panel_q3=colSums(q3))
stopifnot(!anyDuplicated(spec[c("patient","roi","mask")]))
tab <- table(paste(spec$patient,spec$roi),spec$mask)
stopifnot(ncol(tab)==2, all(tab <= 1))
write.table(spec,file.path(out,"geomx_regions.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
detail <- data.frame(patient=rep(spec$patient,each=length(panel)),region=rep(spec$region,each=length(panel)),
                     mask=rep(spec$mask,each=length(panel)),dcc=rep(spec$dcc,each=length(panel)),
                     gene=rep(panel,ncol(rna)),rna_counts=c(rna),above_LOQ=c(detected),q3=c(q3))
write.table(detail,file.path(out,"geomx_gene_region.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
summary <- do.call(rbind,lapply(split(spec, list(spec$patient,spec$mask), drop=TRUE),function(t) {
    d<-detail[detail$dcc %in% t$dcc,]
    data.frame(patient=t$patient[1],mask=t$mask[1],regions=nrow(t),median_detected_genes=median(t$detected_genes),
               genes_detected_in_at_least_one_region=sum(tapply(d$above_LOQ,d$gene,any)),
               genes_detected_in_at_least_half_of_regions=sum(tapply(d$above_LOQ,d$gene,mean)>=0.5),
               all15_positive_regions=sum(t$detected_genes==15))
}))
pair <- merge(spec[spec$mask=="PanCK+",],spec[spec$mask=="PanCK-",],
              by=c("patient","roi","region"),suffixes=c("_epi","_other"))
pair$epithelial_to_stromal_q3_ratio<-pair$panel_q3_epi/pair$panel_q3_other
write.table(pair,file.path(out,"geomx_matched_regions.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
write.table(summary,file.path(out,"geomx_patient_summary.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
print(summary)
print(aggregate(epithelial_to_stromal_q3_ratio~patient,pair,median))


