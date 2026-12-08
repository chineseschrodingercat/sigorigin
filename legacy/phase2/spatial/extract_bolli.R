suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
base <- if(length(args)>0) args[[1]] else getwd()
rawdir <- file.path(base,"data")
outdir <- file.path(base,"compact")
dir.create(outdir,showWarnings=FALSE)
design <- readLines(file.path(base,"sources","reference_features.txt"),warn=FALSE)
ifn <- strsplit("IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6"," ")[[1]]
rnamarkers <- c(ifn,"FCGR3B","CSF3R","CEACAM8","CST7","SIGLEC8","CLC","PRG2","RNASE2","EPX")
ann <- read.delim(gzfile(file.path(rawdir,"GSE234933_MGH_HNSCC_cell_annotation.txt.gz")),
                  stringsAsFactors=FALSE,check.names=FALSE)
stopifnot(!anyDuplicated(ann$sample_barcode))
prot_names <- c("CD66b","CD3","CD14","CD64","CD11b","CD16","CD45","CD326 (EpCam)",
                "Mouse IgG1 isotype control","Mouse IgG2a isotype control","Mouse IgG2b isotype control")
simple_names <- c("CD66b","CD3","CD14","CD64","CD11b","CD16","CD45","EpCAM","IgG1","IgG2a","IgG2b")
audit <- list()
for (f in sort(list.files(file.path(rawdir,"gex_11"),full.names=TRUE))){
  sample <- sub("_gex_raw_counts.rds$","",basename(f))
  pos <- readRDS(file.path(rawdir,paste0("GSE234933_",sample,"_totalseq_raw_counts.rds")))
  rna <- readRDS(f)
  cat(sample,dim(rna),head(rownames(rna),5),head(colnames(rna),2),"\n")
  stopifnot(inherits(rna,"sparseMatrix"),inherits(pos,"sparseMatrix"), !anyDuplicated(colnames(rna)),
            !anyDuplicated(colnames(pos)),!anyDuplicated(rownames(pos)), all(rna@x>=0))
  stopifnot(all(rna@x==round(rna@x)),all(pos@x>=0),all(pos@x==round(pos@x)))
  if(any(rna@x==0)) rna <- drop0(rna)
  idx <- match(colnames(rna),colnames(pos))
  depth <- Matrix::colSums(rna); detected <- diff(rna@p)
  aa <- ann[ann$sample==sample,,drop=FALSE]
  idx_ann <- match(colnames(rna),aa$sample_barcode)
  stopifnot(all(ifn %in% rownames(rna)))
  # Retain a lower-depth audit pool than the prespecified primary analysis.
  keep <- which(!is.na(idx) & ((depth>=20 & detected>=10)|!is.na(idx_ann)))
  lp <- idx[keep]
  rn <- rownames(rna)
  idxg <- match(rnamarkers,rn)
  g <- matrix(0L,nrow=length(keep),ncol=length(rnamarkers),dimnames=list(NULL,rnamarkers))
  g[,!is.na(idxg)]<-t(as.matrix(rna[idxg[!is.na(idxg)],keep,drop=FALSE]))
  z <- matrix(NA_integer_,nrow=length(keep),ncol=length(prot_names),dimnames=list(NULL,simple_names))
  ax<-match(prot_names,rownames(pos))
  z[,!is.na(ax)]<-t(as.matrix(pos[ax[!is.na(ax)],lp,drop=FALSE]))
  d <- data.frame(barcode=colnames(rna)[keep],rna_total=depth[keep],n_genes=detected[keep],
       major=aa$major_state[idx_ann[keep]],minor=aa$minor_state[idx_ann[keep]],annotated=!is.na(idx_ann[keep]),
       g,z,check.names=FALSE,row.names=NULL)
  fileout<-gzfile(file.path(outdir,paste0(sample,"_paired.tsv.gz")),"wt")
  write.table(d,fileout,sep="\t",row.names=FALSE,quote=FALSE,na="");close(fileout)
  rankid <- match(design,rn)
  stopifnot(!anyDuplicated(rn[!is.na(match(rn,design))]))
  ordered <- sparseMatrix(i=integer(),j=integer(),x=numeric(),dims=c(length(design),length(keep)))
  ordered[!is.na(rankid),] <- rna[rankid[!is.na(rankid)],keep,drop=FALSE]
  stopifnot(isTRUE(all.equal(as.numeric(colSums(ordered)),as.numeric(colSums(rna[rankid[!is.na(rankid)],keep,drop=FALSE])))))
  mtxout <- file.path(outdir,paste0(sample,"_identity.mtx"))
  writeMM(ordered,mtxout)
  audit[[sample]] <- data.frame(sample=sample,gex_cols=ncol(rna),adt_cols=ncol(pos),matched_cols=sum(!is.na(idx)),
       source_annotations=nrow(aa),annotations_matching_gex=sum(!is.na(idx_ann)),retained_barcodes=length(keep),
       raw_gene_features=nrow(rna),adt_features=nrow(pos),raw_IFN_features=sum(ifn %in% rn),
       reference_features=sum(!is.na(rankid)),missing_proteins=paste(prot_names[is.na(ax)],collapse="|"),
       missing_reference=paste(design[is.na(rankid)],collapse="|"),all_antibodies=paste(rownames(pos),collapse="|"))
  rm(pos,rna,d,g,z,ordered);gc(verbose=FALSE)
}
write.table(do.call(rbind,audit),file.path(outdir,"barcode_and_panel_qc.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
