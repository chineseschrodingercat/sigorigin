args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args)) args[[1]] else normalizePath(".")
raw <- file.path(root,"data","clinical_reanalysis","raw")
load(file.path(raw,"ios.Rdata"))
for(i in c("Hugo_SKCM_pre_aPD1","Van_SKCM_pre_aPD1","Kim_GC_pre_aPD1","Gide_SKCM_pre_combo","Bruan_RCC_pre_aPD1_combo_tpm","Riaz_SKCM_pre_aPD1_combo")){
  d <- ios[[i]]
  write.table(d[,c("ID","response","BOR")],file.path(raw,paste0(i,"_keys.tsv")),sep="\t",row.names=FALSE,quote=FALSE)
  if(startsWith(i,"Van_")){
    x <- as.matrix(d[,-(1:7)])
    stopifnot(!anyDuplicated(colnames(x)),!anyDuplicated(d$ID))
    rownames(x) <- d$ID
    out <- gzfile(file.path(raw,"Van_Zhang_logexpr.tsv.gz"), "wt")
    write.table(t(x),out,sep="\t",quote=FALSE,col.names=NA)
    close(out)
  }
}
