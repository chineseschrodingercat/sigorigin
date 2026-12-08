suppressPackageStartupMessages(library(Matrix))
args<-commandArgs(trailingOnly=TRUE);base<-if(length(args))args[[1]]else getwd()
Sys.setenv(OMP_NUM_THREADS="3",OMP_SCHEDULE="static")
dyn.load(file.path(base,"sources",paste0("ct_prob1_bolli",.Platform$dynlib.ext)))
source(file.path(base,"sources","scalpi_ctmodels_ascii.R"),encoding="ASCII")
source(file.path(base,"sources","scalpi_ctfilter.R"),encoding="UTF-8")
for(f in list.files(file.path(base,"data","gex_11"),pattern="rds$",full.names=TRUE)){
  sample<-sub("_gex_raw_counts.rds$","",basename(f))
  d<-readRDS(f)
  z<-readRDS(file.path(base,"data",paste0("GSE234933_",sample,"_totalseq_raw_counts.rds")))
  # Published probability is computed separately for each barcode. The strict
  # ndet cutoff commutes with its calculation and avoids evaluating empty droplets.
  idx<-which(diff(d@p)>50 & colnames(d)%in%colnames(z))
  a<-ct_prob("zi0",d[,idx,drop=FALSE])
  stopifnot(identical(as.character(rownames(a)),as.character(colnames(d)[idx])),
            all(a$ndet>50),all(abs(rowSums(a$prob)-1)<1e-7),all(a$prob_max>=0),all(a$prob_max<=1))
  out<-data.frame(barcode=rownames(a),prob_max=a$prob_max,ctype_max=a$ctype_max,
                  gene_detection=a$ndet,bolli_fig1d=a$prob_max>.95,
                  stringsAsFactors=FALSE)
  fh<-gzfile(file.path(base,"compact",paste0(sample,"_bolli_calls.tsv.gz")),"wt")
  write.table(out,fh,sep="\t",quote=FALSE,row.names=FALSE);close(fh)
  cat(sample,"raw >50 genes and matched",nrow(out),"Figure 1D",sum(out$bolli_fig1d),"\n")
}
