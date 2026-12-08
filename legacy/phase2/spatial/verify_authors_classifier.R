suppressPackageStartupMessages(library(Matrix))
base<-if(length(commandArgs(trailingOnly=TRUE)))commandArgs(trailingOnly=TRUE)[[1]]else getwd()
dyn.load(file.path(base,"sources",paste0("ct_prob1_bolli",.Platform$dynlib.ext)))
source(file.path(base,"sources","scalpi_ctmodels_ascii.R"),encoding="ASCII")
source(file.path(base,"sources","scalpi_ctfilter.R"),encoding="UTF-8")
set.seed(20261122);results<-list()
for(sample in c("HN31TS","HN68","HN75")){
  y<-readRDS(file.path(base,"data","gex_11",paste0(sample,"_gex_raw_counts.rds")))
  z<-readRDS(file.path(base,"data",paste0("GSE234933_",sample,"_totalseq_raw_counts.rds")))
  ix<-which(diff(y@p)>50 & colnames(y)%in%colnames(z))
  y<-y[,sample(ix,min(50L,length(ix)))]
  mod<-ctmodels$zi0
  x<-sapply(mod$modules[-1],function(gs) Matrix::colMeans(log1p(y[intersect(rownames(y),gs),,drop=FALSE]/mod$tau)))
  fit<-cbind(1,x)%*%mod$beta
  pro<-t(apply(fit,1,function(v) exp(v-max(v))/sum(exp(v-max(v)))))
  a<-ct_prob("zi0",y)
  err<-max(abs(pro-a$prob));agree<-all(colnames(pro)[max.col(pro,ties.method="first")]==a$ctype_max)
  stopifnot(err<1e-10,agree)
  results[[sample]]<-data.frame(sample=sample,cells=ncol(y),max_abs_probability_difference=err,all_labels_identical=agree)
}
write.table(do.call(rbind,results),file.path(base,"results","Bolli_native_numeric_check.tsv"),sep="\t",row.names=FALSE,quote=FALSE)
