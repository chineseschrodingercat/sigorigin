suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=", "", args[grepl("^--file=",args)][1])
root <- normalizePath(file.path(dirname(script),"../.."))
out <- file.path(root,"phase6/results")
scores <- read.delim(file.path(out,"JAVELIN_scores.tsv"))
raw <- read.csv(file.path(root,"phase1/clinical/results/JAVELIN_linked_patients.csv"))
d <- merge(raw,scores,by.x="PATIENT_ID",by.y="sample",suffixes=c("_rank",""))
d <- d[is.finite(d$PFS_MONTHS)&d$PFS_MONTHS>=0&d$event %in% c(0,1),]
stopifnot(nrow(d)==726,!anyDuplicated(d$PATIENT_ID))
d$arm <- factor(d$arm,levels=c("sunitinib","avelumab_axitinib"))
marker <- "Neut_IFN15"
refs <- list(standalone=character(),three_references=c("IFNalpha","IFNg_6","NeuAbundance"),Benci=c("ISG_RS","IFNG_GS"),Benci_original=c("ISG_RS_metagene","IFNG_GS_metagene"))
for (m in unique(c(marker,unlist(refs)))){
 d[[m]]<-as.numeric(scale(d[[m]]))
 for(i in 1:2)d[[paste0(m,i)]]<-d[[m]]*as.numeric(d$arm==levels(d$arm)[i])
}
fit <- function(x) coxph(reformulate(c("strata(arm)",x),response="Surv(PFS_MONTHS,event)"),data=d,ties="efron",x=TRUE)
lr <- function(x,y) as.numeric(2*(logLik(y)-logLik(x)))
r<-list();ph<-list()
for (ctx in names(refs)){
 base<-unlist(lapply(refs[[ctx]],function(m) paste0(m,1:2)))
 f0<-fit(base); fc<-fit(c(base,marker)); f1<-fit(c(base,paste0(marker,1:2)))
 v<-setNames(rep(0,length(coef(f1))),names(coef(f1))); v[paste0(marker,1:2)]<-c(-1,1)
 b<-sum(coef(f1)*v);se<-sqrt(drop(t(v)%*%vcov(f1)%*%v))
 r[[ctx]]<-data.frame(model=ctx,n=nrow(d),events=sum(d$event),HR=exp(b),lower=exp(b-1.96*se),upper=exp(b+1.96*se),P_interaction=pchisq(lr(fc,f1),1,lower.tail=FALSE),P_increment=pchisq(lr(f0,f1),2,lower.tail=FALSE))
 z<-cox.zph(f1)$table;ph[[ctx]]<-data.frame(model=ctx,term=rownames(z),z,row.names=NULL)
}
r<-do.call(rbind,r);write.table(r,file.path(out,"JAVELIN_GSVA_interactions.tsv"),row.names=FALSE,sep="\t",quote=FALSE);write.table(do.call(rbind,ph),file.path(out,"JAVELIN_PH.tsv"),row.names=FALSE,sep="\t",quote=FALSE);print(r)
