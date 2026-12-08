suppressPackageStartupMessages(library(survival))
cmd <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=","",cmd[grepl("^--file=",cmd)][1])
root <- normalizePath(file.path(dirname(script),"../.."))
out <- file.path(root,"phase7/results")
s <- read.delim(file.path(out,"JAVELIN_partition_scores.tsv"))
d0 <- read.csv(file.path(root,"phase1/clinical/results/JAVELIN_linked_patients.csv"))
d <- merge(d0,s,by.x="PATIENT_ID",by.y="sample",suffixes=c("_v2",""))
d$arm <- factor(d$arm,levels=c("sunitinib","avelumab_axitinib"))
stopifnot(nrow(d)==726,all(is.finite(d$PFS_MONTHS)),sum(d$event)==358)
ref <- c("ISG_RS","IFNG_GS","ISG_RS_z","IFNG_GS_z","IFNalpha","IFNg_6","NeuAbundance")
markers <- c("Neut_IFN15","epithelial_leaning","myeloid_leaning","CRC_screen")
for(m in unique(c(ref,markers))){
 d[[m]]<-as.numeric(scale(d[[m]]))
 for(i in 1:2) d[[paste0(m,"_",i)]]<-d[[m]]*(as.integer(d$arm)==i)
}
reg <- function(x) coxph(reformulate(c("strata(arm)",x),response="Surv(PFS_MONTHS,event)"),data=d,ties="efron",x=TRUE)
slope <- function(ms) unlist(lapply(ms,function(m)paste0(m,"_",1:2)))
refs <- list(no_reference=character(),both_GSVA=c("ISG_RS","IFNG_GS"),ISGRS_z_only=c("ISG_RS_z","IFNG_GS"),IFNGGS_z_only=c("ISG_RS","IFNG_GS_z"),both_z=c("ISG_RS_z","IFNG_GS_z"),three=c("IFNalpha","IFNg_6","NeuAbundance"))
rows <- list()
for (context in names(refs)){
 rr<-refs[[context]];base<-slope(rr)
 for(m in markers){
  f0<-reg(base);fcommon<-reg(c(base,m));f<-reg(c(base,slope(m)))
  v<-setNames(rep(0,length(coef(f))),names(coef(f)));v[slope(m)]<-c(-1,1)
  b<-sum(v*coef(f));se<-sqrt(drop(t(v)%*%vcov(f)%*%v))
  lr<-function(a,b)2*as.numeric(logLik(b)-logLik(a))
  frac<-if(length(rr))sd(residuals(lm(reformulate(rr,m),data=d))) else 1
  rows[[length(rows)+1]]<-data.frame(comparator=context,marker=m,residual_SD=frac,ratio=exp(b),lower=exp(b-1.96*se),upper=exp(b+1.96*se),p_interaction=pchisq(lr(fcommon,f),1,lower.tail=FALSE),p_increment=pchisq(lr(f0,f),2,lower.tail=FALSE))
 }
}
res<-do.call(rbind,rows);write.table(res,file.path(out,"JAVELIN_partition_models.tsv"),row.names=FALSE,sep="\t",quote=FALSE);print(subset(res,marker=="Neut_IFN15" | (marker=="CRC_screen" & comparator=="no_reference")))
