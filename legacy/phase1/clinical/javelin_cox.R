#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(survival))
cmd <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=", "", cmd[grepl("^--file=",cmd)][1])
out <- file.path(dirname(normalizePath(script)), "results")
raw <- read.csv(file.path(out,"JAVELIN_linked_patients.csv"), stringsAsFactors=FALSE)
markers <- c("NeutIFN15","IFNalpha","IFNg6","NeuAbundance")
arms <- c("sunitinib","avelumab_axitinib")
d <- raw[is.finite(raw$PFS_MONTHS) & raw$PFS_MONTHS >= 0 & raw$event %in% c(0,1) &
    complete.cases(raw[,markers]),]
d$arm <- factor(d$arm, levels=arms)
stopifnot(!anyNA(d$arm), !anyDuplicated(d$PATIENT_ID))
for (m in markers) {
  d[[m]] <- as.numeric(scale(d[[m]]))
  for (a in arms) d[[paste(m,a,sep="__")]] <- d[[m]]*as.numeric(d$arm==a)
}
d$age10 <- d$AGE/10
d$sex <- factor(d$SEX, levels=c("F","M"))
d$pdl1_positive <- ifelse(d$PDL1FL %in% c("Y","N"), as.integer(d$PDL1FL=="Y"), NA_integer_)
clinical <- c("age10","sex","pdl1_positive")
adjusted <- d[complete.cases(d[,clinical]),]
slopes <- function(m) as.vector(outer(m,arms,paste,sep="__"))
fit <- function(variables,data) {
  f <- reformulate(c("strata(arm)",variables),response="Surv(PFS_MONTHS,event)")
  coxph(f,data=data,ties="efron",x=TRUE,model=TRUE)
}
test <- function(sm,bg,name) {
  stat <- 2*(as.numeric(logLik(bg))-as.numeric(logLik(sm)))
  df <- length(coef(bg))-length(coef(sm))
  data.frame(comparison=name,n=bg$n,events=bg$nevent,lr=stat,df=df,p=pchisq(stat,df,lower.tail=FALSE))
}
effects <- function(bg,marker,context) {
  beta <- coef(bg); cov <- vcov(bg)
  stopifnot(all(is.finite(beta)))
  spec <- list("sunitinib"=c(1,0),"avelumab_axitinib"=c(0,1),"combination_vs_sunitinib"=c(-1,1))
  records <- lapply(names(spec),function(name) {
    v <- setNames(rep(0,length(beta)),names(beta))
    v[slopes(marker)] <- spec[[name]]
    loghr <- unname(sum(v*beta)); se <- sqrt(as.numeric(t(v)%*%cov%*%v))
    data.frame(model=context,marker=marker,estimate_for=name,n=bg$n,events=bg$nevent,
      HR=exp(loghr),low=exp(loghr-qnorm(.975)*se),high=exp(loghr+qnorm(.975)*se),
      p=2*pnorm(-abs(loghr/se)))
  })
  do.call(rbind,records)
}
ph <- function(model,label) {
  z <- cox.zph(model,transform="km")$table
  data.frame(model=label,term=rownames(z),chisq=z[,"chisq"],df=z[,"df"],p=z[,"p"],row.names=NULL)
}
tests <- list(); eff <- list(); diag <- list()
for (m in markers) {
  common <- fit(m,d)
  arm_fit <- fit(slopes(m),d)
  tests[[m]] <- test(common,arm_fit,paste0("interaction_",m))
  eff[[m]] <- effects(arm_fit,m,"standalone")
  diag[[m]] <- ph(arm_fit,m)
}
refs <- slopes(markers[-1])
ref <- fit(refs,d)
common <- fit(c(refs,"NeutIFN15"),d)
joint <- fit(c(refs,slopes("NeutIFN15")),d)
tests[["two_df"]] <- test(ref,joint,"any_increment_above_three_references")
tests[["one_df"]] <- test(common,joint,"interaction_above_three_references")
eff[["joint"]] <- effects(joint,"NeutIFN15","adjusted_for_reference_slopes")
diag[["joint"]] <- ph(joint,"four_scores")
common_adjusted <- fit(c("NeutIFN15",clinical),adjusted)
arm_adjusted <- fit(c(slopes("NeutIFN15"),clinical),adjusted)
tests[["clinical"]] <- test(common_adjusted,arm_adjusted,"interaction_adjusted_age_sex_PDL1")
eff[["clinical"]] <- effects(arm_adjusted,"NeutIFN15","adjusted_for_age_sex_PDL1")
diag[["clinical"]] <- ph(arm_adjusted,"clinical_sensitivity")
alltests <- do.call(rbind,tests)
alleffects <- do.call(rbind,eff)
write.csv(alltests,file.path(out,"PFS_tests.csv"),row.names=FALSE)
write.csv(alleffects,file.path(out,"PFS_effects.csv"),row.names=FALSE)
write.csv(do.call(rbind,diag),file.path(out,"PFS_PH_diagnostics.csv"),row.names=FALSE)
# Author's disjoint 26-gene score and published pooled-median cutoff serve only as endpoint/key controls.
ctrl <- read.csv(file.path(out,"original_signature_control.csv"),stringsAsFactors=FALSE)
ctrl$high <- as.numeric(ctrl$original_26_gene_score>=median(ctrl$original_26_gene_score))
cresults <- do.call(rbind,lapply(unique(ctrl$TRT01P),function(a) {
  patients <- ctrl[ctrl$TRT01P==a,]
  ff <- coxph(Surv(PFS_P,event)~high,data=patients,ties="efron")
  data.frame(arm=a,n=nrow(patients),events=sum(patients$event),hr=exp(coef(ff)),
             low=exp(confint(ff)[1]),high=exp(confint(ff)[2]))
}))
write.csv(cresults,file.path(out,"published_26_gene_control.csv"),row.names=FALSE)
stats <- do.call(rbind,lapply(arms,function(a) {
  patients <- d[d$arm==a,]
  km <- survfit(Surv(PFS_MONTHS,event)~1,data=patients)
  tab <- summary(km,rmean=12)$table
  data.frame(arm=a,n=nrow(patients),events=sum(patients$event),censored=sum(1-patients$event),
             at_risk_12=sum(patients$PFS_MONTHS>=12),median_PFS=tab["median"],RMST_12_months=tab["rmean"])
}))
write.csv(stats,file.path(out,"arm_followup.csv"),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(out,"R_sessionInfo.txt"))
print(alltests,digits=4,row.names=FALSE)
print(alleffects[alleffects$marker=="NeutIFN15",],digits=4,row.names=FALSE)
print(cresults,digits=4,row.names=FALSE)
