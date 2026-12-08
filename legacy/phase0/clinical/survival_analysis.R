#!/usr/bin/env Rscript
# Outcome-blind gene scores are provided by analyze.py. Baseline hazards vary by regimen.
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=", "", args[grepl("^--file=",args)][1])
root <- dirname(normalizePath(script))
out <- file.path(root, "results")
d <- read.csv(file.path(out,"IMmotion150_linked_patients.csv"), stringsAsFactors=FALSE)
d$arm <- factor(d$arm, levels=c("sunitinib", "atezo", "atezo_bev"))
stopifnot(!anyNA(d$arm), !anyDuplicated(d$PATIENT_ID))
markers <- c("NeutIFN15","IFNalpha","IFNg6","NeuAbundance")
for (m in markers) {
  d[[m]] <- as.numeric(scale(d[[m]]))
  for (arm in levels(d$arm)) {
    d[[paste(m,arm,sep="__")]] <- d[[m]]*as.numeric(d$arm==arm)
  }
}
slopes <- function(m) as.vector(outer(m,levels(d$arm),paste,sep="__"))
fit <- function(terms) {
  f <- reformulate(c("strata(arm)",terms),response="Surv(PFS_MONTHS,event)")
  coxph(f,data=d,ties="efron",x=TRUE,model=TRUE)
}
compare <- function(small,big,label) {
  statistic <- 2*(as.numeric(logLik(big))-as.numeric(logLik(small)))
  df <- length(coef(big))-length(coef(small))
  data.frame(comparison=label,n=nrow(d),events=sum(d$event),chi2=statistic,df=df,p=pchisq(statistic,df,lower.tail=FALSE))
}
effect <- function(m,model,arm,covarm=NULL,context="standalone") {
  labels <- names(coef(model))
  v <- rep(0,length(labels))
  v[match(paste(m,arm,sep="__"),labels)] <- 1
  label <- "within_arm_HR_per_pooled_SD"
  if (!is.null(covarm)) {
    v[match(paste(m,covarm,sep="__"),labels)] <- -1
    label <- "ratio_of_slopes_to_sunitinib"
  }
  beta <- sum(v*coef(model))
  se <- sqrt(as.numeric(t(v)%*%vcov(model)%*%v))
  data.frame(model=context,score=m,arm=arm,contrast=label,HR=exp(beta),
             HR_low=exp(beta-qnorm(.975)*se),HR_high=exp(beta+qnorm(.975)*se),
             p=2*pnorm(-abs(beta/se)))
}
effects_for <- function(m,model,context) {
  rows <- lapply(levels(d$arm),function(a) effect(m,model,a,context=context))
  ratios <- lapply(levels(d$arm)[-1],function(a) effect(m,model,a,"sunitinib",context))
  do.call(rbind,c(rows,ratios))
}
diagnostics <- function(model,label) {
  z <- cox.zph(model,transform="km")$table
  data.frame(model=label,term=rownames(z),chisq=z[,"chisq"],df=z[,"df"],p=z[,"p"],
             row.names=NULL)
}
tests <- list()
efs <- list()
ph <- list()
for (m in markers) {
  common <- fit(m)
  specific <- fit(slopes(m))
  tests[[m]] <- compare(common,specific,paste0(m,"_2df_interaction"))
  efs[[m]] <- effects_for(m,specific,"standalone")
  ph[[m]] <- diagnostics(specific,m)
}
reference_terms <- slopes(markers[-1])
reference <- fit(reference_terms)
with_common <- fit(c(reference_terms,"NeutIFN15"))
with_arm <- fit(c(reference_terms,slopes("NeutIFN15")))
tests[["conditional_3df"]] <- compare(reference,with_arm,"NeutIFN15_any_increment_above_IFNalpha_IFNg6_abundance")
tests[["conditional_2df"]] <- compare(with_common,with_arm,"NeutIFN15_2df_interaction_above_IFNalpha_IFNg6_abundance")
efs[["conditional"]] <- effects_for("NeutIFN15",with_arm,"adjusted_for_arm_specific_IFNalpha_IFNg6_abundance")
ph[["conditional"]] <- diagnostics(with_arm,"joint_model")
tests <- do.call(rbind,tests)
effects <- do.call(rbind,efs)
write.csv(tests,file.path(out,"PFS_likelihood_tests.csv"),row.names=FALSE)
write.csv(effects,file.path(out,"PFS_effects.csv"),row.names=FALSE)
write.csv(do.call(rbind,ph),file.path(out,"PFS_PH_diagnostics.csv"),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(out,"R_sessionInfo.txt"))
stopifnot(all(is.finite(effects$HR)),all(tests$chi2>=0))
print(tests,digits=4,row.names=FALSE)
print(effects[effects$score=="NeutIFN15",],digits=4,row.names=FALSE)
