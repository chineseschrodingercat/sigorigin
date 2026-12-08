#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=FALSE)
script <- sub('^--file=', '', args[grepl('^--file=',args)][1])
out <- file.path(dirname(normalizePath(script)), 'results')
d <- read.csv(file.path(out,'GSE194040_linked_248.csv'))
flags <- read.csv(file.path(out,'ACRIN_historical_membership.csv'))
stopifnot(!anyDuplicated(d$ID), !anyDuplicated(flags$ID), setequal(d$ID,flags$ID))
d$marker <- as.numeric(scale(d$NeutIFN15))
d <- d[!as.logical(flags$confirmed_prerandomization_period[match(d$ID,flags$ID)]),]
full <- glm(pcr ~ treatment * hr + treatment * mp + treatment * marker, data=d, family=binomial())
reduced <- update(full, . ~ . - treatment:marker)
stopifnot(full$converged, full$rank == length(coef(full)))
term <- 'treatment:marker'; beta <- coef(full)[[term]]; se <- sqrt(vcov(full)[term,term]); lr <- deviance(reduced)-deviance(full)
summary_row <- data.frame(comparison='removed_ACRIN_confirmed_early_controls', n=nrow(d),
    controls=sum(d$treatment==0),control_pCR=sum(d$pcr[d$treatment==0]), pembro=sum(d$treatment==1),
    pembro_pCR=sum(d$pcr[d$treatment==1]), OR_ratio=exp(beta), low=exp(beta-qnorm(.975)*se),
    high=exp(beta+qnorm(.975)*se),LR=lr,df=1,p=pchisq(lr,1,lower.tail=FALSE))
write.csv(summary_row,file.path(out,'ACRIN_exclusion_result.csv'),row.names=FALSE)
print(summary_row,row.names=FALSE)
