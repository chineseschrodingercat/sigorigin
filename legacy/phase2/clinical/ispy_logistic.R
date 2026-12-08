#!/usr/bin/env Rscript
cmd <- commandArgs(trailingOnly=FALSE)
script <- sub("^--file=","",cmd[grepl("^--file=",cmd)][1])
out <- file.path(dirname(normalizePath(script)),"results")
d <- read.csv(file.path(out,"GSE194040_linked_248.csv"),stringsAsFactors=FALSE)
names4 <- c("NeutIFN15","IFNalpha","IFNg6","NeuAbundance")
stopifnot(!anyDuplicated(d$ID), nrow(d)==248, !anyNA(d[,names4]))
d$tx <- as.numeric(d$treatment)
d$txHR <- d$tx*d$hr
d$txMP <- d$tx*d$mp
for (m in names4) {
  d[[m]] <- as.numeric(scale(d[[m]]))
  d[[paste0(m,"_tx")]] <- d[[m]]*d$tx
}
d$NHR <- d$NeutIFN15*d$hr
d$NHRtx <- d$NHR*d$tx
base <- c("tx","hr","mp","txHR","txMP")
fit <- function(vars,data) {
  obj <- glm(reformulate(vars,response="pcr"),data=data,family=binomial(),x=TRUE)
  if (!obj$converged || anyNA(coef(obj)) || obj$rank!=length(coef(obj))) {
    stop("Convergence or rank failure in prespecified model: ",paste(vars,collapse=","))
  }
  obj
}
lrt <- function(a,b,model,test) {
  stat <- deviance(a)-deviance(b)
  degrees <- b$rank-a$rank
  data.frame(model=model,test=test,n=nobs(b),pCR=sum(b$y),lr=stat,df=degrees,
    p=pchisq(stat,degrees,lower.tail=FALSE),
    max_abs_beta=max(abs(coef(b))),min_probability=min(fitted(b)),max_probability=max(fitted(b)),
    design_rank=b$rank,parameters=length(coef(b)),converged=b$converged)
}
effect <- function(model,m,scope,name,coefs) {
  v <- setNames(rep(0,length(coef(model))),names(coef(model)))
  v[coefs] <- 1
  beta <- sum(coef(model)*v);se <- sqrt(as.numeric(t(v)%*%vcov(model)%*%v))
  data.frame(scope=scope,marker=m,estimate=name,n=nobs(model),OR=exp(beta),
    low=exp(beta-qnorm(.975)*se),high=exp(beta+qnorm(.975)*se),p=2*pnorm(-abs(beta/se)))
}
effects <- function(m,model,scope) {
  tx <- paste0(m,"_tx")
  rbind(effect(model,m,scope,"chemotherapy_score_slope",m),
        effect(model,m,scope,"pembro_plus_chemotherapy_score_slope",c(m,tx)),
        effect(model,m,scope,"OR_ratio_pembro_vs_chemotherapy",tx))
}
T <- list();E <- list()
do_single <- function(m,data,scope,struct=base) {
  txname <- paste0(m,"_tx")
  a <- fit(c(struct,m),data)
  b <- fit(c(struct,m,txname),data)
  list(t=lrt(a,b,scope,"marker_by_treatment"),e=effects(m,b,scope))
}
for (m in names4) {
  dd <- if (m=="IFNg6") d[d$IFNg6_measured==6,] else d
  scope <- paste0("one_marker_",m)
  r <- do_single(m,dd,scope);T[[scope]] <- r$t;E[[scope]] <- r$e
}
refs <- unlist(lapply(names4[-1],function(m)c(m,paste0(m,"_tx"))),use.names=FALSE)
for (complete in c(TRUE,FALSE)) {
  dd <- if (complete) d[d$IFNg6_measured==6,] else d
  scope <- if (complete) "joint_6_of_6_IFNg" else "joint_allow_5_of_6_IFNg"
  ref <- fit(c(base,refs),dd)
  jointmain <- fit(c(base,refs,"NeutIFN15"),dd)
  joint <- fit(c(base,refs,"NeutIFN15","NeutIFN15_tx"),dd)
  T[[paste0(scope,"_any")]] <- lrt(ref,joint,scope,"any_increment_2df")
  T[[paste0(scope,"_interaction")]] <- lrt(jointmain,joint,scope,"conditional_interaction")
  E[[scope]] <- effects("NeutIFN15",joint,scope)
}
subgroups <- list(
    "HR_negative"=d[d$hr==0,], "HR_positive"=d[d$hr==1,],
    "same_platform_GPL20078"=d[d$platform=="GPL20078",],
    "same_platform_and_linear_batch"=d[d$platform=="GPL20078" & d$batch_adjustment=="Linear Adjustment Factor",])
for (scope in names(subgroups)) {
  structure <- if (scope %in% c("HR_negative","HR_positive")) c("tx","mp") else base
  r <- do_single("NeutIFN15",subgroups[[scope]],scope,structure)
  T[[scope]] <- r$t;E[[scope]] <- r$e
}
hrmain <- fit(c(base,"NeutIFN15","NeutIFN15_tx","NHR"),d)
heterogeneous <- fit(c(base,"NeutIFN15","NeutIFN15_tx","NHR","NHRtx"),d)
T[["threeway"]] <- lrt(hrmain,heterogeneous,"heterogeneity_by_HR","marker_by_treatment_by_HR")
E[["threeway"]] <- effect(heterogeneous,"NeutIFN15","heterogeneity_by_HR","ratio_of_interactions_HR_positive_vs_negative","NHRtx")
id <- "962664"
stopifnot(sum(d$ID==id)==1,d$pcr[d$ID==id]==1,d$tx[d$ID==id]==0)
alternate <- d;alternate$pcr[alternate$ID==id] <- 0
variants <- list("Wolf_pCR_alternate"=alternate, "exclude_one_discordant_patient"=d[d$ID!=id,])
for (scope in names(variants)) {
  r <- do_single("NeutIFN15",variants[[scope]],scope)
  T[[scope]] <- r$t;E[[scope]] <- r$e
}
ot <- do.call(rbind,T);oe <- do.call(rbind,E)
write.csv(ot,file.path(out,"pCR_likelihood_tests.csv"),row.names=FALSE)
write.csv(oe,file.path(out,"pCR_effects.csv"),row.names=FALSE)
capture.output(sessionInfo(),file=file.path(out,"R_sessionInfo.txt"))
print(ot[,c("model","test","n","pCR","lr","df","p")],digits=4,row.names=FALSE)
print(oe[oe$estimate=="OR_ratio_pembro_vs_chemotherapy",c("scope","n","OR","low","high")],digits=4,row.names=FALSE)
