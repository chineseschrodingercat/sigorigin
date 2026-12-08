suppressPackageStartupMessages(library(GSVA))
stopifnot(as.character(packageVersion("GSVA")) == "1.47.3")
args <- commandArgs(trailingOnly=TRUE)
score <- function(x, sets) {
  gsva(x, sets, method="gsva", kcdf="Gaussian", min.sz=1, max.sz=Inf,
       tau=1, mx.diff=TRUE, abs.ranking=FALSE, parallel.sz=1, verbose=FALSE)
}
if (identical(args, "--smoke")) {
  set.seed(17)
  x <- matrix(rnorm(400), 40, dimnames=list(paste0("g",1:40),paste0("p",1:10)))
  set <- list(control=rownames(x)[1:6])
  ans <- score(x,set)
  stopifnot(identical(dim(ans),c(1L,10L)), identical(colnames(ans),colnames(x)),all(is.finite(ans)))
  quit(status=0)
}
x <- as.matrix(read.delim("/job/expression.tsv", row.names=1, check.names=FALSE))
sets <- strsplit(readLines("/job/sets.tsv"), "\t",fixed=TRUE)
sets <- setNames(lapply(sets,function(x)x[-1]), vapply(sets,`[`,character(1),1))
ans <- score(x,sets)
stopifnot(identical(colnames(ans),colnames(x)),setequal(rownames(ans),names(sets)),all(is.finite(ans)))
write.table(data.frame(sample=colnames(ans),t(ans),check.names=FALSE),"/job/scores.tsv",
  sep="\t",row.names=FALSE,quote=FALSE)
writeLines(capture.output(sessionInfo()),"/job/scorer_session.txt")
