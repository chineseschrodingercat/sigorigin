# Independent REML score-equation check, run from the project root.
folder <- file.path("data", "clinical_and_mechanism_audit", "clinical")
cohorts <- read.delim(file.path(folder, "pretreatment_auc_and_paired_differences.tsv"))
expected <- read.delim(file.path(folder, "pretreatment_random_effects.tsv"))
errors <- numeric(nrow(expected))
for (i in seq_len(nrow(expected))) {
  model <- expected[i, ]
  g <- subset(cohorts, measure == model$measure & study != model$omitted_study)
  k <- nrow(g)
  y <- g$value
  v <- g$variance
  transform <- identity
  if (model$model_scale == "logit AUC") {
    v <- v / (y * (1 - y))^2
    y <- qlogis(y)
    transform <- plogis
  }
  score <- function(tau2) {
    w <- 1 / (v + tau2)
    mu <- weighted.mean(y, w)
    sum((w * (y - mu))^2) - sum(w) + sum(w^2) / sum(w)
  }
  tau2 <- if (score(0) <= 0) 0 else uniroot(score, c(0, 100), tol = 1e-13)$root
  w <- 1 / (v + tau2)
  mu <- weighted.mean(y, w)
  mean_var <- max(1, sum(w * (y - mu)^2)/(k - 1)) / sum(w)
  ci <- qt(.975, k - 1) * sqrt(mean_var)
  pi <- qt(.975, k - 2) * sqrt(tau2 + mean_var)
  checked <- transform(c(mu, mu - ci, mu + ci, mu - pi, mu + pi))
  errors[i] <- max(abs(checked - as.numeric(model[1, c("pooled","ci_low","ci_high","pi_low","pi_high")])))
}
stopifnot(nrow(expected) == 40, max(errors) < 5e-7)
cat(sprintf("%d models, maximum absolute difference %.12g\n", length(errors), max(errors)))
