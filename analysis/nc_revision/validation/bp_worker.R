# Single-cohort worker for official BayesPrism 2.2.3 (n.cores=1 avoids Windows snowfall socket hang!)
args <- commandArgs(trailingOnly = TRUE)
tag <- args[[1]]
seed <- as.integer(args[[2]])
stopifnot(tag %in% c('CRC','NSCLC_Salcher','BRCA24'))
marker <- file.path(getwd(),'evidence/matched_bp',paste0(tag,'_',seed,'.ok'))
if (file.exists(marker)) stop("Fit already complete. Use a fresh output directory to refit.")
stopifnot(as.character(packageVersion('BayesPrism'))=='2.2.3')
set.seed(seed)
suppressWarnings(suppressPackageStartupMessages({
  library(BayesPrism)
  library(data.table)
}))

in_dir  <- normalizePath("evidence/matched_bp/bp_inputs", winslash = "/")
out_dir <- normalizePath(file.path("evidence/matched_bp",paste0("seed_",seed)), winslash = "/", mustWork = FALSE)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

t0 <- proc.time()[["elapsed"]]
cat(sprintf("[%s] Loading inputs...\n", tag))
df_mix  <- fread(file.path(in_dir, paste0(tag, "_mixture.tsv")), data.table = FALSE)
rownames(df_mix) <- df_mix[[1]]; df_mix[[1]] <- NULL
mix_mat <- as.matrix(df_mix); storage.mode(mix_mat) <- "double"

df_ref  <- fread(file.path(in_dir, paste0(tag, "_ref_gep.tsv")), data.table = FALSE)
rownames(df_ref) <- df_ref[[1]]; df_ref[[1]] <- NULL
ref_mat <- as.matrix(df_ref); storage.mode(ref_mat) <- "double"

df_meta <- fread(file.path(in_dir, paste0(tag, "_ref_meta.tsv")), data.table = FALSE)

cat(sprintf("[%s] Running official BayesPrism 2.2.3 (n.cores=1, update.gibbs=TRUE) on mix=%dx%d, states=%d...\n",
            tag, nrow(mix_mat), ncol(mix_mat), nrow(ref_mat)))

myPrism <- new.prism(
  reference = ref_mat,
  mixture = mix_mat,
  input.type = "GEP",
  cell.type.labels = df_meta$cell_type,
  cell.state.labels = df_meta$cell_state,
  key = "epithelial",
  outlier.cut = 0.01,
  outlier.fraction = 0.1
)

# Official BayesPrism 2.2.3 default chain (chain.length=1000, burn.in=500, thinning=2, update.gibbs=TRUE)
stopifnot(as.character(packageVersion("BayesPrism"))=="2.2.3")
stopifnot(identical(as.character(df_meta$cell_state),row.names(ref_mat)))
fwrite(as.data.table(myPrism@mixture,keep.rownames="patient"),file.path(out_dir,paste0(tag,"_actual_input.tsv.gz")),sep="\t")
bp.res <- run.prism(prism = myPrism,n.cores=1,update.gibbs=TRUE,gibbs.control=list(seed=seed, chain.length=1000, burn.in=500,thinning=2))
print(bp.res@control_param)

th_init  <- get.fraction(bp.res, which.theta = "first", state.or.type = "type")
th_final <- get.fraction(bp.res, which.theta = "final", state.or.type = "type")
write.table(cbind(patient = rownames(th_init), as.data.frame(th_init)),
            file.path(out_dir, paste0(tag, "_theta_init.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(cbind(patient = rownames(th_final), as.data.frame(th_final)),
            file.path(out_dir, paste0(tag, "_theta_final.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)

ctypes <- colnames(th_final)
for (ct in ctypes) {
  Z_ct <- get.exp(bp.res, state.or.type = "type", cell.name = ct)
  dt_z <- as.data.table(Z_ct, keep.rownames = "patient")
  fwrite(dt_z, file.path(out_dir, paste0(tag, "_Zinit_", ct, ".tsv.gz")), sep = "\t")
}

psi_env <- bp.res@reference.update@psi_env
dt_psi <- as.data.table(psi_env, keep.rownames = "cell_type")
fwrite(dt_psi, file.path(out_dir, paste0(tag, "_psi_env_updated.tsv.gz")), sep = "\t")

dt_elapsed <- proc.time()[["elapsed"]] - t0
cat(sprintf("[%s] DONE in %.1fs | genes_after_qc=%d | mean_final_epi=%.3f\n",
            tag, dt_elapsed, ncol(Z_ct), mean(th_final[, "epithelial"])))

writeLines(as.character(seed),marker)
