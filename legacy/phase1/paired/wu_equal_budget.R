library(Matrix)
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=2) stop("Pass the external_blood_tumor input and paired output directories")
input <- args[1]
output <- args[2]
source_file <- function(name) file.path(input,name)

access <- new.env()
meta_key <- load(source_file("wu_inputs/PCneu_metadata.rda"), envir=access)
mat_key <- load(source_file("wu_inputs/NEU_exprmat.rda"), envir=access)
obs <- get(meta_key,envir=access)
x <- get(mat_key,envir=access)
stopifnot(inherits(x,"dgCMatrix"), length(meta_key)==1L, length(mat_key)==1L)
people <- read.csv(source_file("Wu_patient_IFN15_differences.csv"))
ids <- read.csv(source_file("Wu_patient_compartment_library_keys.csv"))
panel <- strsplit("IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6"," ")[[1]]
main <- people[people$protocol=="main_CD66b" & people$min_side>=20,]
stopifnot(nrow(main)==17L, !anyDuplicated(main$patient), all(panel %in% rownames(x)))
samples <- list()
for(i in seq_len(nrow(main))) for(tissue in c("Circulating","Cancer")) {
    key <- ids$clinical_patient==main$patient[i] & ids$protocol=="main_CD66b" & ids$type==tissue
    keep <- which(as.character(obs$orig.ident) %in% ids$orig.ident[key] &
                 as.character(obs$type)==tissue & as.character(obs$dataid)=="PC")
    expected <- if(tissue=="Circulating") main$n_cells_blood[i] else main$n_cells_tumor[i]
    stopifnot(length(keep)==expected)
    idx <- match(rownames(obs)[keep], colnames(x))
    stopifnot(!anyNA(idx))
    samples[[paste(main$patient[i],tissue,sep="/")]] <- list(panel=as.matrix(x[panel,idx,drop=FALSE]),
                                                            depth=obs$nCount_RNA[keep])
}
rm(x,obs,access)

score <- function(count,depth) colMeans(log2(1+sweep(count,2,depth,"/")*1e6))

draw_counts <- function(observed,totals,budget) {
    result <- array(0,dim=dim(observed))
    remain <- totals
    remaining_budget <- matrix(budget,nrow=nrow(totals),ncol=ncol(totals))
    for(gene in seq_len(dim(observed)[1])){
        hits <- observed[gene,,]
        chosen <- matrix(rhyper(length(hits),hits,remain-hits,remaining_budget),nrow=nrow(totals))
        result[gene,,] <- chosen
        remain <- remain-hits
        remaining_budget <- remaining_budget-chosen
    }
    result
}

run <- function(n){
    ids_in <- main$patient[main$min_side>=n]
    selected <- as.vector(t(outer(ids_in,c("Circulating","Cancer"),paste,sep="/")))
    replicates <- 1500L
    observed <- array(0L,dim=c(length(panel),replicates,length(selected)))
    depths <- matrix(0,nrow=replicates,ncol=length(selected))
    cell_score <- depths
    for(i in seq_along(selected)){
        s <- samples[[selected[i]]]
        for(b in seq_len(replicates)){
            q <- sample.int(length(s$depth),n)
            observed[,b,i] <- rowSums(s$panel[,q,drop=FALSE])
            depths[b,i] <- sum(s$depth[q])
        }
        cell_score[,i] <- score(observed[,,i],depths[,i])
    }
    depth_budget <- apply(depths,1,min)
    matched <- draw_counts(observed,depths,depth_budget)
    matched_score <- depths
    for(i in seq_along(selected)) matched_score[,i] <- score(matched[,,i],depth_budget)
    columns <- seq(1,length(selected),by=2)
    cancer <- main$cancer[match(ids_in,main$patient)]
    results <- list()
    detail <- list()
    for(mode in c("equal_cells","equal_cells_and_UMI")){
        values <- if(mode=="equal_cells") cell_score else matched_score
        blood <- values[,columns]
        tumor <- values[,columns+1]
        ranks <- vapply(seq_len(replicates),function(row)
                     suppressWarnings(cor(blood[row,],tumor[row,],method="spearman")),numeric(1))
        inside_cancer <- vapply(seq_len(replicates),function(row){
            b <- rank(blood[row,])
            t <- rank(tumor[row,])
            suppressWarnings(cor(b-ave(b,cancer),t-ave(t,cancer)))
        },numeric(1))
        delta <- tumor-blood
        result <- data.frame(cells_each=n,patients=length(columns),mode=mode,
            technical_replicates=replicates, valid_rank_replicates=sum(is.finite(ranks)),
            rho_median=median(ranks,na.rm=TRUE),rho_q025=unname(quantile(ranks,.025,na.rm=TRUE)),
            rho_q975=unname(quantile(ranks,.975,na.rm=TRUE)),
            rho_cancer_centered_median=median(inside_cancer,na.rm=TRUE),
            rho_cancer_centered_q025=unname(quantile(inside_cancer,.025,na.rm=TRUE)),
            rho_cancer_centered_q975=unname(quantile(inside_cancer,.975,na.rm=TRUE)),
            median_tumor_minus_blood=median(apply(delta,1,median)),
            median_patients_higher=median(rowSums(delta>0)),
            rho_of_patient_median_scores=suppressWarnings(cor(apply(blood,2,median),apply(tumor,2,median),method="spearman")),
            median_equal_UMI_budget=if(mode=="equal_cells_and_UMI") median(depth_budget) else NA)
        results[[mode]] <- result
        detail[[mode]] <- data.frame(cells_each=n,mode=mode,patient=ids_in,blood_median=apply(blood,2,median),
           tumor_median=apply(tumor,2,median),paired_delta_median=apply(delta,2,median))
    }
    list(summary=do.call(rbind,results),patients=do.call(rbind,detail))
}

set.seed(20261122)
out <- lapply(c(20,50),run)
summary <- do.call(rbind,lapply(out,function(x) x$summary))
detail <- do.call(rbind,lapply(out,function(x) x$patients))
write.csv(summary,file.path(output,"wu_equal_budget_summary.csv"),row.names=FALSE)
write.csv(detail,file.path(output,"wu_equal_budget_patients.csv"),row.names=FALSE)
print(summary,row.names=FALSE)
