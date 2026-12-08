library(Matrix)
source('wu_metadata.R')
mat_env <- new.env()
loaded <- load('wu_inputs/NEU_exprmat.rda',envir=mat_env)
stopifnot(length(loaded)==1L)
mat <- get(loaded,mat_env)
cat('Object',loaded,'class',class(mat),'dims',dim(mat),'\n')
stopifnot(inherits(mat,'sparseMatrix'), !anyDuplicated(colnames(mat)), !anyDuplicated(rownames(mat)), !anyDuplicated(rownames(meta)))
ifn <- strsplit('IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6',' ')[[1]]
ident <- c('FCGR3B','CSF3R','CEACAM8')
stopifnot(all(c(ifn,ident)%in%rownames(mat)))
cellnames <- rownames(meta)[meta$include]
idx <- match(cellnames,colnames(mat));stopifnot(all(!is.na(idx)))
cs <- meta[cellnames,,drop=FALSE]
target <- mat[c(ifn,ident),idx,drop=FALSE]
raw_match <- 0L
normalized_match <- 0L
maximum_error_integer <- 0
maximum_error_reconstructed <- 0
cols_checked <- 0L
is_raw <- TRUE; is_log10k <- TRUE
for (start in seq(1,length(idx),by=256L)) {
    ss <- start:min(start+255L,length(idx)); x <- mat[,idx[ss],drop=FALSE]; n <- cs$nCount_RNA[ss]
    if (!inherits(x,'dgCMatrix')) x<-as(x,'dgCMatrix')
    e0<-if(length(x@x))max(abs(x@x-round(x@x))) else 0;maximum_error_integer<-max(maximum_error_integer,e0)
    raw_match <- raw_match + sum(abs(Matrix::colSums(x)-n)<1e-7)
    is_raw <- is_raw && e0<1e-7
    if(is_log10k){
        if(length(x@x)&&max(x@x)>24) {is_log10k<-FALSE} else {
            values <- expm1(x@x)*rep.int(n,diff(x@p))/10000
            e1<-if(length(values))max(abs(values-round(values))) else 0;maximum_error_reconstructed<-max(maximum_error_reconstructed,e1)
            if(e1>1e-4) is_log10k<-FALSE else {
                x@x<-round(values);normalized_match<-normalized_match+sum(Matrix::colSums(x)==n)
            }
        }
    }
    cols_checked<-cols_checked+length(ss)
}
exact_raw<-is_raw && raw_match==length(idx)
exact_log<-is_log10k && normalized_match==length(idx)
input_path<- if(exact_raw)'integer_UMI' else if(exact_log)'exactly_reconstructed_from_log1pCP10K' else 'stored_scale_no_UMI_claim'
mtxinfo<-data.frame(matrix_name=loaded,matrix_class=class(mat)[1],genes=nrow(mat),cells=ncol(mat),eligible_cells_checked=cols_checked,metadata_cells=nrow(meta),all_eligible_found=all(!is.na(idx)),all_target_symbols=sum(ifn%in%rownames(mat)),integer_range_max_error=maximum_error_integer,library_raw_exact=raw_match,reconstruction_integer_max_error=maximum_error_reconstructed,reconstruction_library_exact=normalized_match,selected_method=input_path)
write.csv(mtxinfo,'Wu_matrix_audit.csv',row.names=FALSE);print(mtxinfo)
if(exact_log){target<-as(target,'dgCMatrix');target@x<-round(expm1(target@x)*rep.int(cs$nCount_RNA,diff(target@p))/10000)}
exact<-exact_raw||exact_log
summaries<-list()
for (pid in unique(cs$clinical_patient)) for (loc in c('Circulating','Cancer')) {
    s<-which(cs$clinical_patient==pid & cs$type==loc);stopifnot(length(s)>0)
    sum_g <- Matrix::rowSums(target[,s,drop=FALSE]);total<-sum(cs$nCount_RNA[s]);mean_g<-sum_g/length(s)
    values<-if(exact)log2(1+1e6*sum_g/total) else mean_g
    a<-data.frame(patient=pid,original_patient=unique(cs$original_patient[s]),cancer=unique(cs$cancer_label[s]),protocol=unique(cs$protocol[s]),compartment=loc,n_cells=length(s),median_cell_UMI=median(cs$nCount_RNA[s]),total_library_UMI_if_verified=if(exact)total else NA,target_UMI_if_verified=if(exact)sum(sum_g[ifn]) else NA,target_percent_library_if_verified=if(exact)100*sum(sum_g[ifn])/total else NA,IFN15=mean(values[ifn]),identity=mean(values[ident]),score_method=input_path)
    summaries[[length(summaries)+1L]]<-cbind(a,as.data.frame(as.list(values[ifn])))
}
ps<-do.call(rbind,summaries);write.csv(ps,'Wu_pseudobulk.csv',row.names=FALSE)
b<-subset(ps,compartment=='Circulating');t<-subset(ps,compartment=='Cancer');j<-merge(t,b,by=c('patient','original_patient','cancer','protocol'),suffixes=c('_tumor','_blood'))
paired<-data.frame(j[,c('patient','original_patient','cancer','protocol','n_cells_tumor','n_cells_blood','IFN15_tumor','IFN15_blood')],delta=j$IFN15_tumor-j$IFN15_blood,delta_percent_if_verified=j$target_percent_library_if_verified_tumor-j$target_percent_library_if_verified_blood,min_side=pmin(j$n_cells_tumor,j$n_cells_blood),score_method=input_path)
write.csv(paired,'Wu_patient_IFN15_differences.csv',row.names=FALSE)
results<-list(); bycancer<-list()
for(scope in c('main_CD66b','all_inhouse','IH_PBMC_flag')) for(minn in c(1,20,50,100)) {
    s<-paired[paired$min_side>=minn & (scope=='all_inhouse'|paired$protocol==scope),];if(!nrow(s))next
    f<-function(v) c(n=length(v),higher=sum(v>0),lower=sum(v<0),median=median(v),q1=unname(quantile(v,.25)),q3=unname(quantile(v,.75)))
    z<-data.frame(as.list(f(s$delta))); z$cutoff=minn;z$scope=scope
    loo<-if(nrow(s)>1)sapply(seq_len(nrow(s)),function(i)median(s$delta[-i])) else NA
    z$loo_median_min<-min(loo);z$loo_median_max<-max(loo)
    z$patient_level_spearman_blood_tumor<-if(nrow(s)>2)cor(s$IFN15_blood,s$IFN15_tumor,method='spearman') else NA
    results[[length(results)+1]]<-z
    for (ca in sort(unique(s$cancer))){y<-data.frame(as.list(f(s$delta[s$cancer==ca])));y$cutoff<-minn;y$scope<-scope;y$cancer<-ca;bycancer[[length(bycancer)+1]]<-y}
}
res<-do.call(rbind,results);per_cancer<-do.call(rbind,bycancer);write.csv(res,'Wu_threshold_summary.csv',row.names=FALSE);write.csv(per_cancer,'Wu_cancer_summary.csv',row.names=FALSE)
major<-list()
for(minn in c(20,50,100)){
    s<-subset(paired,protocol=='main_CD66b' & min_side>=minn)
    for(stratum in c('HCC','non_HCC','NSCLC')){
        ss<-if(stratum=='non_HCC')s[s$cancer!='HCC',] else s[s$cancer==stratum,]
        if(!nrow(ss))next
        major[[length(major)+1]]<-data.frame(stratum=stratum,cutoff=minn,n=nrow(ss),higher=sum(ss$delta>0),lower=sum(ss$delta<0),median=median(ss$delta),rho=if(nrow(ss)>2)cor(ss$IFN15_blood,ss$IFN15_tumor,method='spearman') else NA)
    }
}
write.csv(do.call(rbind,major),'Wu_HCC_and_non_HCC.csv',row.names=FALSE)
print(subset(res,scope=='main_CD66b'),row.names=FALSE);print(subset(per_cancer,scope=='main_CD66b' & cutoff==20),row.names=FALSE)
