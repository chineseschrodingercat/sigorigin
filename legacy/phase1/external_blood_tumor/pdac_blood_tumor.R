library(Matrix)

obj <- readRDS('Wang2023.rds')
y <- obj$y; a <- obj$a
stopifnot(identical(rownames(a),colnames(y)), !anyDuplicated(rownames(y)), all(y@x==round(y@x)))
depth <- Matrix::colSums(y)
feature_n <- diff(y@p)
qc <- depth>=200 & feature_n>=50 & a$percent.mt<=20
ifn <- strsplit('IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6',' ')[[1]]
marker <- c('FCGR3B','CSF3R','CEACAM8')
stopifnot(all(c(ifn,marker)%in%rownames(y)))
cat('Exact original nCount_RNA correspondence:',sum(depth==a$nCount_RNA),'/',length(depth), 'max. absolute difference',max(abs(depth-a$nCount_RNA)),'\n')
stopifnot(all(depth==a$nCount_RNA))
row_ix <- seq_len(nrow(a)); labels <- as.character(a$CellType)
a$group <- ifelse(labels %in% c('Neutrophil1','Neutrophil2'),'Neu',ifelse(labels=='Macrophage','Mac','other'))
rows <- list()
for (method in c('retained_by_authors','standard_qc')) {
    good <- method=='retained_by_authors' | qc
    for (sample in unique(a$Sample)) {
        ix <- row_ix[good & a$Sample==sample]
        all_target <- sum(y[ifn,ix,drop=FALSE]); lineage_names <- c('Neu','Mac','other','all_recovered')
        for (group in lineage_names) {
            cell <- if(group=='all_recovered') ix else ix[a$group[ix]==group]
            total <- sum(depth[cell]); rates <- Matrix::rowSums(y[ifn,cell,drop=FALSE]); group_total <- sum(rates)
            compartment <- if (grepl('b$',sample)) 'Blood' else 'Tumor'
            person <- sub('[bt]$','',sample)
            row <- data.frame(qc=method,sample=sample,patient=person,condition=as.character(a$orig.ident[ix[1]]),compartment=compartment,lineage=group,n_cells=length(cell),UMIs=total,mean_umi=if(length(cell)) mean(depth[cell]) else NA,median_umi=if(length(cell)) median(depth[cell]) else NA,target_UMIs=group_total,target_pct_of_sample=if(all_target) 100*group_total/all_target else NA,target_pct_of_library=if(total) 100*group_total/total else NA,score=if(total) mean(log2(1+1e6*rates/total)) else NA,identity_score=if(total) mean(log2(1+1e6*Matrix::rowSums(y[marker,cell,drop=FALSE])/total)) else NA)
            rows[[length(rows)+1]] <- cbind(row,as.data.frame(as.list(rates)))
        }
    }
}
ps<-do.call(rbind,rows);write.csv(ps,'PDAC_pseudobulk.csv',row.names=FALSE)
count_table <- as.data.frame.matrix(table(a$Sample,a$CellType));count_table$sample=rownames(count_table)
write.csv(count_table,'PDAC_author_label_sample_counts.csv',row.names=FALSE)
comparison<-list()
for (method in unique(ps$qc)) {
    pd <- ps[ps$qc==method & ps$condition=='pdac',]
    for (pair in list(c('tumor_Neu_minus_blood_Neu','Tumor','Neu','Blood','Neu'),c('tumor_Neu_minus_tumor_Mac','Tumor','Neu','Tumor','Mac'))) {
        l<-pd[pd$compartment==pair[2]&pd$lineage==pair[3],];r<-pd[pd$compartment==pair[4]&pd$lineage==pair[5],];j<-merge(l,r,by='patient',suffixes=c('_l','_r'))
        comparison[[length(comparison)+1]]<-data.frame(method=method,contrast=pair[1],patient=j$patient,left_cells=j$n_cells_l,right_cells=j$n_cells_r,delta=j$score_l-j$score_r,delta_target_pct_library=j$target_pct_of_library_l-j$target_pct_of_library_r,left_identity=j$identity_score_l,right_identity=j$identity_score_r)
    }
}
result<-do.call(rbind,comparison); write.csv(result,'PDAC_person_contrasts.csv',row.names=FALSE)
print(result[result$method=='retained_by_authors',c('contrast','patient','left_cells','right_cells','delta')],row.names=FALSE)
