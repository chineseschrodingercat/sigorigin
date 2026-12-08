env <- new.env()
load('wu_inputs/PCneu_metadata.rda',envir=env)
meta <- env$PCneu_metadata
source_table <- read.csv('Wu_clinical_sample_map.csv',check.names=FALSE,na.strings=c('NA',''))
clinical <- unique(source_table[source_table$eligible_pair_named=='True' & source_table[['Sample type']] %in% c('Cancer','Blood'),c('Patient name','Cancer type')])
names(clinical) <- c('clinical_patient','cancer_label')
meta$clinical_patient <- sub('(TPBNEU|TBNEU)$','',as.character(meta$patient))
meta$original_patient <- as.character(meta$patient)
meta$protocol <- ifelse(meta$dataid=='PC','main_CD66b',ifelse(meta$dataid%in%c('IH001','IH003'),'IH_PBMC_flag','external'))
meta$cancer_label <- clinical$cancer_label[match(meta$clinical_patient,clinical$clinical_patient)]
meta$include <- !is.na(meta$cancer_label) & meta$type%in%c('Cancer','Circulating') & meta$protocol!='external'
selected <- meta[meta$include,]; selected$cancer_actual <- ifelse(selected$cancer=='LC','NSCLC',as.character(selected$cancer))
stopifnot(all(selected$cancer_label==selected$cancer_actual),nrow(unique(selected[,c('clinical_patient','original_patient')]))==22)
cross <- unique(selected[,c('clinical_patient','original_patient','cancer_label','protocol','dataid','orig.ident','site','type','treatment')]);cross$n_cells<-as.integer(table(as.character(selected$orig.ident))[as.character(cross$orig.ident)])
write.csv(cross[order(cross$clinical_patient,cross$type),],'Wu_patient_compartment_library_keys.csv',row.names=FALSE)
cnt <- xtabs(~clinical_patient+type,selected); coverage<-data.frame(clinical_patient=rownames(cnt),tumor=cnt[,'Cancer'],blood=cnt[,'Circulating']);coverage<-merge(coverage,unique(selected[,c('clinical_patient','original_patient','cancer_label','protocol')]),by='clinical_patient');write.csv(coverage,'Wu_paired_coverage.csv',row.names=FALSE)
for(k in c(1,20,50,100)){ eligible<-coverage[coverage$blood>=k & coverage$tumor>=k,];cat(k,table(eligible$protocol),nrow(eligible),'patients\n') }
