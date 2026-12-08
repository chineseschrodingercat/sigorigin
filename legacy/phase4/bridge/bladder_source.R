library(Matrix)

folder <- "phase4/bridge"
archive <- file.path(folder, "GSE322495_RAW.tar")
tags <- read.delim(gzfile(file.path(folder, "GSE322495_sample_tag_info.txt.gz")))
tags <- tags[grepl("^GSM", tags$Accession_number), ]
stopifnot(!anyDuplicated(tags$Accession_number))
panel <- strsplit("IFIT1 MX1 HERC5 IFI6 ISG15 IFIT3 RSAD2 GBP1 IFIT2 XAF1 PARP9 UBE2L6 IRF7 PARP14 APOL6", " ")[[1]]
gmt <- readLines("phase0/clinical/inputs/h.all.v2025.1.Hs.symbols.gmt")
alpha <- strsplit(grep("^HALLMARK_INTERFERON_ALPHA_RESPONSE\t", gmt, value = TRUE), "\t")[[1]][-(1:2)]
gamma <- c("IDO1", "CXCL10", "CXCL9", "HLA-DRA", "STAT1", "IFNG")
markers <- c("FCGR3B", "CSF3R", "CEACAM8", "CXCR2")
checks <- c("FPR1", "CEACAM3", "FPR2", "LCN2", "S100A12", "CD14", "FCN1", "MS4A1", "CD3D", "CLC")
stopifnot(!any(panel %in% c(markers, checks)))

workspace <- tempfile()
dir.create(workspace)
rows <- list()
marker_rows <- list()
audit_rows <- list()
rank_rows <- list()
members <- untar(archive, list = TRUE)
members <- members[sub("_.*$", "", basename(members)) %in% tags$Accession_number]
untar(archive, files = members, exdir = workspace)
path_gene_symbols <- function(path) rownames(slot(slot(readRDS(path), "assays")[["RNA"]], "counts"))
common_genes <- Reduce(intersect, lapply(file.path(workspace, members), path_gene_symbols))
stopifnot(all(c(panel, gamma) %in% common_genes))
alpha <- intersect(setdiff(alpha, panel), common_genes)
for (member in members) {
  accession <- sub("_.*$", "", basename(member))
  pair <- tags[tags$Accession_number == accession, ]
  if (!nrow(pair)) next
  path <- file.path(workspace, member)
  object <- readRDS(path)
  unlink(path)
  metadata <- slot(object, "meta.data")
  counts <- slot(slot(object, "assays")[["RNA"]], "counts")
  stopifnot(identical(colnames(counts), rownames(metadata)), !anyDuplicated(rownames(counts)),
            all(c(panel, markers, checks) %in% rownames(counts)), all(counts@x == trunc(counts@x)))
  total <- colSums(counts)
  genes <- diff(counts@p)
  mito <- colSums(counts[grepl("^MT-", rownames(counts)), , drop = FALSE])
  signal <- colSums(counts[panel, , drop = FALSE])
  positive <- counts[markers, , drop = FALSE] > 0
  n_detected <- colSums(positive)
  gates <- list(primary = n_detected >= 2,
                strict = n_detected >= 3,
                wide = n_detected >= 2 | positive["FCGR3B", ] | positive["CEACAM8", ])
  sets <- c(tissue = pair$Tissue_sample_tag, blood = pair$Blood_sample_tag)
  stopifnot(length(unique(sets)) == 2)
  singletons <- metadata$Sample_Tag %in% sets
  has_both_tags <- all(sets %in% metadata$Sample_Tag)
  tabulated_tags <- table(metadata$Sample_Tag, useNA = "ifany")
  audit_rows[[accession]] <- data.frame(
    accession, sample = sub("_Seurat.rds$", "", sub("^[^_]+_", "", basename(member))),
    total_cells = ncol(counts), tagged_cells = sum(singletons),
    unmatched_cells = sum(!singletons), mismatch_umi = sum(total != metadata$nCount_RNA),
    mismatch_genes = sum(genes != metadata$nFeature_RNA), has_both_tags,
    expected_tissue = sets[["tissue"]], expected_blood = sets[["blood"]],
    actual_tags = paste(names(tabulated_tags), tabulated_tags, sep = "=", collapse = ";"))
  if (!has_both_tags) {
    cat(accession, "excluded because an expected tag is absent\n")
    next
  }
  for (compartment in names(sets)) {
    tagged <- metadata$Sample_Tag == sets[[compartment]]
    facility_myeloid <- grepl("mono|dendrit|macro", metadata$Cell_Type_Experimental, ignore.case = TRUE)
    facility_myeloid[is.na(facility_myeloid)] <- FALSE
    qc_rules <- list(tagged = tagged, feature_qc = tagged & genes >= 200 & mito <= 0.2 * total)
    for (qc in names(qc_rules)) {
      use <- qc_rules[[qc]]
      for (rule in names(gates)) {
        neut <- use & gates[[rule]]
        rest <- use & !gates[[rule]]
        rows[[length(rows) + 1]] <- data.frame(
          accession, compartment, qc, rule,
          n_total = sum(use), n_neut = sum(neut), n_other_myeloid = sum(rest & facility_myeloid),
          total_rna = sum(total[use]), neut_rna = sum(total[neut]), panel_total = sum(signal[use]),
          panel_neut = sum(signal[neut]),
          equal_rna_neut_share = (sum(signal[neut]) / sum(total[neut])) /
            (sum(signal[neut]) / sum(total[neut]) + sum(signal[rest]) / sum(total[rest])))
        n_counts <- rowSums(counts[common_genes, neut, drop = FALSE])
        rest_counts <- rowSums(counts[common_genes, rest, drop = FALSE])
        observed <- n_counts + rest_counts
        panel_score <- function(tally) {
          tmp <- observed
          tmp[panel] <- tally
          mean((rank(tmp, ties.method = "average") / length(tmp))[match(panel, common_genes)])
        }
        score_zero <- panel_score(0)
        score_both <- panel_score(observed[panel])
        score_n <- panel_score(n_counts[panel])
        score_rest <- panel_score(rest_counts[panel])
        phi_n <- ((score_n - score_zero) + (score_both - score_rest)) / 2
        phi_rest <- ((score_rest - score_zero) + (score_both - score_n)) / 2
        stopifnot(isTRUE(all.equal(phi_n + phi_rest, score_both - score_zero)), phi_n >= 0, phi_rest >= 0)
        rank_rows[[length(rank_rows) + 1]] <- data.frame(
          accession, compartment, qc, rule, genes = length(common_genes), alpha_genes = length(alpha),
          score_zero, score_both, phi_n, phi_rest, phi_n_share = phi_n / (phi_n + phi_rest),
          alpha_n_share = sum(n_counts[alpha]) / sum(observed[alpha]),
          gamma_n_share = sum(n_counts[gamma]) / sum(observed[gamma]))
      }
    }
    for (group in c("marker_neut", "other_myeloid", "other_cells")) {
      use <- switch(group, marker_neut = tagged & gates$primary,
                    other_myeloid = tagged & !gates$primary & facility_myeloid,
                    other_cells = tagged & !gates$primary & !facility_myeloid)
      detected <- rowSums(counts[c(markers, checks), use, drop = FALSE] > 0)
      marker_rows[[length(marker_rows) + 1]] <- data.frame(
        accession, compartment, group, cells = sum(use), gene = names(detected), detected = as.integer(detected))
    }
  }
  cat(accession, audit_rows[[accession]]$tagged_cells, "\n")
  flush.console()
}
unlink(workspace, recursive = FALSE)
stopifnot(setequal(names(audit_rows), tags$Accession_number))
write.table(do.call(rbind, rows), file.path(folder, "bladder_source_counts.tsv"), sep = "\t", row.names = FALSE)
write.table(do.call(rbind, marker_rows), file.path(folder, "bladder_marker_checks.tsv"), sep = "\t", row.names = FALSE)
write.table(do.call(rbind, audit_rows), file.path(folder, "bladder_files_qc.tsv"), sep = "\t", row.names = FALSE)
write.table(do.call(rbind, rank_rows), file.path(folder, "bladder_rank_and_comparators.tsv"), sep = "\t", row.names = FALSE)
