metadata <- readRDS("MacroMap_sample_metadata.rds")
keys <- c("Line", "SampleID", "RunID", "Donor", "Stimulus", "Hours",
          "Stimulus_Hours", "SampleID_RunID", "Library_prep")
cells <- as.data.frame(lapply(metadata[keys], as.character), stringsAsFactors = FALSE)
stopifnot(nrow(cells) == nrow(metadata), !anyDuplicated(cells$SampleID_RunID))
write.table(cells, "MacroMap_sample_metadata.tsv", sep = "\t",
            row.names = FALSE, quote = FALSE)
