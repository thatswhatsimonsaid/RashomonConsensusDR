# Export the manuscript RDS objects to plain matrices.
# Does not modify the coMDS repository.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: export_embeddings.R results_dir out_dir")
}
src <- args[[1]]
out <- args[[2]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)

write_matrix <- function(x, path) {
  x <- as.matrix(x)
  write.table(x, path, sep = ",", row.names = FALSE, col.names = FALSE)
}

dgp <- readRDS(file.path(src, list.files(src, pattern = "\\.rds$")[1]))
# The data object is the first RDS that has $X. Find it by name.
dgp_path <- list.files(src, pattern = "Gaussian|Swiss|\\.rds$", full.names = TRUE)
dgp_path <- dgp_path[grepl("Gaussian|Swiss|olive|\\.rds", basename(dgp_path))]
# Prefer the data file over method files.
data_file <- list.files(src, full.names = TRUE)
data_file <- data_file[grepl("(Gaussian|Swiss_roll|olive)\\.rds$", basename(data_file))]
if (length(data_file) != 1) {
  stop("Could not identify the data RDS in ", src)
}
dgp <- readRDS(data_file)
write_matrix(dgp$X, file.path(out, "X.csv"))
labels <- dgp$labels
if (is.factor(labels) || is.character(labels)) {
  writeLines(as.character(labels), file.path(out, "labels.txt"))
} else {
  write.table(as.numeric(labels), file.path(out, "labels.csv"),
              row.names = FALSE, col.names = FALSE)
}

dr <- readRDS(file.path(src, "dimension_reduction_methods.rds"))
dir.create(file.path(out, "inputs"), showWarnings = FALSE)
safe_names <- character(length(dr))
for (i in seq_along(dr)) {
  nm <- names(dr)[[i]]
  safe <- gsub("[^A-Za-z0-9]+", "_", nm)
  safe_names[[i]] <- safe
  write_matrix(dr[[nm]], file.path(out, "inputs", paste0(safe, ".csv")))
}
writeLines(safe_names, file.path(out, "inputs", "order.txt"))

summarize_fit <- function(fit) {
  c(
    stress = unname(fit$stress),
    rss = unname(fit$rss),
    niter = unname(fit$niter),
    tau = if (!is.null(fit$tau)) unname(fit$tau) else NA_real_,
    percentile = if (!is.null(fit$percentile)) unname(fit$percentile) else NA_real_
  )
}

comds <- readRDS(file.path(src, "comds.rds"))
write_matrix(comds$embeddings, file.path(out, "comds.csv"))
write.table(
  as.data.frame(as.list(summarize_fit(comds$fit))),
  file.path(out, "comds_meta.csv"),
  sep = ",", row.names = FALSE
)

loco <- readRDS(file.path(src, "locomds.rds"))
write_matrix(loco$embeddings, file.path(out, "locomds.csv"))
write.table(
  as.data.frame(as.list(summarize_fit(loco$best_fit))),
  file.path(out, "locomds_meta.csv"),
  sep = ",", row.names = FALSE
)

meta <- readRDS(file.path(src, "metaspec.rds"))
write_matrix(meta$embeddings$kPCA, file.path(out, "metaspec_kpca.csv"))
write_matrix(meta$embeddings$UMAP, file.path(out, "metaspec_umap.csv"))

multi <- readRDS(file.path(src, "multisne.rds"))
write_matrix(multi$embeddings$perplexity_30, file.path(out, "multisne.csv"))

cat("exported", out, "\n")
cat("locomds tau", loco$best_fit$tau, "percentile", loco$best_fit$percentile, "\n")
cat("comds stress", comds$fit$stress, "niter", comds$fit$niter, "\n")
cat("locomds stress", loco$best_fit$stress, "niter", loco$best_fit$niter, "\n")
