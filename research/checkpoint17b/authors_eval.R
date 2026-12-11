# Authors' triplet, Spearman, and local LCMC on exported embeddings.
# Random-forest accuracy is the Section 4.2 classifier and is not run here.
# The simulation scripts do not call these functions; Section 4.2 does.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: authors_eval.R archive_dir out_csv")
}
src <- args[[1]]
out <- args[[2]]
set.seed(331)

library(coMDS)
library(dplyr)
library(purrr)
library(tibble)
source(
  "/home/ubuntu/coMDS/coMDS-manuscript/R/evals.R",
  local = TRUE
)

read_matrix <- function(path) {
  as.matrix(read.csv(path, header = FALSE))
}

X <- read_matrix(file.path(src, "X.csv"))
order_file <- file.path(src, "inputs", "order.txt")
if (file.exists(order_file)) {
  input_names <- readLines(order_file)
} else {
  input_names <- sub("\\.csv$", "", list.files(file.path(src, "inputs"), pattern = "\\.csv$"))
}
embed_list <- lapply(input_names, function(nm) {
  read_matrix(file.path(src, "inputs", paste0(nm, ".csv")))
})
names(embed_list) <- input_names
embed_list$CoMDS <- read_matrix(file.path(src, "comds.csv"))
embed_list$LoCoMDS <- read_matrix(file.path(src, "locomds.csv"))
embed_list[["Meta-Spec (kPCA)"]] <- read_matrix(file.path(src, "metaspec_kpca.csv"))
embed_list[["Meta-Spec (UMAP)"]] <- read_matrix(file.path(src, "metaspec_umap.csv"))
embed_list[["Multi-SNE"]] <- read_matrix(file.path(src, "multisne.csv"))

labels_path <- file.path(src, "labels.txt")
if (file.exists(labels_path)) {
  labels <- readLines(labels_path)
} else {
  labels <- scan(file.path(src, "labels.csv"), quiet = TRUE)
}

eval_out <- evaluate_dr_methods(
  embed_list = embed_list,
  data = X,
  labels = labels,
  metrics = c("triplet", "spearman", "lcmc_local"),
  n_replicates = 100
)
result <- eval_out |>
  dplyr::select(.method_name, triplet, spearman, lcmc_local)
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
write.csv(result, out, row.names = FALSE)
print(result, n = 30)
