# Held-fixed LoCoMDS. Tau 0.001 and percentile 0.6 are the cell already
# selected on the unrestricted S-curve 44001 pool. This script does not search.
# Arguments: members file, embedding directory, X csv, output directory.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) stop("usage: run_held_fixed.R members embedding_dir x_csv out")
members <- readLines(args[[1]])
members <- members[nzchar(members)]
embedding_dir <- args[[2]]
x_path <- args[[3]]
out <- args[[4]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(out, "embedding.csv"))) {
  cat("exists", out, "\n")
  quit(save = "no", status = 0)
}

library(future)
plan(multisession, workers = 2)
options(warn = 1)
source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods-utils.R")

embed_list <- lapply(members, function(name) {
  as.matrix(read.csv(file.path(embedding_dir, sub("\\.npy$", ".csv", name)), header = FALSE))
})
dist_list <- purrr::map(embed_list, ~ dist(.x))
started <- proc.time()[["elapsed"]]
fit <- coMDS::locoMDS(
  D_list = dist_list, ndim = 2, tau = 0.001, percentile = 0.6,
  eps = 1e-6, itmax = 300, verbose = FALSE, weightlam = 0
)
seconds <- proc.time()[["elapsed"]] - started
write.table(fit$gspace, file.path(out, "embedding.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
niter <- fit$niter
writeLines(c(
  paste("seconds", seconds),
  paste("tau", 0.001),
  paste("percentile", 0.6),
  paste("stress", fit$stress),
  paste("niter", niter),
  paste("cap_hit", niter >= 300),
  paste("converged", niter < 300),
  "procedure locomds_held_fixed",
  "retuned FALSE"
), file.path(out, "record.txt"))
cat("done held-fixed niter", niter, "seconds", seconds, "\n")
