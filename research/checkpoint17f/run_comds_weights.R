# CoMDS with an explicit source-weight vector. Uniform Checkpoint 17E fits
# do not use this script; they call the committed run_r.R with no weights.
# Arguments: members, embedding directory, X csv, output directory, weights file.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) stop("usage: run_comds_weights.R members embedding_dir x_csv out weights")
members <- readLines(args[[1]])
members <- members[nzchar(members)]
embedding_dir <- args[[2]]
out <- args[[4]]
weights <- scan(args[[5]], quiet = TRUE)
if (length(weights) != length(members)) stop("weight count does not match members")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(out, "embedding.csv"))) {
  cat("exists", out, "\n")
  quit(save = "no", status = 0)
}

library(future)
plan(multisession, workers = 2)
options(warn = 1)
source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods-utils.R")
source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods.R")

embed_list <- lapply(members, function(name) {
  as.matrix(read.csv(file.path(embedding_dir, sub("\\.npy$", ".csv", name)), header = FALSE))
})
dist_list <- purrr::map(embed_list, ~ dist(.x))
started <- proc.time()[["elapsed"]]
fit <- fit_comds(dist_list, eps = 1e-6, itmax = 300, verbose = FALSE, weights = weights)
seconds <- proc.time()[["elapsed"]] - started
write.table(fit$embeddings, file.path(out, "embedding.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
niter <- fit$fit$niter
writeLines(c(
  paste("seconds", seconds),
  paste("stress", fit$fit$stress),
  paste("niter", niter),
  paste("cap_hit", niter >= 300),
  paste("converged", niter < 300),
  "weights objective_balanced"
), file.path(out, "record.txt"))
cat("done weighted comds", niter, seconds, "\n")
