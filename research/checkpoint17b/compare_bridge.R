# Compare the manuscript fit with two calls on the same embeddings.
# weightlam 0 is the package default used by the manuscript.
# weightlam 1e-6 is what redr/r/fit_consensus.R passes to locoMDS.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: compare_bridge.R input_dir out_dir tau percentile")
}
input_dir <- args[[1]]
out_dir <- args[[2]]
tau <- as.numeric(args[[3]])
percentile <- as.numeric(args[[4]])
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

library(coMDS)

order_file <- file.path(input_dir, "inputs", "order.txt")
if (file.exists(order_file)) {
  names_in_order <- readLines(order_file)
  files <- file.path(input_dir, "inputs", paste0(names_in_order, ".csv"))
} else {
  files <- sort(list.files(file.path(input_dir, "inputs"), pattern = "\\.csv$", full.names = TRUE))
}
emb <- lapply(files, function(path) as.matrix(read.csv(path, header = FALSE)))
names(emb) <- sub("\\.csv$", "", basename(files))

set.seed(1)
t0 <- proc.time()[["elapsed"]]
fit0 <- coMDS(embed_list = emb, ndim = 2, constraint = "indscal",
              itmax = 300, eps = 1e-6, verbose = FALSE, weightlam = 0)
sec0 <- proc.time()[["elapsed"]] - t0

set.seed(1)
t0 <- proc.time()[["elapsed"]]
loco0 <- locoMDS(embed_list = emb, ndim = 2, tau = tau, percentile = percentile,
                 constraint = "indscal", itmax = 300, eps = 1e-6,
                 verbose = FALSE, weightlam = 0)
sec_l0 <- proc.time()[["elapsed"]] - t0

set.seed(2)
t0 <- proc.time()[["elapsed"]]
loco_seed <- locoMDS(embed_list = emb, ndim = 2, tau = tau, percentile = percentile,
                     constraint = "indscal", itmax = 300, eps = 1e-6,
                     verbose = FALSE, weightlam = 0)
sec_seed <- proc.time()[["elapsed"]] - t0

set.seed(1)
t0 <- proc.time()[["elapsed"]]
loco_lam <- locoMDS(embed_list = emb, ndim = 2, tau = tau, percentile = percentile,
                    constraint = "indscal", itmax = 300, eps = 1e-6,
                    verbose = FALSE, weightlam = 1e-6)
sec_lam <- proc.time()[["elapsed"]] - t0

write_one <- function(fit, path, seconds) {
  write.table(as.matrix(fit$gspace), path, sep = ",", row.names = FALSE, col.names = FALSE)
  meta_path <- sub("\\.csv$", "_meta.txt", path)
  writeLines(c(
    paste0("stress=", format(fit$stress, digits = 16, scientific = TRUE)),
    paste0("niter=", as.integer(fit$niter)),
    paste0("seconds=", format(seconds, digits = 8))
  ), meta_path)
}

write_one(fit0, file.path(out_dir, "comds_weightlam0.csv"), sec0)
write_one(loco0, file.path(out_dir, "locomds_weightlam0.csv"), sec_l0)
write_one(loco_seed, file.path(out_dir, "locomds_weightlam0_seed2.csv"), sec_seed)
write_one(loco_lam, file.path(out_dir, "locomds_weightlam1e-6.csv"), sec_lam)
cat("bridge-side fits written\n")
