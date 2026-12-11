# CoMDS and LoCoMDS on the primary Rashomon subset.
# The manuscript functions are sourced and not edited.
# Two multisession workers: five workers at n=1000 exhausted this cgroup.

args <- commandArgs(trailingOnly = TRUE)
work <- if (length(args) >= 1) args[[1]] else stop("work dir required")

library(future)
plan(multisession, workers = 2)
cat(sprintf("workers 2 at %s\n", format(Sys.time(), tz = "UTC", usetz = TRUE)))

source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods.R")

members <- readLines(file.path(work, "primary_members.txt"))
members <- members[nzchar(members)]
if (length(members) < 2) {
  stop(sprintf("primary subset has %s members; consensus is not run", length(members)))
}

embed_dir <- file.path(work, "embeddings", "swiss400", "pacmap", "pca")
embed_list <- lapply(members, function(name) {
  as.matrix(read.csv(file.path(embed_dir, sub("\\.npy$", ".csv", name)), header = FALSE))
})
names(embed_list) <- sub("\\.npy$", "", members)
X <- as.matrix(read.csv(file.path(work, "X.csv"), header = FALSE))
dist_list <- purrr::map(embed_list, ~ dist(.x))

out <- file.path(work, "consensus")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
writeLines(names(embed_list), file.path(out, "order.txt"))

taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
percentiles <- seq(0.1, 0.9, 0.1)

cat("START comds", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
comds_time <- system.time(
  comds_out <- fit_comds(dist_list, eps = 1e-6, itmax = 300, verbose = FALSE)
)
write.table(comds_out$embeddings, file.path(out, "comds.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
cat("comds seconds", comds_time[["elapsed"]],
    "stress", comds_out$fit$stress, "niter", comds_out$fit$niter, "\n")

cat("START locomds", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
locomds_time <- system.time(
  locomds_out <- fit_locomds(
    dist_list, data = X, taus = taus, percentiles = percentiles,
    eps = 1e-6, itmax = 300, verbose = FALSE
  )
)
write.table(locomds_out$embeddings, file.path(out, "locomds_tuned.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.csv(locomds_out$tuning$lcmc, file.path(out, "locomds_lcmc.csv"), row.names = FALSE)
cat("locomds seconds", locomds_time[["elapsed"]],
    "selected tau", locomds_out$best_fit$tau,
    "percentile", locomds_out$best_fit$percentile,
    "stress", locomds_out$best_fit$stress,
    "niter", locomds_out$best_fit$niter, "\n")

cell_rows <- lapply(locomds_out$fit, function(fit) {
  data.frame(
    tau = fit$tau,
    percentile = fit$percentile,
    stress = fit$stress,
    niter = fit$niter,
    stringsAsFactors = FALSE
  )
})
cells <- do.call(rbind, cell_rows)
write.csv(cells, file.path(out, "locomds_cells.csv"), row.names = FALSE)

best_table <- locomds_out$tuning$lcmc |>
  dplyr::group_by(tau, percentile) |>
  dplyr::slice_max(adjusted_lcmc, n = 1, with_ties = FALSE) |>
  dplyr::ungroup()
k_prime <- best_table |>
  dplyr::count(k) |>
  dplyr::slice_max(n, n = 1, with_ties = FALSE) |>
  dplyr::pull(k)
ranked <- locomds_out$tuning$lcmc |>
  dplyr::filter(k < k_prime) |>
  dplyr::group_by(tau, percentile) |>
  dplyr::summarise(max_adjusted_lcmc = max(adjusted_lcmc), .groups = "drop") |>
  dplyr::arrange(dplyr::desc(max_adjusted_lcmc))
write.csv(ranked, file.path(out, "locomds_selection_scores.csv"), row.names = FALSE)
cat("k_prime", k_prime, "top score", ranked$max_adjusted_lcmc[1], "\n")
tied <- ranked |>
  dplyr::filter(abs(max_adjusted_lcmc - ranked$max_adjusted_lcmc[1]) < 1e-12)
write.csv(tied, file.path(out, "locomds_ties.csv"), row.names = FALSE)
cat("tied cells", nrow(tied), "\n")

cat("START historical", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
historical_time <- system.time(
  historical <- coMDS::locoMDS(
    D_list = dist_list, ndim = 2, tau = 0.1, percentile = 0.5,
    eps = 1e-6, itmax = 300, verbose = FALSE, weightlam = 0
  )
)
write.table(historical$gspace, file.path(out, "locomds_fixed.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
cat("historical seconds", historical_time[["elapsed"]],
    "stress", historical$stress, "niter", historical$niter, "\n")

runtime <- data.frame(
  stage = c("comds", "locomds_grid", "locomds_fixed"),
  seconds = c(comds_time[["elapsed"]], locomds_time[["elapsed"]], historical_time[["elapsed"]])
)
write.csv(runtime, file.path(out, "runtime.csv"), row.names = FALSE)
cat("DONE", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
