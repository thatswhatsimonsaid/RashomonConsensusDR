# One aggregator on one subset. Manuscript functions are sourced and not edited.
# Two multisession workers. Content-aware skip when the embedding file exists.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: run_r.R <method> <subset>")
method <- args[[1]]
subset_name <- args[[2]]

root <- "/agent/repos/RashomonConsensusDR/research"
pool <- file.path(root, "checkpoint17c/work/embeddings/swiss400/pacmap/pca")
here <- file.path(root, "checkpoint17d/work")
members <- readLines(file.path(here, "subsets", paste0(subset_name, ".txt")))
members <- members[nzchar(members)]
out <- file.path(here, "outputs", method, subset_name)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(out, "embedding.csv"))) {
  cat("exists", method, subset_name, "\n")
  quit(save = "no", status = 0)
}

library(future)
plan(multisession, workers = 2)
options(warn = 1)
source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods-utils.R")
source("/home/ubuntu/coMDS/coMDS-manuscript/R/methods.R")

embed_list <- lapply(members, function(name) {
  as.matrix(read.csv(file.path(pool, sub("\\.npy$", ".csv", name)), header = FALSE))
})
names(embed_list) <- sub("\\.npy$", "", members)
X <- as.matrix(read.csv(file.path(root, "checkpoint17c/work/X.csv"), header = FALSE))
dist_list <- purrr::map(embed_list, ~ dist(.x))
warnings_path <- file.path(out, "warnings.txt")
warning_messages <- character()

record_warning <- function(condition) {
  warning_messages <<- c(warning_messages, conditionMessage(condition))
  invokeRestart("muffleWarning")
}

run <- function(expr) {
  started <- proc.time()[["elapsed"]]
  value <- withCallingHandlers(eval(expr), warning = record_warning)
  list(value = value, seconds = proc.time()[["elapsed"]] - started)
}

save_embedding <- function(embedding) {
  write.table(embedding, file.path(out, "embedding.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
}

save_record <- function(seconds, extra) {
  status <- readLines("/proc/self/status")
  hwm <- status[grepl("^VmHWM:", status)]
  lines <- c(
    paste("seconds", seconds),
    paste("peak", hwm),
    paste("warnings", length(warning_messages)),
    extra
  )
  writeLines(lines, file.path(out, "record.txt"))
  writeLines(warning_messages, warnings_path)
}

if (method == "comds") {
  timed <- run(quote(fit_comds(dist_list, eps = 1e-6, itmax = 300, verbose = FALSE)))
  save_embedding(timed$value$embeddings)
  save_record(timed$seconds, c(
    paste("stress", timed$value$fit$stress),
    paste("niter", timed$value$fit$niter),
    paste("cap", timed$value$fit$niter >= 300)
  ))
} else if (method == "locomds_fixed" || method == "locomds_pilot_cell") {
  tau <- if (method == "locomds_fixed") 0.1 else 10
  percentile <- if (method == "locomds_fixed") 0.5 else 0.4
  timed <- run(quote(coMDS::locoMDS(
    D_list = dist_list, ndim = 2, tau = tau, percentile = percentile,
    eps = 1e-6, itmax = 300, verbose = FALSE, weightlam = 0
  )))
  save_embedding(timed$value$gspace)
  save_record(timed$seconds, c(
    paste("tau", tau),
    paste("percentile", percentile),
    paste("stress", timed$value$stress),
    paste("niter", timed$value$niter),
    paste("cap", timed$value$niter >= 300)
  ))
} else if (method == "locomds_tuned") {
  taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
  percentiles <- seq(0.1, 0.9, 0.1)
  # nrow() on a dist object is NULL here, so the manuscript default
  # min_distinct_pts becomes numeric(0) and the distinct-point walk accepts
  # every cell. Pass 1 percent of the sample size explicitly. That is the
  # value fit_locomds prints when nrow(dist) works, which Checkpoint 17C
  # recorded as 4.
  min_distinct <- nrow(X) * 0.01
  timed <- run(quote(fit_locomds(
    dist_list, data = X, taus = taus, percentiles = percentiles,
    eps = 1e-6, itmax = 300, verbose = FALSE,
    min_distinct_pts = min_distinct
  )))
  fit <- timed$value
  save_embedding(fit$embeddings)
  write.csv(fit$tuning$lcmc, file.path(out, "lcmc.csv"), row.names = FALSE)
  cells <- do.call(rbind, lapply(fit$fit, function(item) {
    data.frame(tau = item$tau, percentile = item$percentile, stress = item$stress, niter = item$niter)
  }))
  write.csv(cells, file.path(out, "cells.csv"), row.names = FALSE)
  best_table <- fit$tuning$lcmc |>
    dplyr::group_by(tau, percentile) |>
    dplyr::slice_max(adjusted_lcmc, n = 1, with_ties = FALSE) |>
    dplyr::ungroup()
  k_prime <- best_table |>
    dplyr::count(k) |>
    dplyr::slice_max(n, n = 1, with_ties = FALSE) |>
    dplyr::pull(k)
  ranked <- fit$tuning$lcmc |>
    dplyr::filter(k < k_prime) |>
    dplyr::group_by(tau, percentile) |>
    dplyr::summarise(max_adjusted_lcmc = max(adjusted_lcmc), .groups = "drop") |>
    dplyr::arrange(dplyr::desc(max_adjusted_lcmc))
  write.csv(ranked, file.path(out, "selection_scores.csv"), row.names = FALSE)
  writeLines(as.character(k_prime), file.path(out, "k_prime.txt"))
  n_cap <- sum(cells$niter >= 300)
  save_record(timed$seconds, c(
    paste("tau", fit$best_fit$tau),
    paste("percentile", fit$best_fit$percentile),
    paste("stress", fit$best_fit$stress),
    paste("niter", fit$best_fit$niter),
    paste("cells_at_cap", n_cap),
    paste("top_score", ranked$max_adjusted_lcmc[1]),
    paste("min_distinct_pts", min_distinct)
  ))
} else if (method == "metaspec") {
  set.seed(331)
  timed <- run(quote(fit_metaspec(data_list = embed_list)))
  write.table(timed$value$embeddings$kPCA, file.path(out, "kpca.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
  write.table(timed$value$embeddings$UMAP, file.path(out, "umap.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
  file.copy(file.path(out, "kpca.csv"), file.path(out, "embedding.csv"))
  save_record(timed$seconds, c(
    paste("products", "kpca,umap"),
    paste("seed", 331)
  ))
} else if (method == "multisne") {
  set.seed(331)
  timed <- run(quote(fit_multisne(data_list = embed_list, perplexity_vec = 30, max_iter = 300)))
  save_embedding(timed$value$embeddings$perplexity_30)
  fit <- timed$value$fit$perplexity_30
  extra <- c(
    paste("perplexity", 30),
    paste("max_iter", 300),
    paste("seed", 331)
  )
  if (!is.null(fit$iter)) extra <- c(extra, paste("iter", fit$iter), paste("cap", fit$iter >= 300))
  save_record(timed$seconds, extra)
} else {
  stop(paste("unknown method", method))
}
cat("done", method, subset_name, "\n")
