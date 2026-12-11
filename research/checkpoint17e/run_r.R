# One aggregator. The manuscript sources are not edited.
# Arguments: method, members file, embedding directory, X csv, output directory, RNG seed.
# A finished embedding.csv is left in place.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) stop("usage: run_r.R method members embedding_dir x_csv out_dir seed")
method <- args[[1]]
members <- readLines(args[[2]])
members <- members[nzchar(members)]
embedding_dir <- args[[3]]
x_path <- args[[4]]
out <- args[[5]]
rng_seed <- as.integer(args[[6]])
dir.create(out, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(out, "embedding.csv")) || file.exists(file.path(out, "NOT_APPLICABLE"))) {
  cat("exists", method, out, "\n")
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
names(embed_list) <- sub("\\.npy$", "", members)
X <- as.matrix(read.csv(x_path, header = FALSE))
dist_list <- purrr::map(embed_list, ~ dist(.x))
warning_messages <- character()

record_warning <- function(condition) {
  warning_messages <<- c(warning_messages, conditionMessage(condition))
  invokeRestart("muffleWarning")
}

run <- function(fun) {
  started <- proc.time()[["elapsed"]]
  value <- withCallingHandlers(fun(), warning = record_warning)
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
    paste("peak", paste(hwm, collapse = " ")),
    paste("warnings", length(warning_messages)),
    extra
  )
  writeLines(lines, file.path(out, "record.txt"))
  writeLines(warning_messages, file.path(out, "warnings.txt"))
}

if (method == "comds") {
  timed <- run(function() fit_comds(dist_list, eps = 1e-6, itmax = 300, verbose = FALSE))
  save_embedding(timed$value$embeddings)
  niter <- timed$value$fit$niter
  save_record(timed$seconds, c(
    paste("stress", timed$value$fit$stress),
    paste("niter", niter),
    paste("cap_hit", niter >= 300),
    paste("converged", niter < 300)
  ))
} else if (method == "locomds_fixed") {
  timed <- run(function() coMDS::locoMDS(
    D_list = dist_list, ndim = 2, tau = 0.1, percentile = 0.5,
    eps = 1e-6, itmax = 300, verbose = FALSE, weightlam = 0
  ))
  save_embedding(timed$value$gspace)
  niter <- timed$value$niter
  save_record(timed$seconds, c(
    paste("tau", 0.1),
    paste("percentile", 0.5),
    paste("stress", timed$value$stress),
    paste("niter", niter),
    paste("cap_hit", niter >= 300),
    paste("converged", niter < 300)
  ))
} else if (method == "locomds_tuned") {
  taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
  percentiles <- seq(0.1, 0.9, 0.1)
  min_distinct <- nrow(X) * 0.01
  timed <- run(function() fit_locomds(
    dist_list, data = X, taus = taus, percentiles = percentiles,
    eps = 1e-6, itmax = 300, verbose = FALSE,
    min_distinct_pts = min_distinct
  ))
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
  selected_niter <- fit$best_fit$niter
  save_record(timed$seconds, c(
    paste("tau", fit$best_fit$tau),
    paste("percentile", fit$best_fit$percentile),
    paste("stress", fit$best_fit$stress),
    paste("niter", selected_niter),
    paste("cap_hit", selected_niter >= 300),
    paste("converged", selected_niter < 300),
    paste("cells_at_cap", n_cap),
    paste("top_score", ranked$max_adjusted_lcmc[1]),
    paste("min_distinct_pts", min_distinct)
  ))
} else if (method == "metaspec") {
  set.seed(rng_seed)
  timed <- run(function() fit_metaspec(data_list = embed_list))
  write.table(timed$value$embeddings$kPCA, file.path(out, "kpca.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
  write.table(timed$value$embeddings$UMAP, file.path(out, "umap.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
  file.copy(file.path(out, "kpca.csv"), file.path(out, "embedding.csv"))
  save_record(timed$seconds, c(
    paste("products", "kpca,umap"),
    paste("seed", rng_seed),
    paste("cap_hit", FALSE),
    paste("converged", TRUE)
  ))
} else if (method == "multisne") {
  set.seed(rng_seed)
  timed <- run(function() fit_multisne(data_list = embed_list, perplexity_vec = 30, max_iter = 300))
  save_embedding(timed$value$embeddings$perplexity_30)
  fit <- timed$value$fit$perplexity_30
  extra <- c(paste("perplexity", 30), paste("max_iter", 300), paste("seed", rng_seed))
  if (!is.null(fit$iter)) {
    extra <- c(extra, paste("iter", fit$iter), paste("cap_hit", fit$iter >= 300), paste("converged", fit$iter < 300))
  } else {
    extra <- c(extra, paste("iter", "missing"), paste("cap_hit", "unknown"), paste("converged", FALSE))
  }
  save_record(timed$seconds, extra)
} else {
  stop(paste("unknown method", method))
}
cat("done", method, "\n")
