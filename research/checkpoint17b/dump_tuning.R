# Summarize a saved LoCoMDS grid. Does not refit anything.
args <- commandArgs(trailingOnly = TRUE)
src <- args[[1]]
out <- args[[2]]
loco <- readRDS(file.path(src, "locomds.rds"))
fits <- loco$fit
rows <- lapply(fits, function(x) {
  emb <- scale(x$gspace)
  rounded <- round(emb, 3)
  nunique <- apply(rounded, 2, function(col) length(unique(col)))
  data.frame(
    tau = x$tau,
    percentile = x$percentile,
    stress = unname(x$stress),
    niter = unname(x$niter),
    nunique_min = min(nunique),
    stringsAsFactors = FALSE
  )
})
fit_df <- do.call(rbind, rows)
lcmc <- loco$tuning$lcmc
best_k <- lcmc |>
  dplyr::group_by(tau, percentile) |>
  dplyr::slice_max(adjusted_lcmc, n = 1, with_ties = FALSE) |>
  dplyr::ungroup()
k_prime <- best_k |>
  dplyr::count(k) |>
  dplyr::slice_max(n, n = 1, with_ties = FALSE) |>
  dplyr::pull(k)
ranked <- lcmc |>
  dplyr::filter(k < k_prime) |>
  dplyr::group_by(tau, percentile) |>
  dplyr::summarise(max_adjusted_lcmc = max(adjusted_lcmc), .groups = "drop") |>
  dplyr::arrange(dplyr::desc(max_adjusted_lcmc))
table <- dplyr::left_join(fit_df, best_k, by = c("tau", "percentile")) |>
  dplyr::left_join(ranked, by = c("tau", "percentile")) |>
  dplyr::arrange(dplyr::desc(max_adjusted_lcmc))
table$selected <- table$tau == loco$best_fit$tau &
  table$percentile == loco$best_fit$percentile
table$passes_distinct <- table$nunique_min >= 0.01 * nrow(loco$embeddings)
dir.create(dirname(out), recursive = TRUE, showWarnings = FALSE)
write.csv(table, out, row.names = FALSE)
cat("k_prime", k_prime, "\n")
cat("selected tau", loco$best_fit$tau, "percentile", loco$best_fit$percentile,
    "stress", loco$best_fit$stress, "niter", loco$best_fit$niter, "\n")
print(utils::head(table, 12))
cat("hit itmax", sum(table$niter >= 300), "of", nrow(table), "\n")
cat("failed distinct", sum(!table$passes_distinct), "\n")
