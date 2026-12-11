# Resume the Swiss-roll LoCoMDS grid after the authors' 5-worker script
# was killed by the cgroup (pid 44194, 2026-12-11 01:10:30 UTC).
#
# The data, the 16 input embeddings, Meta-Spec, Multi-SNE, and CoMDS are the
# objects written by the unmodified 02_swiss_roll_simulation.R. This driver
# only repeats fit_locomds. It uses the same function, the same grid, and the
# same eps and itmax. The worker count is 2 multisession processes because
# five workers at n = 1000 did not fit in this cgroup. The optimizer init is
# Torgerson, so the grid does not draw random numbers.

args <- commandArgs(trailingOnly = TRUE)
results_dir <- if (length(args) >= 1) args[[1]] else "/home/ubuntu/comds-results/swiss_roll"
n_workers <- if (length(args) >= 2) as.integer(args[[2]]) else 2L

library(future)
plan(multisession, workers = n_workers)
cat(sprintf("Using %s multisession workers\n", n_workers))

for (fname in list.files(here::here("R"), pattern = "\\.R$", full.names = TRUE)) {
  source(fname)
}

dgp_out <- readRDS(file.path(results_dir, "Swiss_roll.rds"))
dr_list <- readRDS(file.path(results_dir, "dimension_reduction_methods.rds"))
metaspec_out <- readRDS(file.path(results_dir, "metaspec.rds"))
multisne_out <- readRDS(file.path(results_dir, "multisne.rds"))
comds_out <- readRDS(file.path(results_dir, "comds.rds"))

taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
percentiles <- seq(0.1, 0.9, 0.1)
eps <- 1e-6
itmax <- 300
point_size <- 1

dist_list <- purrr::map(dr_list, ~ dist(.x))
cat("START locomds", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
locomds_out <- fit_locomds(
  dist_list, data = dgp_out$X, taus = taus, percentiles = percentiles,
  eps = eps, itmax = itmax, verbose = FALSE
)
saveRDS(locomds_out, file = file.path(results_dir, "locomds.rds"))
cat("SAVED locomds", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
cat("selected tau", locomds_out$best_fit$tau,
    "percentile", locomds_out$best_fit$percentile,
    "stress", locomds_out$best_fit$stress,
    "niter", locomds_out$best_fit$niter, "\n")

tuning_plt <- locomds_out$tuning$plot
ggplot2::ggsave(
  tuning_plt,
  filename = file.path(results_dir, "locomds_hyperparameter_trace.pdf"),
  width = 12, height = 6
)
locomds_plt <- purrr::map(
  locomds_out$fit,
  ~ as.data.frame(.x$gspace) |>
    setNames(paste("Component", 1:ncol(.x$gspace))) |>
    plot_dr(
      color = dgp_out$labels, point_size = point_size, blank_axes = TRUE
    ) +
    ggplot2::labs(
      title = sprintf("tau = %s, percentile = %s", .x$tau, .x$percentile)
    )
) |>
  patchwork::wrap_plots(
    ncol = length(percentiles), byrow = FALSE, guides = "collect"
  )
ggplot2::ggsave(
  locomds_plt,
  filename = file.path(results_dir, "locomds_hyperparameter_plots.pdf"),
  width = 2.6 * length(percentiles) + 1, height = 2.4 * length(taus)
)
plt_data_ls <- c(
  dr_list,
  list(
    "CoMDS" = comds_out$embeddings,
    "LoCoMDS" = locomds_out$embeddings,
    "Meta-Spec (kPCA)" = metaspec_out$embeddings$kPCA,
    "Meta-Spec (UMAP)" = metaspec_out$embeddings$UMAP,
    "Multi-SNE (perplexity = 30)" = multisne_out$embeddings$perplexity_30
  )
)
plt <- purrr::imap(
  plt_data_ls,
  ~ plot_dr(
    .x, color = dgp_out$labels, point_size = point_size, blank_axes = TRUE
  ) +
    ggplot2::labs(title = .y)
) |>
  patchwork::wrap_plots(ncol = 4, byrow = TRUE, guides = "collect")
ggplot2::ggsave(
  plt,
  filename = file.path(results_dir, "all_plots.pdf"),
  width = 12, height = 16
)
cat("END plots", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
