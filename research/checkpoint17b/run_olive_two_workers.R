# Olive oil case study with two multisession workers.
#
# Same functions, seed, grid, eps, and itmax as
# coMDS-manuscript/scripts/03_real_data_application.R.
# The authors' script asks for five workers. Five workers at n = 1000 were
# killed by this cgroup, and the Swiss-roll grid is already using two, so
# this run uses two. The data file is the Zenodo olive matrix, already
# centered and scaled.

args <- commandArgs(trailingOnly = TRUE)
results_root <- if (length(args) >= 1) args[[1]] else "/home/ubuntu/comds-results"
data_path <- if (length(args) >= 2) args[[2]] else "/home/ubuntu/comds-data/olive/olive.RData"
n_workers <- if (length(args) >= 3) as.integer(args[[3]]) else 2L

set.seed(331)
library(future)
library(optparse)
for (fname in list.files(here::here("R"), pattern = "\\.R$", full.names = TRUE)) {
  source(fname)
}
plan(multisession, workers = n_workers)
cat(sprintf("Using %s multisession workers\n", n_workers))

RESULTS_DIR <- file.path(results_root, "olive")
dir.create(RESULTS_DIR, recursive = TRUE, showWarnings = FALSE)

dr_methods_list <- list(
  "PCA" = fit_pca,
  "MDS" = fit_mds,
  "Non-metric MDS" = fit_imds,
  "Sammon" = fit_sammon,
  "LLE" = fit_lle,
  "HLLE" = fit_hlle,
  "Isomap" = fit_isomap,
  "kPCA (sigma = 0.01)" = purrr::partial(fit_kpca, sigma = 0.01),
  "kPCA (sigma = 0.001)" = purrr::partial(fit_kpca, sigma = 0.001),
  "LEIM" = fit_leim,
  "UMAP (# neighbors = 30)" = purrr::partial(fit_umap, n_neighbors = 30),
  "UMAP (# neighbors = 50)" = purrr::partial(fit_umap, n_neighbors = 50),
  "tSNE (perplexity = 30)" = purrr::partial(fit_tsne, perplexity = 30),
  "tSNE (perplexity = 50)" = purrr::partial(fit_tsne, perplexity = 50),
  "PHATE (# neighbors = 30)" = purrr::partial(fit_phate, n_neighbors = 30),
  "PHATE (# neighbors = 50)" = purrr::partial(fit_phate, n_neighbors = 50)
)
taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
percentiles <- seq(0.1, 0.9, 0.1)
eps <- 1e-6
itmax <- 300
point_size <- 1

dgp_out <- real_data_dgp(path = data_path)
saveRDS(dgp_out, file.path(RESULTS_DIR, "olive.rds"))
cat("START dr", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
dr_list <- fit_dimension_reduction_methods(
  data = dgp_out$X, methods_list = dr_methods_list
)
saveRDS(dr_list, file.path(RESULTS_DIR, "dimension_reduction_methods.rds"))
metaspec_out <- fit_metaspec(data_list = dr_list)
saveRDS(metaspec_out, file.path(RESULTS_DIR, "metaspec.rds"))
multisne_out <- fit_multisne(
  data_list = dr_list, perplexity_vec = 30, max_iter = itmax
)
saveRDS(multisne_out, file.path(RESULTS_DIR, "multisne.rds"))
dist_list <- purrr::map(dr_list, ~ dist(.x))
comds_out <- fit_comds(dist_list, eps = eps, itmax = itmax, verbose = FALSE)
saveRDS(comds_out, file.path(RESULTS_DIR, "comds.rds"))
cat("START locomds", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
locomds_out <- fit_locomds(
  dist_list, data = dgp_out$X, taus = taus, percentiles = percentiles,
  eps = eps, itmax = itmax, verbose = FALSE
)
saveRDS(locomds_out, file.path(RESULTS_DIR, "locomds.rds"))
cat("selected tau", locomds_out$best_fit$tau,
    "percentile", locomds_out$best_fit$percentile,
    "stress", locomds_out$best_fit$stress,
    "niter", locomds_out$best_fit$niter, "\n")

eval_out <- evaluate_dr_methods(
  embed_list = c(
    dr_list,
    list(
      "CoMDS" = comds_out$embeddings,
      "LoCoMDS" = locomds_out$embeddings,
      "Meta-Spec (kPCA)" = metaspec_out$embeddings$kPCA,
      "Meta-Spec (UMAP)" = metaspec_out$embeddings$UMAP,
      "Multi-SNE (perplexity = 30)" = multisne_out$embeddings$perplexity_30
    )
  ),
  data = dgp_out$X,
  labels = dgp_out$labels
)
saveRDS(eval_out, file.path(RESULTS_DIR, "evaluation_results.rds"))
rf_accuracy <- vapply(eval_out$rf, function(x) x$pred_accuracy[[1]], numeric(1))
means <- data.frame(
  method = eval_out$.method_name,
  triplet = eval_out$triplet,
  spearman = eval_out$spearman,
  lcmc_local = eval_out$lcmc_local,
  rf_accuracy = rf_accuracy
)
write.csv(means, file.path(RESULTS_DIR, "evaluation_means.csv"), row.names = FALSE)
print(means, n = 25)

consensus_names <- c(
  "CoMDS", "LoCoMDS",
  "Meta-Spec (kPCA)", "Meta-Spec (UMAP)", "Multi-SNE (perplexity = 30)"
)
tuning_plt <- locomds_out$tuning$plot
ggplot2::ggsave(
  tuning_plt,
  filename = file.path(RESULTS_DIR, "locomds_hyperparameter_trace.pdf"),
  width = 12, height = 6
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
  ~ plot_dr(.x, color = dgp_out$labels, point_size = point_size, blank_axes = TRUE) +
    ggplot2::labs(title = .y)
) |>
  patchwork::wrap_plots(ncol = 4, byrow = TRUE, guides = "collect")
ggplot2::ggsave(
  plt, filename = file.path(RESULTS_DIR, "all_plots.pdf"), width = 12, height = 16
)
cat("END olive", format(Sys.time(), tz = "UTC", usetz = TRUE), "\n")
