# Plot and tabulate the olive run from the saved RDS files.
# The fit already finished. This does not refit CoMDS or LoCoMDS.

args <- commandArgs(trailingOnly = TRUE)
results_dir <- if (length(args) >= 1) args[[1]] else "/home/ubuntu/comds-results/olive"

for (fname in list.files(here::here("R"), pattern = "\\.R$", full.names = TRUE)) {
  source(fname)
}

dgp_out <- readRDS(file.path(results_dir, "olive.rds"))
dr_list <- readRDS(file.path(results_dir, "dimension_reduction_methods.rds"))
metaspec_out <- readRDS(file.path(results_dir, "metaspec.rds"))
multisne_out <- readRDS(file.path(results_dir, "multisne.rds"))
comds_out <- readRDS(file.path(results_dir, "comds.rds"))
locomds_out <- readRDS(file.path(results_dir, "locomds.rds"))
eval_out <- readRDS(file.path(results_dir, "evaluation_results.rds"))

point_size <- 1
taus <- c(10, 5, 1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001)
percentiles <- seq(0.1, 0.9, 0.1)

rf_accuracy <- vapply(eval_out$rf, function(x) x$pred_accuracy[[1]], numeric(1))
means <- data.frame(
  method = eval_out$.method_name,
  triplet = eval_out$triplet,
  spearman = eval_out$spearman,
  lcmc_local = eval_out$lcmc_local,
  rf_accuracy = rf_accuracy
)
write.csv(means, file.path(results_dir, "evaluation_means.csv"), row.names = FALSE)
print(means, row.names = FALSE)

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
  plt, filename = file.path(results_dir, "all_plots.pdf"), width = 12, height = 16
)
tuning_plt <- locomds_out$tuning$plot
ggplot2::ggsave(
  tuning_plt,
  filename = file.path(results_dir, "locomds_hyperparameter_trace.pdf"),
  width = 12, height = 6
)
cat("plots written\n")
