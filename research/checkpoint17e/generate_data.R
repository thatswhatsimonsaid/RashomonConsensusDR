# Draw one Checkpoint 17E realization.
# Swiss roll is the manuscript generator. Height is replayed from the same
# RNG stream because swiss_roll_dgp returns only t.
# S-curve uses the formula locked in Checkpoint 17C.
# Gaussian mixture is mixture_of_gaussians_dgp after set.seed.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: generate_data.R <dataset> <seed> <out_dir>")
dataset <- args[[1]]
seed <- as.integer(args[[2]])
out_dir <- args[[3]]
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

source("/home/ubuntu/coMDS/coMDS-manuscript/R/dgps.R")

write_matrix <- function(values, name) {
  write.table(values, file.path(out_dir, name), sep = ",", row.names = FALSE, col.names = FALSE)
}

if (dataset == "swiss") {
  n <- 400L
  t_max <- 3.4 * pi
  set.seed(seed)
  reference <- swiss_roll_dgp(n_samples = n, t_max = t_max)
  set.seed(seed)
  t <- runif(n, pi, t_max)
  height <- runif(n, -1, 1)
  raw <- cbind(t * cos(t), t * sin(t), height)
  noisy <- raw + matrix(rnorm(n * 3, sd = 0.1), ncol = 3)
  scaled <- scale(noisy)
  if (max(abs(as.matrix(scaled) - as.matrix(reference$X))) > 1e-10) {
    stop("replay does not match swiss_roll_dgp")
  }
  if (max(abs(t - reference$labels)) > 1e-10) {
    stop("latent t does not match swiss_roll_dgp labels")
  }
  arc_from <- function(value) 0.5 * (value * sqrt(value^2 + 1) + asinh(value))
  arc <- arc_from(t) - arc_from(pi)
  write_matrix(scaled, "X.csv")
  write_matrix(cbind(t, height), "latent_t_height.csv")
  write_matrix(arc, "arc_length.csv")
  writeLines("generating coordinates are t and height; arc_length.csv is the integral of sqrt(1+t^2) from pi", file.path(out_dir, "coordinate_note.txt"))
} else if (dataset == "scurve") {
  n <- 400L
  set.seed(seed)
  t <- runif(n, -1.5 * pi, 1.5 * pi)
  height <- runif(n, 0, 2)
  raw <- cbind(sin(t), height, sign(t) * (cos(t) - 1))
  noisy <- raw + matrix(rnorm(n * 3, sd = 0.1), ncol = 3)
  scaled <- scale(noisy)
  arc <- t - min(t)
  write_matrix(scaled, "X.csv")
  write_matrix(cbind(t, height), "latent_t_height.csv")
  write_matrix(arc, "arc_length.csv")
  writeLines("curve speed is 1, so arc length differs from t by a shift. Both scores are computed.", file.path(out_dir, "coordinate_note.txt"))
} else if (dataset == "gaussian") {
  set.seed(seed)
  drawn <- mixture_of_gaussians_dgp()
  write_matrix(as.matrix(drawn$X), "X.csv")
  write_matrix(as.integer(drawn$labels), "labels.csv")
  writeLines("no arc and no height", file.path(out_dir, "coordinate_note.txt"))
} else {
  stop(paste("unknown dataset", dataset))
}
cat("generated", dataset, seed, "\n")
