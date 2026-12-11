# Draw the Checkpoint 17C Swiss roll from the manuscript generator.
# The height coordinate is replayed from the same RNG stream because
# swiss_roll_dgp returns only t.

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[[1]] else stop("out dir required")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

source("/home/ubuntu/coMDS/coMDS-manuscript/R/dgps.R")

n <- 400L
t_max <- 3.4 * pi

set.seed(331)
reference <- swiss_roll_dgp(n_samples = n, t_max = t_max)

set.seed(331)
t <- runif(n, pi, t_max)
height <- runif(n, -1, 1)
x <- t * cos(t)
y <- t * sin(t)
raw <- cbind(x, y, height)
noisy <- raw + matrix(rnorm(n * 3, sd = 0.1), ncol = 3)
scaled <- scale(noisy)

if (max(abs(as.matrix(scaled) - as.matrix(reference$X))) > 1e-10) {
  stop("replay does not match swiss_roll_dgp")
}
if (max(abs(t - reference$labels)) > 1e-10) {
  stop("latent t does not match swiss_roll_dgp labels")
}

write.table(scaled, file.path(out_dir, "X.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.table(noisy, file.path(out_dir, "observed_xyz.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
write.table(cbind(t, height), file.path(out_dir, "latent_t_height.csv"), sep = ",", row.names = FALSE, col.names = FALSE)
cat("n", n, "t_max", t_max, "seed", 331, "\n")
cat("X range", range(scaled), "\n")
