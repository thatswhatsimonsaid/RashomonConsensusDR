# Checkpoint 17A.2 — Cost of a full reproduction

The two prespecified USPS fits, pairs already on disk, took 164 and 163 seconds on this 4-core CPU with no GPU. An earlier uncached USPS fit took about 3.5 minutes. Appendix E's pool is 47 weights and 5 seeds, which is 235 embeddings per method and per task.

At 164 seconds each, the USPS parametric PaCMAP PCA pool is about 10.7 hours on this machine, plus a few minutes to build pairs once per seed. That is one cell of the design. Five methods and two tasks, at the same per-fit cost, are about 107 hours on USPS alone. MNIST and FMNIST have 70,000 rows against USPS's 9,298, about 7.5 times as many, and the epoch loop walks the rows in batches. This note does not treat 7.5 as a measured MNIST runtime. It is large enough that a full image-dataset reproduction is not a job for this VM.

Appendix E's machine is a Xeon Gold 5317 and an NVIDIA A5000, and the runtime note says several embeddings can run concurrently on one GPU so the wall time does not grow linearly with the pool. That is the appropriate place to run the 47-by-5 grids. This checkpoint did not submit that job and did not spend on a GPU.

What this CPU session did run, and kept, is the archived USPS slice plus weights 0.5 and 5 at seed 0. The question those two weights were asked — where the terminal objective leaves the flat region — is answered on seed 0: still near the minimum at 0.5, 0.056 above it at 1, and 0.37 above it at 5. Filling the rest of the λ grid on one seed would trace the same curve more finely. It would not supply the other four seeds, the concept task, or the other methods, and it would not identify the USPS file or the Table 1 aggregation. Those are the blockers in `CHECKPOINT_17A2_STATUS.md`.
