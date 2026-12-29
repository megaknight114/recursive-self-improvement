# Yearbook fixed-policy continuation

Each trajectory continues the corresponding previously reported 2,048-round task-level Yearbook run to 16,384 rounds. The feedback noise sigma stays fixed at 0, 1e-5, 1e-4, 1e-3, 1e-2 or 1e-1. Every round considers all 29,752 labeled acquisition-pool portraits, selects the smallest estimated next population loss, and performs one minimum-change exact fit. All trajectories start at zero and every previously selected portrait remains eligible. The budget counts internalization updates. Candidate scoring uses labeled population moments.

The 17-dimensional model, training-derived feature preprocessing, split seed, 7,437 independent held-out portraits, and random streams match the previous experiment. The old selected-task histories reconstruct each endpoint. Advancing the original random generators reconstructs their exact state. The noisy selector at the final original round is checked against its saved selected task. Prefix losses and selected task histories are checked again after completion. The uniform IID baseline is also continued.

Every positive-noise setting and IID has 128 independent trajectories. At zero noise with a fixed start and tie order, the process is deterministic and is calculated once. Loss SD is its distribution across trajectories at a fixed round. Each tail value in summary.csv averages the final 256 rounds at that checkpoint.

natural_run.png shows mean population loss, mean excess above joint least squares, across-run loss SD, and an individual late trajectory. All four panels display per-round statistics without temporal smoothing. The fourth panel displays the first sigma=0.01 run and the ensemble mean. The choice of this run index was fixed before inspecting its late trajectory. late_detail.png uses 256-round trailing averages. At sigma=0 the SD is exactly zero. On logarithmic axes SD values below 1e-12 are omitted.

late_changes.csv compares mean loss over rounds 12,289–16,384 with the previous reported tail (1,793–2,048) and with rounds 8,193–12,288. Differences are computed within each run, then averaged across independent runs. Approximate 95% intervals use mean ± 1.96 standard errors across run-level differences. These exploratory intervals are conditional on this dataset split and do not correct for multiple comparisons. Repeated rounds are not treated as independent samples.

The fixed finite horizon permits observation of continued progress, stable fluctuations or reversal over this interval. It does not establish convergence of an invariant law or the behavior at arbitrarily large times.

Reproduce with Python 3, NumPy and Matplotlib from this directory:

    python3 run_base.py inputs/features.npz original_blocks --workers 7
    python3 extend.py inputs/features.npz original_blocks blocks --rounds 16384 --workers 7
    python3 analyze.py inputs/features.npz blocks original_blocks

Existing checkpoints in blocks retain the model state and random-generator state for resumption. Use an empty directory for a fresh run or changed experiment configuration. Source dataset is the original aligned Yearbook portraits, https://shiry.eecs.berkeley.edu/yearbooks/. The packaged features are the existing derived 4-by-4 grayscale pixels and labels, followed by identical preprocessing during each run.
