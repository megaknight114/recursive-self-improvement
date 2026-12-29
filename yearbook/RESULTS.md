# Uninterrupted Yearbook RSI

The same original runs were extended from 2,048 to 16,384 rounds, with each run's noise level fixed throughout. All 29,752 tasks remained eligible for each next-task choice. Each selected task received one exact-fit update. Positive-noise policies and IID each have 128 runs; the deterministic zero-noise policy is computed once.

| Feedback noise | Mean R at 2,048 | Mean R at 16,384 | Loss SD at 16,384 |
|---|---:|---:|---:|
| 0 | 0.668876 | 0.668876 | 0 |
| 1e-5 | 0.668678 | 0.668231 | 0.000064 |
| 1e-4 | 0.669036 | 0.668264 | 0.000062 |
| 1e-3 | 0.670390 | 0.669664 | 0.000599 |
| 1e-2 | 0.679576 | 0.680098 | 0.004156 |
| 1e-1 | 0.751408 | 0.754527 | 0.030522 |
| IID | 1.328974 | 1.335097 | 0.356975 |

Each table entry averages per-round statistics over the last 256 rounds at the indicated endpoint. Loss SD is across runs at a given round. R is the acquisition-pool population loss, not held-out loss; the separate held-out results are included in the CSVs. The joint least-squares minimum is R*=0.6680321455994719.

The zero-noise plateau persists. The two smallest positive noise levels continue to improve and pass the zero-noise plateau. The larger levels show modest late mean deterioration relative to the earlier endpoint, while individual trajectories keep fluctuating. Comparing the final two 4,096-round windows does not identify a clear continued increase for either of the two largest noise levels.

For sigma=0.01, mean R over rounds 12,289–16,384 exceeds the old tail (1,793–2,048) by 0.000772, with an exploratory run-paired approximate 95% interval [0.000348, 0.001196]. For sigma=0.1, the corresponding increase is 0.003361 [0.001504, 0.005217]. Against rounds 8,193–12,288 instead, the differences are -0.000142 [-0.000417, 0.000134] and 0.000435 [-0.000783, 0.001652]. These intervals condition on the dataset split, use runs rather than rounds as independent units, and do not correct for multiple comparisons.

This supports continued low-noise progress and mild high-noise reversal followed by persistent fluctuations over the observed horizon. It does not establish indefinite degradation, a stationary law, or a claim about how commonly either behavior occurs across tasks.

Verification: all original selected-task prefixes match; all original losses match exactly; all completed blocks contain 16,384 updates; maximum exact-fit residual is 2.55e-15; no population loss is below R* beyond numerical tolerance. Figures were visually inspected. See README.md for reproduction instructions and definitions.
