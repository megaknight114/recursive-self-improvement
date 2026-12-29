# Recursive self-improvement

If a learner creates its own training data, how much does it matter when those data are used? We compared fitting each batch as it arrived with restarting from the same initialization and fitting the complete collection.

## Verified arithmetic self-training

Qwen2.5-3B-Instruct generated multiplication questions and attempted solutions for 20 rounds. We verified the final integer answers before LoRA training. The pooled run reused the same 458 accepted demonstrations. Evaluation used one greedy response on each of 512 fixed held-out problems.

| Checkpoint | Correct | Accuracy |
|---|---:|---:|
| Initial | 256 | 50.00% |
| Sequential, round 19 | 450 | 87.89% |
| Sequential, round 20 | 410 | 80.08% |
| Pooled endpoint | 445 | 86.91% |

The 35-answer gap at round 20 depends on the endpoint. One round earlier the ordering reversed. This is one training trajectory, with the realized data held fixed and no claim of matched optimization cost.

![Accuracy and reference loss over twenty rounds](math/full512_curve/curve512.png)

[Protocol](math/PROTOCOL.md) · [Self-training loop](math/closed_loop.py) · [Held-out curves](math/full512_curve/RESULTS.md)

## Related studies

- [Greedy task selection](theory/Greedy_RSI_Distribution_Structure.md). In a finite noiseless least-squares setting with orthogonal coordinate groups, exact fits reset one coordinate at a time. Greedy selection can collect the largest available gains first. The working note also treats the role of covariance and orientation.
- [Search and distillation](theory/rsi_bellman_probe.py). Small tree simulations compare exact and imperfect feedback. The [summary](theory/rsi_bellman_probe_results.json) excludes individual simulated traces.
- [Yearbook](yearbook/RESULTS.md). Fixed-noise selection experiments continued to 16,384 rounds.
- [Robot self-training](robot/PROTOCOL.md). In a reduced-budget MetaWorld handle-press pilot, sequential and pooled policies each succeeded on 16 of 30 starts. Each solved one start missed by the other. One training seed limits interpretation.

The theory and pilots have different assumptions. The code preserves the training and analysis logic. Use only trusted model files and experiment configurations. The original training pipeline evaluates expressions in its local configuration. Original models, demonstration files, per-round adapters, Yearbook features and third-party simulator assets must be supplied separately.

## Check the archive

Compare all 21 arithmetic checkpoints against the trajectory record and check the robot pair counts. To run five additional model-free tests, use `cd math && python3 -m unittest test_mechanism`. Run from the repository root with Python 3.10 or later. The check uses the standard library and does not require a GPU.

```sh
python3 verify.py
```

The script checks the files listed in `SHA256SUMS` and the recorded measurements. Full training and independent proof review are outside the scope of this check.
