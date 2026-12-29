# Full 512-problem trajectories

All 21 points (initial model and rounds 1–20) use the identical ordered set of 512 held-out multiplication problems. The dashed lines are the pooled endpoint on those same problems. No new training was performed.

Accuracy is one greedy answer per problem. NLL averages the per-token loss of a fixed reference solution within each problem, then averages across problems. Reference NLL also depends on solution wording and format, so it is not equivalent to mathematical correctness.

| Round | Correct / 512 | Accuracy | Reference NLL |
|---:|---:|---:|---:|
| 0 | 256 | 50.0000% | 1.067152 |
| 1 | 286 | 55.8594% | 1.714584 |
| 2 | 428 | 83.5938% | 1.626551 |
| 3 | 443 | 86.5234% | 1.496356 |
| 4 | 429 | 83.7891% | 1.393423 |
| 5 | 453 | 88.4766% | 1.380073 |
| 6 | 451 | 88.0859% | 1.530544 |
| 7 | 447 | 87.3047% | 1.310063 |
| 8 | 468 | 91.4062% | 1.335310 |
| 9 | 463 | 90.4297% | 1.475912 |
| 10 | 458 | 89.4531% | 1.454693 |
| 11 | 418 | 81.6406% | 1.350669 |
| 12 | 461 | 90.0391% | 1.313402 |
| 13 | 464 | 90.6250% | 1.288962 |
| 14 | 455 | 88.8672% | 1.358981 |
| 15 | 459 | 89.6484% | 1.352446 |
| 16 | 464 | 90.6250% | 1.436426 |
| 17 | 461 | 90.0391% | 1.289820 |
| 18 | 449 | 87.6953% | 1.233555 |
| 19 | 450 | 87.8906% | 1.448195 |
| 20 | 410 | 80.0781% | 1.228842 |
| Pooled | 445 | 86.9141% | 1.351426 |

Saved endpoint evaluations and even-round 128-problem prefixes are reused. Each worker reproduced all output fields for 64 known endpoint problems and checked reference NLL before evaluating missing problems. Checkpoint hashes, probe hashes, frozen source hashes, raw generations, per-problem losses and audit results are retained.

This is a single finite training trajectory. Averaging over test problems does not estimate an expectation over training trajectories.
