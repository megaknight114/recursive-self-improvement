# Reduced-epoch BCIL mechanism reproduction

Training used one fifth of the original epoch budget on an RTX 4090.

## Model and environment

- SILVR source commit 755c8605c0e58ae42a44e4e3310b13a0ab893574; its original image/task-conditioned Diffusion Policy (296,182,754 parameters), ResNet18, UNet widths 512/1024/2048, CLIP text features, 512x512 input, horizon 8, 100 DDPM inference steps.
- Exact MetaWorld commit 18118a28c06893da0f363786696cc792457b062b, MuJoCo 2.1.0, mujoco-py 2.1.2.14. Corner2 camera and camera position from SILVR code; 100 control steps with action repeat 3. Success if the simulator reports success on any executed step.
- Single seed 0; target handle-press. Initial teacher uses the published scripted MetaWorld policies on only the original eight seen tasks, 25 successful trajectories each. Target task is excluded. One door-close expert trajectory was used only for environment/profile validation; it is excluded from initialization and all online/pooled datasets. Profile model is discarded.

## Learning

- Initialization: 30 epochs instead of 150, effective batch 64, original AdamW and cosine warmup settings.
- Five online rounds, 30 policy rollouts per round, filter by ground-truth success; 10 supervised epochs instead of 50, effective batch 30 and learning rate 1e-4.
- Implemented a new driver because the published repository supplies policy/workspace code but no standalone BCIL rollout entrypoint. Replay policy uses the last 60 successful trajectories, borrowing the released SILVR buffer setting; it is an explicit implementation choice, not a claim that the BCIL baseline's replay policy is documented identically.
- Action/image normalizer is fit on initial demonstrations and then frozen across all rounds/comparators to prevent objective rescaling. Original online workspace refits normalization; freezing is a deliberate comparison adaptation.
- Use BF16 autocast, original float32 parameter storage, GroupNorm microbatch accumulation up to original effective batch sizes, cached frozen CLIP embeddings, and EMA policy for rollout/evaluation. Fixed-corpus denoising loss is evaluated in FP32. Text embeddings are padded consistently across the task set.
- If a round yields no new successes but its replay buffer is nonempty, train on that buffer; if there have been no successful rollouts at all, skip the update. No teacher assists the online agent.

## Comparator and measurements

- Preserve every online rollout, including failures; only verified successful trajectories enter training. Freeze the exact accepted multiset for comparison.
- Pooled model starts from the exact same post-initialization checkpoint, including raw/EMA parameters and optimizer state, and trains on all accepted trajectories. Match online optimizer-step count with effective batch 30; report sample counts and effective epochs separately. This short-optimization comparator is not a global optimum claim.
- Independent rollout success on fixed seeds 500000 through 500029, disjoint from initialization and collection. Evaluate initial and all five online checkpoints plus pooled. Evaluation rollouts never enter training.
- Reset audit: observations, joint positions and targets reproduced exactly even after intervening actions. Found and fixed legacy offscreen state synchronization: call sim.forward and select the current simulator's framebuffer before rendering. After switching among multiple simulators, mean pixel difference fell from about 8.11 to 0.000018 on the 0-255 scale. Tiny renderer rounding remains logged. Fixed-corpus fitting uses exact saved images.
- Fixed-corpus supervised noise-prediction MSE at initial/all-online/pooled checkpoints, identical action windows and two common noise/timestep seeds. This is a fitting loss on realized experience, not population generalization or a likelihood.
- EMA decay restarts at each training call as in the released workspace. The pooled comparator resets EMA decay at the same cumulative optimizer-step boundaries as the online stages. Additionally evaluate final-online and pooled raw parameters on the identical fixed objective.
- Record parameters, steps, wall time, own CUDA allocator peak and shared-device telemetry. Do not attribute the other user's GPU memory/utilization to this job.

Acceptance: actual process completion, dataset manifests/counts, finite loss, matched checkpoint/data provenance, held-out evaluations, plots and machine-readable results. If no successful online data are generated, report bootstrap failure and do not fabricate a pooled comparison.

Implementation reload: initialization completed five epochs before the render fix. Its full checkpoint (weights, EMA, optimizer, 1,565 steps and 100,000 samples) is retained, and the remaining 25 epochs resume from it. Resumption re-seeds data/noise draws; it is not claimed bitwise equivalent to uninterrupted training. Online and pooled start from the identical resulting initial checkpoint.

Physical microbatch increases from 8 to 32 after the other user's GPU jobs finished, while effective batches stay 64/30 and the model is unchanged. This reduces accumulation overhead. The initial profile describes microbatch 8; subsequent actual memory and throughput are logged separately.

## Bootstrap-calibrated follow-up

Target is handle-press, not door-close. Reuse the exact 30-epoch initial full checkpoint, without additional pretraining. Calibration evaluated only the initial EMA policy on eight disjoint states per task. Handle-press was the only unseen candidate with a success (1/8); seen-task candidates drawer-open and reach scored 2/8 and 1/8. Selection prioritized a nonzero unseen task, then proximity to 50%, before observing any follow-up learning results. Door-close continues separately and its null result is retained. Calibration states and trajectories never enter training or the fixed test. All other loop and comparator settings are identical. Both experiments use the same single RTX 4090; concurrent use is recorded.

## Runtime correction after round 4

The legacy simulator failed while creating an additional offscreen framebuffer after round-4 training. The complete round-4 checkpoint is retained. Subsequent rollout stages reuse a fixed pool of four simulator instances, resetting physical state and RNG for each episode. A 12-stage/48-episode regression verified stable context identity, exact observations/joints/targets after reset and mean rendered-image difference below 0.001/255 versus a fresh instance. Previously completed data and checkpoints are reused. Fixed-corpus FP32 evaluation uses batch 32, chosen before any final aligned evaluation, with the same corpus/order/noise seeds at every checkpoint; training batches are unchanged.
