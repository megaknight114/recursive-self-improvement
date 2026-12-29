import time

import imageio.v2 as imageio
import numpy as np
import torch

from common import (OUT, TARGET, EPISODE_LENGTH, make_env, reset_env, frame,
                    step_env, save_trajectory, dump, log, seed_all)
from model_train import DEVICE, PROMPTS

# This legacy environment's close() only destroys a human viewer. Keep the four
# offscreen contexts alive and reset their physical state between episodes/stages.
# Repeatedly constructing them otherwise accumulates native graphics resources.
_ENV_POOLS = {}


@torch.no_grad()
def rollout_batch(policy, embeddings, seeds, stage, save_data=False, task=TARGET):
    """Batched policy inference, independent simulator instances and fixed resets."""
    dest = OUT / 'rollouts' / stage
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / 'results.json'
    if manifest.exists():
        import json
        previous = json.loads(manifest.read_text())
        assert [r['seed'] for r in previous['episodes']] == list(seeds)
        return previous
    start = time.monotonic()
    policy.eval()
    if task not in _ENV_POOLS:
        _ENV_POOLS[task] = [make_env(task, seed) for seed in seeds[:4]]
    envs = _ENV_POOLS[task]
    outcomes = []
    for offset in range(0, len(seeds), len(envs)):
        batch_seeds = seeds[offset:offset+len(envs)]
        active = envs[:len(batch_seeds)]
        for e,s in zip(active, batch_seeds):
            reset_env(e, s)
        # Distinct rollout noise by collection round; fixed noise for held-out eval.
        torch.manual_seed(int(batch_seeds[0]))
        torch.cuda.manual_seed_all(int(batch_seeds[0]))
        images = [[] for e in active]
        actions = [[] for e in active]
        successes = [[] for e in active]
        rewards = [0. for e in active]
        act_chunk = None
        for t in range(EPISODE_LENGTH):
            frames = [frame(e) for e in active] if save_data or t % 8 == 0 else None
            if t % 8 == 0:
                x = torch.from_numpy(np.stack(frames)).permute(0,3,1,2).float().to(DEVICE)/255.
                obs = {'image': x[:,None]}
                emb = embeddings[PROMPTS.index(task):PROMPTS.index(task)+1].expand(len(active), -1, -1)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    act_chunk = policy.predict_action(obs, emb)['action'].float().cpu().numpy()
                assert np.isfinite(act_chunk).all()
            for j,e in enumerate(active):
                a = np.clip(act_chunk[j,t%8], -1, 1).astype(np.float32)
                _, r, success, _ = step_env(e, a)
                rewards[j] += r
                successes[j].append(success)
                if save_data:
                    images[j].append(frames[j])
                    actions[j].append(a)
        for j,s in enumerate(batch_seeds):
            good = any(successes[j])
            row = dict(task=task, seed=int(s), success=good, source=stage,
                       reward_sum=rewards[j], steps=EPISODE_LENGTH, action_repeat=3,
                       success_steps=[i for i,x in enumerate(successes[j]) if x])
            if save_data:
                path = dest / f'episode_{s:07d}.zarr'
                save_trajectory(path, images[j], actions[j], row)
                row['path'] = str(path)
                # Keep one successful and one unsuccessful video per stage when available.
                video_path = dest / ('success.mp4' if good else 'failure.mp4')
                if not video_path.exists():
                    imageio.mimsave(video_path, images[j][::2], fps=10)
            outcomes.append(row)
        log('rollout_progress', stage=stage, episodes=len(outcomes), total=len(seeds),
            successes=sum(int(r['success']) for r in outcomes),
            elapsed_seconds=time.monotonic()-start)
    result = dict(stage=stage, task=task, episodes=outcomes,
                  success_rate=float(np.mean([r['success'] for r in outcomes])),
                  successes=sum(int(r['success']) for r in outcomes), n=len(seeds),
                  elapsed_seconds=time.monotonic()-start)
    dump(manifest, result)
    log('rollout_complete', **{k:v for k,v in result.items() if k != 'episodes'})
    return result

