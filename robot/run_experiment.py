"""Reduced-epoch BCIL loop and fixed-realized-data pooled counterfactual."""
import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import OUT, SEEN, TARGET, dump, log, seed_all, trajectory_meta
from model_train import (DEVICE, PROMPTS, make_policy, get_embeddings, make_normalizer,
                         train, save_checkpoint, load_checkpoint, fixed_loss)
from rollouts import rollout_batch

ROUNDS = 5
INIT_EPOCHS = 30
ONLINE_EPOCHS = 10
ROLLOUTS = 30
BUFFER = 60
TEST_SEEDS = list(range(500000, 500030))


def jsonread(path):
    return json.loads(Path(path).read_text())


def release(*args):
    gc.collect()
    torch.cuda.empty_cache()


def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=True)
    seed_all(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    paths = jsonread(OUT / 'demonstrations.json')
    assert len(paths) == 200
    counts = {t: 0 for t in SEEN}
    for p in paths:
        meta, n = trajectory_meta(p)
        assert meta['source'] == 'scripted_initialization' and meta['success']
        assert meta['task'] in SEEN and n == 100
        counts[meta['task']] += 1
    assert set(counts.values()) == {25}
    configuration = dict(seed=0, target=TARGET, seen_tasks=SEEN, initial_episodes=counts,
                         initial_epochs=INIT_EPOCHS, online_epochs=ONLINE_EPOCHS,
                         rounds=ROUNDS, rollouts_per_round=ROLLOUTS, replay_successes=BUFFER,
                         independent_test_seeds=TEST_SEEDS, image_size=512,
                         diffusion_sampling_steps=100, action_horizon=8,
                         rollout_action_repeat=3, rollout_control_steps=100,
                         initial_effective_batch=64, update_effective_batch=30,
                         microbatch=32, precision='bf16 training/inference; fp32 fixed loss',
                         normalizer='fixed from initial demonstrations',
                         comparator='same initial full checkpoint; same realized successful data; matched optimizer steps')
    dump(OUT / 'config.json', configuration)
    emb = get_embeddings()
    initial = OUT / 'checkpoints' / 'initial.pt'
    if not initial.exists():
        latest = OUT / 'checkpoints' / 'pretrain_latest.pt'
        resumed_epoch = 0
        if latest.exists():
            model, ema, opt, state = load_checkpoint(latest)
            resumed_epoch = state['epochs_completed']
            log('initialization_resume', completed_epochs=resumed_epoch)
        else:
            model = make_policy()
            model.set_normalizer(make_normalizer(paths))
            ema = copy.deepcopy(model)
            model.to(DEVICE)
            ema.to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.95,.999),
                                   eps=1e-8, weight_decay=1e-6)
        profile = dict(parameters=sum(p.numel() for p in model.parameters()))
        log('initial_model', **profile)
        stats = train(model, ema, opt, paths, emb, INIT_EPOCHS, 64, 'initialization', 0,
                      initial=True, resume_epoch=resumed_epoch)
        save_checkpoint(initial, model, ema, opt, **stats)
        del model, ema, opt
        release()
    model, ema, opt, init_meta = load_checkpoint(initial)
    initial_eval = rollout_batch(ema, emb, TEST_SEEDS, 'test_round_00')
    metrics = [dict(round=0, heldout_success=initial_eval['success_rate'], collected_successes=None)]
    accepted, total_steps, total_samples = [], 0, 0
    ema_resets = []
    for rnd in range(1, ROUNDS+1):
        ckpt = OUT / 'checkpoints' / f'round_{rnd:02d}.pt'
        collection = rollout_batch(ema, emb,
                                   list(range(200000+rnd*1000, 200000+rnd*1000+ROLLOUTS)),
                                   f'collection_round_{rnd:02d}', save_data=True)
        new = [e['path'] for e in collection['episodes'] if e['success']]
        accepted += new
        if ckpt.exists():
            del model, ema, opt
            release()
            model, ema, opt, stats = load_checkpoint(ckpt)
        elif accepted:
            stats = train(model, ema, opt, accepted[-BUFFER:], emb, ONLINE_EPOCHS, 30,
                          f'online_round_{rnd:02d}', 100+rnd)
            save_checkpoint(ckpt, model, ema, opt, **stats, round=rnd,
                            adopted=new, replay=accepted[-BUFFER:])
        else:
            # No pseudo-data are added and no oracle teacher intervenes in the loop.
            stats = dict(steps=0, samples=0, stage=f'online_round_{rnd:02d}', no_new_success=True)
            save_checkpoint(ckpt, model, ema, opt, **stats, round=rnd, adopted=[], replay=accepted[-BUFFER:])
            log('update_skipped', round=rnd, reason='no_new_successful_trajectory')
        if stats['steps']:
            ema_resets.append(total_steps)
        total_steps += stats['steps']
        total_samples += stats['samples']
        evaluation = rollout_batch(ema, emb, TEST_SEEDS, f'test_round_{rnd:02d}')
        metrics.append(dict(round=rnd, heldout_success=evaluation['success_rate'],
                            collected_successes=len(new), adopted_total=len(accepted)))
        dump(OUT / 'online_metrics.json', metrics)
        dump(OUT / 'adopted_trajectories.json', accepted)
    del model, ema, opt
    release()
    if not accepted:
        dump(OUT / 'result.json', dict(status='complete_no_successful_online_data',
             conclusion='The reduced-epoch initializer did not bootstrap this held-out task; pooled comparison is undefined.',
             online_metrics=metrics, elapsed_seconds=time.monotonic()-started))
        log('experiment_complete', status='no_successful_online_data')
        return
    # Freeze the realized data before any offline comparator is trained.
    manifest = []
    for p in accepted:
        meta, n = trajectory_meta(p)
        manifest.append(dict(path=p, seed=meta['seed'], task=meta['task'], windows=n))
    dump(OUT / 'frozen_corpus.json', dict(trajectories=manifest,
         manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
         weighting='uniform over action-window starts; equal episode length',
         online_steps=total_steps, online_samples=total_samples,
         ema_reset_steps=ema_resets))
    pooled = OUT / 'checkpoints' / 'pooled.pt'
    if not pooled.exists():
        model, ema, opt, _ = load_checkpoint(initial)
        n = sum(m['windows'] for m in manifest)
        epochs = math.ceil(total_steps / math.ceil(n/30))
        stats = train(model, ema, opt, accepted, emb, epochs, 30, 'pooled', 999,
                      max_steps=total_steps, ema_reset_steps=ema_resets)
        save_checkpoint(pooled, model, ema, opt, **stats, matched_online_steps=total_steps)
        del model, ema, opt
        release()
    model, ema, opt, _ = load_checkpoint(pooled)
    pooled_eval = rollout_batch(ema, emb, TEST_SEEDS, 'test_pooled')
    del model, ema, opt
    release()
    aligned = []
    for name in ['initial'] + [f'round_{r:02d}' for r in range(1,ROUNDS+1)] + ['pooled']:
        result_path = OUT / 'aligned' / f'{name}.json'
        if result_path.exists():
            result = jsonread(result_path)
        else:
            model, ema, opt, _ = load_checkpoint(OUT / 'checkpoints' / f'{name}.pt', need_optimizer=False)
            result = dict(checkpoint=name, **fixed_loss(ema, accepted, emb))
            dump(result_path, result)
            del model, ema, opt
            release()
        aligned.append(result)
        log('aligned_loss', **result)
    result = dict(status='complete', online_metrics=metrics, aligned_loss=aligned,
                  pooled_heldout_success=pooled_eval['success_rate'],
                  adopted_trajectories=len(accepted), online_steps=total_steps,
                  elapsed_seconds=time.monotonic()-started)
    dump(OUT / 'result.json', result)
    log('experiment_complete', status='complete', adopted_trajectories=len(accepted))


if __name__ == '__main__':
    main()
