"""Original SILVR BCIL policy, with transparent shortened training loops."""
import copy
import json
import math
import os
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import CLIPTextModel, CLIPTokenizer

from common import ROOT, OUT, SEEN, TARGET, TrajectoryDataset, dump, log, seed_all
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.model.diffusion.ema_model import EMAModel

PROMPTS = SEEN + [TARGET]
DEVICE = 'cuda:0'


def make_policy():
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    base = ROOT / 'upstream' / 'diffusion_policy' / 'config'
    cfg = OmegaConf.load(base / 'train_diffusion_unet_image_workspace_mw.yaml')
    task = OmegaConf.load(base / 'task' / 'mw_image.yaml')
    cfg.task = task
    return hydra.utils.instantiate(cfg.policy)


def get_embeddings():
    path = OUT / 'text_embeddings.pt'
    if path.exists():
        obj = torch.load(path, map_location='cpu', weights_only=False)
        assert obj['prompts'] == PROMPTS
        return obj['embedding'].to(DEVICE)
    tokenizer = CLIPTokenizer.from_pretrained('openai/clip-vit-base-patch32')
    encoder = CLIPTextModel.from_pretrained('openai/clip-vit-base-patch32').eval()
    with torch.no_grad():
        tok = tokenizer([p.replace('-', ' ') for p in PROMPTS], padding=True,
                        truncation=True, max_length=128, return_tensors='pt')
        emb = encoder(**tok).last_hidden_state.detach()
    OUT.mkdir(exist_ok=True)
    torch.save(dict(prompts=PROMPTS, embedding=emb), path)
    return emb.to(DEVICE)


def make_normalizer(paths):
    import zarr
    action = np.concatenate([zarr.open_group(str(p), mode='r')['action'][:] for p in paths])
    n = LinearNormalizer()
    n.fit({'action': action}, last_n_dims=1, mode='limits')
    n['image'] = get_image_range_normalizer()
    return n


def save_checkpoint(path, model, ema, optimizer=None, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    payload = dict(model=model.state_dict(), ema=ema.state_dict(), meta=meta)
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    torch.save(payload, tmp)
    os.replace(tmp, path)
    dump(path.with_suffix('.json'), meta)


def load_checkpoint(path, need_optimizer=True):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    model = make_policy()
    model.load_state_dict(obj['model'])
    ema = copy.deepcopy(model)
    ema.load_state_dict(obj['ema'])
    model.to(DEVICE)
    ema.to(DEVICE).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.95, .999),
                           eps=1e-8, weight_decay=1e-6)
    if need_optimizer and 'optimizer' in obj:
        opt.load_state_dict(obj['optimizer'])
    meta = obj['meta']
    del obj
    return model, ema, opt, meta


def train(model, ema_model, optimizer, paths, embeddings, epochs, batch_size,
          stage, seed, initial=False, max_steps=None, microbatch=32, resume_epoch=0,
          ema_reset_steps=None):
    dataset = TrajectoryDataset(paths, PROMPTS)
    assert len(dataset) > 0
    seed_all(seed)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, persistent_workers=True, generator=gen)
    ema = EMAModel(ema_model, power=.75)
    total_steps = len(loader)*epochs if max_steps is None else max_steps
    optimizer.zero_grad(set_to_none=True)
    steps, samples = resume_epoch*len(loader), resume_epoch*len(dataset)
    ema.optimization_step = steps
    start = time.monotonic()
    last_print = start
    history_path = OUT / 'training' / f'{stage}.json'
    history = json.loads(history_path.read_text())[:resume_epoch] if resume_epoch and history_path.exists() else []
    log('train_start', stage=stage, windows=len(dataset), trajectories=len(paths),
        epochs=epochs, batch_size=batch_size, microbatch=microbatch, steps=total_steps)
    # GroupNorm makes microbatch gradient accumulation equivalent in objective
    # to the original effective batch size; BF16 limits activation memory.
    for epoch in range(resume_epoch, epochs):
        model.train()
        total_loss, count = 0., 0
        for batch, ids in loader:
            if max_steps is not None and steps >= max_steps:
                break
            b = len(ids)
            if ema_reset_steps is not None and steps in ema_reset_steps:
                ema.optimization_step = 0
            if initial:
                ratio = min(1., (steps+1)/500)
                if steps >= 500:
                    ratio = .5*(1+math.cos(math.pi*(steps-500)/max(1,total_steps-500)))
            else:
                ratio = 1.
            for g in optimizer.param_groups:
                g['lr'] = 1e-4*ratio
            raw = 0.
            for s in range(0, b, microbatch):
                stop = min(s+microbatch, b)
                x = {'obs': {'image': batch['obs']['image'][s:stop].to(DEVICE, non_blocking=True)},
                     'action': batch['action'][s:stop].to(DEVICE, non_blocking=True)}
                emb = embeddings[ids[s:stop].to(DEVICE)]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model.compute_loss(x, emb)
                assert torch.isfinite(loss), (stage, epoch, steps, loss)
                (loss*((stop-s)/b)).backward()
                raw += float(loss.detach())*(stop-s)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.step(model)
            steps += 1
            samples += b
            total_loss += raw
            count += b
            if time.monotonic()-last_print > 30:
                log('train_progress', stage=stage, epoch=epoch+1, epochs=epochs,
                    steps=steps, total_steps=total_steps, loss=raw/b,
                    elapsed_seconds=time.monotonic()-start,
                    cuda_peak_gib=torch.cuda.max_memory_allocated()/2**30)
                last_print = time.monotonic()
        row = dict(stage=stage, epoch=epoch+1, loss=total_loss/max(count,1), steps=steps,
                   elapsed_seconds=time.monotonic()-start)
        history.append(row)
        log('train_epoch', **row)
        dump(OUT / 'training' / f'{stage}.json', history)
        if initial and (epoch+1) % 5 == 0:
            save_checkpoint(OUT / 'checkpoints' / 'pretrain_latest.pt', model,
                            ema_model, optimizer, stage=stage, epochs_completed=epoch+1,
                            steps=steps, samples=samples)
        if max_steps is not None and steps >= max_steps:
            break
    model.eval()
    ema_model.eval()
    result = dict(stage=stage, steps=steps, samples=samples, windows=len(dataset),
                  elapsed_seconds=time.monotonic()-start, epochs=epochs)
    log('train_complete', **result)
    return result


@torch.no_grad()
def fixed_loss(model, paths, embeddings, seed=9137, repeats=2, batch_size=32):
    dataset = TrajectoryDataset(paths, PROMPTS)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                        pin_memory=True, persistent_workers=True)
    model.eval()
    values = []
    # Identical corpus order, batching, noise and timestep draws across checkpoints.
    with torch.random.fork_rng(devices=[0]):
        for r in range(repeats):
            torch.manual_seed(seed+r)
            torch.cuda.manual_seed_all(seed+r)
            total, count = 0., 0
            for batch, ids in loader:
                x = {'obs': {'image': batch['obs']['image'].to(DEVICE)},
                     'action': batch['action'].to(DEVICE)}
                emb = embeddings[ids.to(DEVICE)]
                loss = model.compute_loss(x, emb)
                total += float(loss)*len(ids)
                count += len(ids)
            values.append(total/count)
    return dict(mean=float(np.mean(values)), mc_values=values, windows=len(dataset),
                noise_seed=seed, repeats=repeats, batch_size=batch_size,
                objective='diffusion_noise_mse')


if __name__ == '__main__':
    # Hardware profile uses real rendered expert data and the original architecture.
    seed_all(0)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    paths = json.loads((OUT / 'demo_smoke.json').read_text())
    model = make_policy()
    model.set_normalizer(make_normalizer(paths))
    ema = copy.deepcopy(model)
    model.to(DEVICE)
    ema.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.95,.999), weight_decay=1e-6)
    emb = get_embeddings()
    result = train(model, ema, opt, paths, emb, epochs=10, batch_size=30,
                   stage='profile', seed=0, max_steps=20)
    dataset = TrajectoryDataset(paths, PROMPTS)
    x, i = dataset[0]
    obs = {'image': x['obs']['image'][None].to(DEVICE)}
    start = time.monotonic()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        pred = ema.predict_action(obs, emb[i:i+1])['action']
    torch.cuda.synchronize()
    result.update(parameters=sum(p.numel() for p in model.parameters()),
                  inference_seconds=time.monotonic()-start,
                  cuda_peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  action_shape=list(pred.shape), finite=bool(torch.isfinite(pred).all()))
    dump(OUT / 'profile.json', result)
    log('profile_complete', **result)
