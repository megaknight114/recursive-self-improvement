"""Auditable data collection for the reduced-epoch BCIL pilot."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import zarr
from numcodecs import Blosc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'run_s0'
SEEN = ['coffee-button', 'door-open', 'drawer-open', 'peg-unplug-side',
        'plate-slide-side', 'push', 'reach', 'sweep']
TARGET = 'handle-press'
HORIZON = 8
EPISODE_LENGTH = 100
ACTION_REPEAT = 3
IMAGE_SIZE = 512


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def log(event, **kw):
    row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=event, **kw)
    OUT.mkdir(exist_ok=True)
    with (OUT / 'events.jsonl').open('a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(task, seed):
    import mujoco_py  # Load EGL shim before GLFW.
    from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_HIDDEN
    env = ALL_V2_ENVIRONMENTS_GOAL_HIDDEN[task + '-v2-goal-hidden'](seed=int(seed))
    env._freeze_rand_vec = False
    env.model.cam_pos[2] = [0.75, 0.075, 0.7]
    return env


def reset_env(env, seed):
    # This pinned MetaWorld version uses NumPy's global RNG for random layouts.
    np.random.seed(int(seed))
    env.seed(int(seed))
    env._freeze_rand_vec = False
    env.reset()
    obs, _, _, _ = env.step(np.zeros(4))
    return obs


def frame(env):
    import mujoco_py
    env.sim.forward()
    context = env.sim._render_context_offscreen
    if context is not None:
        # The legacy EGL backend shares a context across simulators in a process.
        mujoco_py.functions.mjr_setBuffer(mujoco_py.const.FB_OFFSCREEN, context.con)
    return env.render(offscreen=True, resolution=(IMAGE_SIZE, IMAGE_SIZE),
                      camera_name='corner2').copy().astype(np.uint8)


def step_env(env, action):
    reward, success, info = 0., False, {}
    for _ in range(ACTION_REPEAT):
        obs, r, _, info = env.step(np.clip(action, -1, 1).copy())
        reward += float(r)
        success |= bool(info.get('success', 0))
    return obs, reward, success, info


def save_trajectory(path, images, actions, meta):
    path = Path(path)
    group = zarr.open_group(str(path), mode='w')
    group.create_dataset('image', data=np.asarray(images, dtype=np.uint8),
                         chunks=(1, IMAGE_SIZE, IMAGE_SIZE, 3),
                         compressor=Blosc(cname='zstd', clevel=3, shuffle=Blosc.SHUFFLE))
    group.create_dataset('action', data=np.asarray(actions, dtype=np.float32))
    group.attrs.update(meta)
    group.attrs['complete'] = True


def trajectory_meta(path):
    g = zarr.open_group(str(path), mode='r')
    assert g.attrs['complete']
    return dict(g.attrs), len(g['action'])


class TrajectoryDataset(torch.utils.data.Dataset):
    def __init__(self, paths, prompts):
        self.paths = [str(p) for p in paths]
        self.prompts = prompts
        self.sizes = [trajectory_meta(p)[1] for p in self.paths]
        self.ends = np.cumsum(self.sizes)
        self.groups = {}

    def __len__(self):
        return int(self.ends[-1]) if len(self.ends) else 0

    def __getitem__(self, index):
        e = int(np.searchsorted(self.ends, index, side='right'))
        t = index - (0 if e == 0 else int(self.ends[e-1]))
        if e not in self.groups:
            self.groups[e] = zarr.open_group(self.paths[e], mode='r')
        g = self.groups[e]
        image = np.asarray(g['image'][t], dtype=np.float32).transpose(2, 0, 1) / 255.
        # One observation and an eight-action window; end padding matches upstream.
        a = np.asarray(g['action'][t:min(t+HORIZON, self.sizes[e])])
        if len(a) < HORIZON:
            a = np.concatenate([a, np.repeat(a[-1:], HORIZON-len(a), axis=0)])
        return {'obs': {'image': torch.from_numpy(image[None])},
                'action': torch.from_numpy(a)}, self.prompts.index(g.attrs['task'])

