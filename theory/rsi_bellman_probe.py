"""Standard-library mechanism sanity check, NOT empirical evidence that RSI is DP.
Run: python3 outputs/rsi_bellman_probe.py
Complete binary trees, depth 8, random terminal-edge rewards, discount .95.
Each search does B synchronous Bellman sweeps; no sampling or neural training.
Compression is exact tabular storage or forced sibling state aliasing.
J(V) is true return of one-step greedy control using V, normalized by optimum.
All states are included: no held-out task generalization claim.
"""
import json, random, time, statistics
from pathlib import Path

D, GAMMA, SEEDS, ROUNDS = 8, .95, 64, 8
N = 2**(D+1)-1
INTERNAL = 2**D-1

def backup(v, reward):
    w = [0.] * N
    for s in range(INTERNAL):
        l, r = 2*s+1, 2*s+2
        w[s] = max(reward[l]+GAMMA*v[l], reward[r]+GAMMA*v[r])
    return w

def search(v, reward, depth):
    for _ in range(depth):
        v = backup(v, reward)
    return v

def alias(v):
    w = v.copy()
    for l in range(1, INTERNAL, 2):
        w[l] = w[l+1] = (v[l]+v[l+1])/2
    return w

def score(v, reward, optimum):
    s, ret, discount = 0, 0., 1.
    while s < INTERNAL:
        l, r = 2*s+1, 2*s+2
        s = r if reward[r]+GAMMA*v[r] > reward[l]+GAMMA*v[l] else l
        ret += discount*reward[s]
        discount *= GAMMA
    return ret/optimum

def main():
    start = time.perf_counter()
    records = []
    checks = {'exact_matches_depth_composition': True, 'exact_reaches_optimum': True,
              'bellman_contraction_bound': True}
    for seed in range(SEEDS):
        rng = random.Random(seed)
        reward = [0.]*INTERNAL + [rng.random() for _ in range(2**D)]
        zero = [0.]*N
        optimal = search(zero, reward, D)
        assert abs(optimal[0]-GAMMA**(D-1)*max(reward)) < 1e-12
        for depth in (1, 2, 4):
            for mode in ('feedback_exact', 'feedback_lossy', 'frozen_teacher'):
                v = zero.copy()
                for t in range(ROUNDS+1):
                    teacher = search(v if mode != 'frozen_teacher' else zero, reward, depth)
                    fast = score(v, reward, optimal[0])
                    searched = score(teacher, reward, optimal[0])
                    records.append(dict(seed=seed, depth=depth, mode=mode, round=t,
                                        fast=fast, search=searched, gap=searched-fast,
                                        value_error=max(abs(a-b) for a,b in zip(v, optimal))))
                    if mode == 'feedback_exact':
                        reference = search(zero, reward, t*depth)
                        assert max(abs(a-b) for a,b in zip(v, reference)) < 1e-12
                        error = max(abs(a-b) for a,b in zip(v,optimal))
                        next_error = max(abs(a-b) for a,b in zip(teacher,optimal))
                        assert next_error <= GAMMA**depth*error + 1e-12
                        if t*depth >= D:
                            assert abs(fast-1) < 1e-12
                    v = alias(teacher) if mode == 'feedback_lossy' else teacher
    summary = []
    for depth in (1,2,4):
        for mode in ('feedback_exact','feedback_lossy','frozen_teacher'):
            rows = [r for r in records if r['depth']==depth and r['mode']==mode]
            curve=[]
            for t in range(ROUNDS+1):
                cur=[r for r in rows if r['round']==t]
                curve.append(dict(round=t, **{k:statistics.mean(r[k] for r in cur)
                                             for k in ('fast','search','gap','value_error')}))
            summary.append(dict(depth=depth,mode=mode,curve=curve))
    result = dict(runtime_seconds=time.perf_counter()-start, seeds=SEEDS,
                  settings=dict(tree_depth=D,discount=GAMMA,rounds=ROUNDS),
                  checks=checks,summary=summary,raw_records=records,
                  limitations=['Bellman mechanism imposed by construction',
                               'Full-state tabular fitting; no out-of-sample generalization',
                               'Lossy sibling aliasing is an artificial representation bottleneck',
                               'Depth is fixed per sweep; total training compute is not matched to a single deep search'])
    out=Path(__file__).with_name('rsi_bellman_probe_results.json')
    out.write_text(json.dumps(result,indent=2))
    print('Compute runtime:',round(result['runtime_seconds'],3),'seconds; seeds:',SEEDS)
    for row in summary:
        if row['depth']==2:
            print(row['mode'], 'fast curve:', [round(c['fast'],4) for c in row['curve']],
                  'final search:', round(row['curve'][-1]['search'],4))
    print('Checks:',checks)

if __name__ == '__main__': main()
