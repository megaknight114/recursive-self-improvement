"""Full-population, task-level Yearbook selection. See README.md for the invocation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os

# Each worker owns a small batch of trajectories.
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

RUNS, T, B = 128, 2048, 16
RUN_SEED = 311202601
SIGMAS = ["0", "0.001", "0.01", "0.1", "0.0001", "0.00001"]
def dataset(path):
    with np.load(path) as data:
        pixels, years, labels = (data[k] for k in ("pixels", "year", "y"))
    eras = np.minimum((years-1930)//10, 7)
    rng = np.random.default_rng(3112026)
    test = np.zeros(len(labels), dtype=bool)
    for era in range(8):
        for label in (-1, 1):
            ids = np.flatnonzero((eras == era) & (labels == label))
            test[rng.permutation(ids)[:round(len(ids)*0.2)]] = True
    pix = (pixels-pixels[~test].mean(0))/pixels[~test].std(0)
    features = np.column_stack((pix, np.ones(len(labels))))
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    order = np.argsort(eras[~test], kind="stable")
    x, y = features[~test][order], labels[~test][order]
    xt, yt = features[test], labels[test]
    C, b = x.T@x/len(x), x.T@y/len(x)
    Ct, bt = xt.T@xt/len(xt), xt.T@yt/len(xt)
    return x, y, np.bincount(eras[~test]), C, b, Ct, bt

def risk(w, C, b):
    return np.sum((w@C)*w, axis=-1)-2*(w@b)+1

def init(path, work):
    global X, y, counts, C, b, Ct, bt, curvature, cache
    X, y, counts, C, b, Ct, bt = dataset(path)
    curvature = ((X@C)*X).sum(1)
    cache = Path(work)

def changes(w):
    # For e_i=y_i-x_i.w and unit x_i, subtract the common term R(w).
    products = np.vstack((w, w@C-b))@X.T
    prediction, slopes = np.split(products, 2)
    residual = y-prediction
    return residual*(2*slopes + residual*curvature)

def verify():
    w = np.linspace(-.31, .48, X.shape[1])
    updated = w+(y-X@w)[:,None]*X
    np.testing.assert_allclose(risk(w,C,b) + changes(w[None,:])[0], risk(updated,C,b), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.sum(X*X,1), 1, atol=2e-15, rtol=0)
    assert len(y) == 29752 and X.shape[1] == 17
    np.testing.assert_allclose(risk(np.linalg.solve(C,b),C,b), .6680321455994719, atol=1e-12, rtol=0)

def block(policy, offset):
    dest = cache/f"{policy}_{offset}.npz"
    if dest.exists(): return policy, offset
    is_iid, greedy = policy=="iid", policy=="0"
    size = RUNS if is_iid else 1 if greedy else B
    rng = (np.random.default_rng(RUN_SEED) if is_iid else
           np.random.default_rng(np.random.SeedSequence([RUN_SEED, offset, SIGMAS.index(policy)+1])))
    w = np.zeros((size,X.shape[1]))
    losses = np.empty((T+1,size))
    holdout = np.empty_like(losses)
    chosen = np.empty((T,size), np.int32)
    max_error = 0.
    starts = np.r_[0, counts.cumsum()[:-1]]
    cdf = (counts/counts.sum()).cumsum()
    cdf[-1] = 1.
    for t in range(T+1):
        losses[t] = risk(w,C,b)
        holdout[t] = risk(w,Ct,bt)
        if t==T: break
        if is_iid:
            # Same stratified implementation of uniform portrait draws as the old run.
            u, v = rng.random((2,size))
            group = np.searchsorted(cdf,u,side="right")
            ids = starts[group]+(v*counts[group]).astype(int)
        else:
            scores = changes(w)
            if not greedy: scores += float(policy)*rng.standard_normal(scores.shape)
            ids = np.argmin(scores,axis=1)
        chosen[t] = ids
        selected = X[ids]
        w += (y[ids]-(w*selected).sum(1))[:,None]*selected
        max_error = max(max_error, np.max(np.abs(y[ids]-(w*selected).sum(1))))
    assert max_error < 1e-10
    if greedy: assert np.max(np.diff(losses[1:,0])) < 1e-12
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, loss=losses, holdout=holdout, chosen=chosen, max_exact_fit_error=max_error)
    tmp.replace(dest)
    return policy,offset

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("features", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--workers", type=int, default=6)
    args=ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    init(args.features,args.cache)
    verify()
    jobs = [("0",0),("iid",0)]+[(s,k) for k in range(0,RUNS,B) for s in SIGMAS[1:]]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init, initargs=(args.features,args.cache)) as pool:
        pending = [pool.submit(block,*job) for job in jobs]
        for i,job in enumerate(as_completed(pending),1):
            print(f"{i}/{len(jobs)} completed {job.result()}",flush=True)
