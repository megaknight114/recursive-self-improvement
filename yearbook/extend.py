"""Continue the original task-level Yearbook trajectories with unchanged random streams."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
import time
import run_base as model
import numpy as np

def initialize(features, source, output, rounds):
    global source_dir, output_dir, final_round
    model.init(features,output)
    source_dir, output_dir, final_round=Path(source),Path(output),rounds

def update(w, ids):
    selected=model.X[ids]
    w+=(model.y[ids]-(w*selected).sum(1))[:,None]*selected
    return float(np.max(np.abs(model.y[ids]-(w*selected).sum(1))))

def initial_rng(policy,offset):
    if policy=="iid": return np.random.default_rng(model.RUN_SEED)
    return np.random.default_rng(np.random.SeedSequence([model.RUN_SEED,offset,model.SIGMAS.index(policy)+1]))

def continue_block(policy, offset):
    destination=output_dir/f"{policy}_{offset}.npz"
    is_iid, greedy=policy=="iid",policy=="0"
    size=model.RUNS if is_iid else 1 if greedy else model.B
    rng=initial_rng(policy,offset)
    R=np.empty((final_round+1,size))
    H=np.empty_like(R)
    chosen=np.empty((final_round,size),dtype=np.int32)
    if destination.exists():
        with np.load(destination) as saved:
            start=saved["chosen"].shape[0]
            if start>=final_round: return policy,offset,start
            R[:start+1],H[:start+1],chosen[:start]=saved["loss"],saved["holdout"],saved["chosen"]
            w=saved["state"].copy()
            rng.bit_generator.state=json.loads(str(saved["rng_state"]))
            max_error=float(saved["max_exact_fit_error"])
            replay_error=float(saved["replay_error"])
    else:
        with np.load(source_dir/f"{policy}_{offset}.npz") as saved:
            start=len(saved["chosen"])
            assert start==2048 and saved["chosen"].shape[1]==size
            R[:start+1],H[:start+1],chosen[:start]=saved["loss"],saved["holdout"],saved["chosen"]
            max_error=float(saved["max_exact_fit_error"])
        w=np.zeros((size,model.X.shape[1]))
        replay_error=0.
        for t in range(start):
            if is_iid: rng.random((2,size))
            elif not greedy:
                z=rng.standard_normal((size,len(model.y)))
                if t==start-1:
                    np.testing.assert_array_equal(np.argmin(model.changes(w)+float(policy)*z,axis=1),chosen[t])
            max_error=max(max_error,update(w,chosen[t]))
            replay_error=max(replay_error,float(np.max(abs(model.risk(w,model.C,model.b)-R[t+1]))))
        assert replay_error<1e-13
        np.testing.assert_allclose(model.risk(w,model.Ct,model.bt),H[start],atol=1e-13,rtol=0)
    counts=model.counts
    starts=np.r_[0,counts.cumsum()[:-1]]
    cdf=(counts/counts.sum()).cumsum();cdf[-1]=1.
    for t in range(start,final_round):
        if is_iid:
            u,v=rng.random((2,size))
            group=np.searchsorted(cdf,u,side="right")
            ids=starts[group]+(v*counts[group]).astype(int)
        else:
            scores=model.changes(w)
            if not greedy: scores+=float(policy)*rng.standard_normal(scores.shape)
            ids=np.argmin(scores,axis=1)
        chosen[t]=ids
        max_error=max(max_error,update(w,ids))
        R[t+1]=model.risk(w,model.C,model.b)
        H[t+1]=model.risk(w,model.Ct,model.bt)
        if (t+1)%4096==0 or t+1==final_round:
            assert max_error<1e-10 and np.isfinite(R[:t+2]).all()
            if greedy: assert np.max(np.diff(R[1:t+2,0]))<1e-12
            temporary=destination.with_suffix(".tmp.npz")
            np.savez_compressed(temporary,loss=R[:t+2],holdout=H[:t+2],chosen=chosen[:t+1],
                                state=w,rng_state=json.dumps(rng.bit_generator.state),
                                max_exact_fit_error=max_error,replay_error=replay_error)
            temporary.replace(destination)
            print(f"policy={policy} offset={offset} round={t+1} tail_loss={R[t-254:t+2].mean():.8f}",flush=True)
    return policy,offset,final_round

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("features","source","output"): parser.add_argument(name,type=Path)
    parser.add_argument("--rounds",type=int,default=16384)
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    assert args.rounds>=2048
    args.output.mkdir(parents=True,exist_ok=True)
    initialize(args.features,args.source,args.output,args.rounds)
    model.verify()
    jobs=[("0",0),("iid",0)]+[(p,k) for k in range(0,model.RUNS,model.B) for p in model.SIGMAS[1:]]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize,
                             initargs=(args.features,args.source,args.output,args.rounds)) as pool:
        futures=[pool.submit(continue_block,*job) for job in jobs]
        for i,job in enumerate(as_completed(futures),1):
            print(f"COMPLETE {i}/{len(jobs)} {job.result()} elapsed={time.monotonic()-started:.1f}s",flush=True)
