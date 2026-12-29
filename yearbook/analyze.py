"""Plot the fixed-policy continuation and quantify run-paired late changes."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import run_base as model

OUT=Path(__file__).resolve().parent
POLICIES=["0","0.00001","0.0001","0.001","0.01","0.1","iid"]
COLORS=["#172c45","#46339c","#965daf","#008579","#bd8400","#c24f31","#7b8492"]
NAMES=["σ = 0","σ = 10⁻⁵","σ = 10⁻⁴","σ = 10⁻³","σ = 10⁻²","σ = 10⁻¹","IID"]
METRICS=["mean_R","sd_R","mean_holdout","sd_holdout"]

def save_csv(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sd(a):
    if a.shape[1]==1: return np.zeros(len(a))
    return np.where(np.ptp(a,axis=1)==0,0.,a.std(axis=1,ddof=1))

def smooth(y,window=1):
    index=np.arange(len(y))
    left=np.maximum(0,index-window+1)
    sums=np.r_[0.,y.cumsum()]
    return (sums[index+1]-sums[left])/(index-left+1)

def export(fig,name):
    for extension in ("png","svg"):
        fig.savefig(OUT/f"{name}.{extension}",dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def time_axis(ax):
    ax.set_xscale("symlog",linthresh=16)
    ticks=[0,16,128,2048,16384]
    ax.set_xticks(ticks,labels=["0","16","128","2,048","16,384"])
    ax.set_xlim(0,16384)
    ax.axvline(2048,color="#a6adb8",ls=":",lw=1)
    ax.set_xlabel("Round")
    ax.grid(axis="y",alpha=.17)

def plot(curves,single,optimum):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#8795a4","text.color":"#1b2d41","axes.labelcolor":"#1b2d41",
                         "axes.titlelocation":"left"})
    fig,axes=plt.subplots(2,2,figsize=(11.9,8.0))
    fig.subplots_adjust(left=.085,right=.985,bottom=.11,top=.80,hspace=.39,wspace=.24)
    fig.text(.085,.965,"Yearbook  |  Uninterrupted self-improvement",fontsize=20,weight="bold")
    handles=[]
    for p,color,label in zip(POLICIES,COLORS,NAMES):
        r=curves[p]
        line=axes[0,0].plot(smooth(r["mean_R"]),color=color,label=label,lw=1.7,ls=":" if p=="iid" else "-")[0]
        handles.append(line)
        axes[0,1].plot(smooth(r["mean_R"]-optimum),color=color,lw=1.7,ls=":" if p=="iid" else "-")
        if p!="0":
            a=smooth(r["sd_R"])
            axes[1,0].plot(np.where(a>1e-12,a,np.nan),color=color,lw=1.7,ls=":" if p=="iid" else "-")
    axes[0,0].axhline(optimum,color="#172c45",ls="--",lw=.9)
    axes[0,0].set_title("A   Population loss",weight="bold")
    axes[0,0].set_ylabel("Mean loss")
    axes[0,1].set_title("B   Distance above the joint minimum",weight="bold")
    axes[0,1].set_ylabel("Mean R − R*")
    axes[0,1].set_yscale("log")
    axes[1,0].set_title("C   Variation across runs",weight="bold")
    axes[1,0].set_ylabel("SD of population loss")
    axes[1,0].set_yscale("log")
    axes[1,0].text(.04,.05,"σ = 0 has exactly zero SD",transform=axes[1,0].transAxes,fontsize=9)
    for ax in axes.flat[:3]: time_axis(ax)
    a=axes[1,1]
    t=np.arange(15361,16385)
    a.plot(t,single[t],color="#bd8400",alpha=.6,lw=.7,label="One run")
    a.plot(t,curves["0.01"]["mean_R"][t],color="#172c45",lw=1.5,label="Mean of 128 runs")
    a.set_title("D   A run keeps fluctuating (σ = 10⁻²)",weight="bold")
    a.set_xlabel("Round")
    a.set_ylabel("Population loss")
    a.grid(axis="y",alpha=.17)
    a.legend(frameon=False,fontsize=9,loc="upper left")
    a.ticklabel_format(useOffset=False,style="plain",axis="x")
    fig.legend(handles,NAMES,ncol=7,frameon=False,loc="upper left",bbox_to_anchor=(.075,.925),fontsize=9.5)
    fig.text(.085,.866,"128 runs per stochastic setting, fixed noise throughout. Dotted vertical line marks the previous 2,048-round endpoint.",fontsize=9.4,color="#405169")
    fig.text(.085,.035,"A–C show per-round statistics without temporal smoothing. D shows one fixed run and the ensemble mean.",fontsize=9.5,color="#405169")
    export(fig,"natural_run")
    fig,axes=plt.subplots(1,2,figsize=(11.9,4.6))
    fig.subplots_adjust(left=.085,right=.985,bottom=.17,top=.74,wspace=.25)
    fig.text(.085,.94,"Yearbook  |  Late evolution under fixed feedback noise",fontsize=17,weight="bold")
    for p,color,label in zip(POLICIES[:4],COLORS[:4],NAMES[:4]):
        t=np.arange(2049,16385)
        axes[0].plot(t,smooth(curves[p]["mean_R"]-optimum,256)[t],lw=1.8,c=color,label=label)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Mean R − R*")
    axes[0].set_title("Low noise can keep improving",fontsize=11,weight="bold")
    axes[0].legend(frameon=False,fontsize=9,ncol=2)
    for p,color in (("0.01",COLORS[4]),("0.1",COLORS[5])):
        t=np.arange(1025,16385)
        baseline=curves[p]["mean_R"][1793:2049].mean()
        axes[1].plot(t,smooth(curves[p]["mean_R"],256)[t]-baseline,c=color,lw=1.4,label=f"σ = {p}")
    axes[1].axhline(0,c="#172c45",ls=":",lw=1)
    axes[1].set_ylabel("Mean loss minus previous tail mean")
    axes[1].set_title("Larger noise: rebound and fluctuations",fontsize=11,weight="bold")
    axes[1].legend(frameon=False,fontsize=9)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
        ax.set_xlabel("Round")
        ax.ticklabel_format(useOffset=False,style="plain",axis="x")
    fig.text(.085,.035,"Displayed as 256-round trailing averages. Right-panel reference is the mean over rounds 1,793–2,048.",fontsize=9.3,color="#405169")
    export(fig,"late_detail")

def analyze(features,cache,old):
    model.init(features,cache)
    optimum=float(model.risk(np.linalg.solve(model.C,model.b),model.C,model.b))
    curves={}; rows=[]; summaries=[]; changes=[]; by_run=[]; max_fit=0.; max_prefix=0.
    for p in POLICIES:
        blocks=[];held=[]
        for k in ([0] if p in ("0","iid") else range(0,128,16)):
            with np.load(cache/f"{p}_{k}.npz") as d, np.load(old/f"{p}_{k}.npz") as original:
                assert len(d["chosen"])==16384
                np.testing.assert_array_equal(d["chosen"][:2048],original["chosen"])
                assert d["loss"].shape[1]==original["loss"].shape[1]
                max_prefix=max(max_prefix,np.max(np.abs(d["loss"][:2049]-original["loss"])))
                max_fit=max(max_fit,float(d["max_exact_fit_error"]))
                blocks.append(d["loss"]);held.append(d["holdout"])
        R,H=np.concatenate(blocks,axis=1),np.concatenate(held,axis=1)
        assert np.isfinite(R).all() and np.min(R)>=optimum-1e-12
        if p=="0": assert np.max(np.diff(R[1:,0]))<1e-12
        curves[p]=dict(mean_R=R.mean(1),sd_R=sd(R),mean_holdout=H.mean(1),sd_holdout=sd(H))
        for t in range(16385): rows.append(dict(policy=p,round=t,**{key:curves[p][key][t] for key in METRICS}))
        for t in (2048,4096,8192,16384):
            rmean=R[t-255:t+1].mean(0)
            hmean=H[t-255:t+1].mean(0)
            summaries.append(dict(policy=p,round=t,tail_R=rmean.mean(),tail_excess=rmean.mean()-optimum,
                                  tail_SD=curves[p]["sd_R"][t-255:t+1].mean(),
                                  tail_holdout=hmean.mean(),runs=R.shape[1]))
            for seed,(r,h) in enumerate(zip(rmean,hmean)):
                by_run.append(dict(policy=p,round=t,run=seed,tail_R=r,tail_holdout=h))
        for label,start,end in (("previous_tail",1793,2048),("first_half_of_late_period",8193,12288)):
            late=R[12289:16385].mean(0)
            early=R[start:end+1].mean(0)
            difference=late-early
            se=difference.std(ddof=1)/np.sqrt(len(difference)) if p!="0" else 0.
            changes.append(dict(policy=p,reference_window=label,reference_mean=early.mean(),
                                last_4096_mean=late.mean(),change=difference.mean(),SE=se,
                                approximate_CI_low=difference.mean()-1.96*se,
                                approximate_CI_high=difference.mean()+1.96*se))
        if p=="0.01": single_run=R[:,0]
    assert max_prefix==0 and max_fit<1e-10
    save_csv("curves.csv",rows)
    save_csv("summary.csv",summaries)
    save_csv("late_changes.csv",changes)
    save_csv("by_run.csv",by_run)
    design=dict(rounds=16384,stochastic_runs=128,original_rounds=2048,
                fixed_sigmas=POLICIES[:-1],Rstar=optimum,n_train=29752,n_holdout=7437,
                max_exact_fit_error=max_fit,max_prefix_loss_difference=max_prefix,
                final_checkpoint_round=16384)
    (OUT/"design.json").write_text(json.dumps(design,indent=2)+"\n")
    plot(curves,single_run,optimum)
    print(json.dumps(design,indent=2))
    for r in summaries:
        if r["round"]==16384:print(r)
    for r in changes:
        if r["reference_window"]=="first_half_of_late_period":print(r)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("features","cache","old"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    analyze(args.features,args.cache,args.old)
