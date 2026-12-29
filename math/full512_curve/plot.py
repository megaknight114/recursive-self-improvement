"""Audit and draw all-round curves on the same 512 problems."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'remote'/'natural_run'
if not ROOT.exists():
    ROOT = HERE.parent/'natural_run'
sys.path.insert(0, str(ROOT))
from mechanism import answer


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


probes = read(ROOT/'heldout_probes.json')
assert len(probes) == 512
records = [read(ROOT/'eval'/'initial.json')]
records.extend(read(HERE/'eval'/f'online_{r:03d}.json') for r in range(1,20))
records.append(read(ROOT/'eval'/'online_final.json'))
pooled = read(ROOT/'eval'/'pooled_final.json')
all_records = records+[pooled]
checks = []
for record in all_records:
    assert record['n'] == 512
    assert len(record['outputs']) == len(record['correct']) == len(record['reference_nll']) == 512
    assert all(q['prompt'] == o['prompt'] for q,o in zip(probes,record['outputs']))
    correct = [answer(o['text']) == q['answer'] for q,o in zip(probes,record['outputs'])]
    assert correct == record['correct']
    assert abs(np.mean(correct)-record['accuracy']) < 1e-12
    assert np.isfinite(record['reference_nll']).all()
    assert abs(np.mean(record['reference_nll'])-record['reference_nll_mean']) < 1e-12
    if 'identity' in record:
        assert record['identity']['probes_sha256'] == sha(ROOT/'heldout_probes.json')
        for name, expected in record['identity']['frozen_sources'].items():
            assert sha(ROOT/name) == expected
    if record.get('reused_prefix_n'):
        prefix = ROOT/'eval'/f"{record['name']}.json"
        old = read(prefix)
        assert record['reused_prefix_sha256'] == sha(prefix)
        assert record['outputs'][:128] == old['outputs']
        assert record['reference_nll'][:128] == old['reference_nll']
    checks.append(dict(name=record['name'], n=512, prompts_match=True, rescored=True))
validations = [read(p) for p in sorted(HERE.glob('worker_*.validation.json'))]
assert validations and all(v['identical_output_records'] == 64 and v['max_reference_nll_error'] < 1e-7 for v in validations)
for r,record in enumerate(records[1:20],1):
    assert record['round'] == r and record['name'] == f'online_{r:03d}'
rows = [dict(round=r, n=512, correct=sum(d['correct']), accuracy=d['accuracy'],
    reference_nll=d['reference_nll_mean'], reference_nll_std=d['reference_nll_std'],
    total_updates=d['total_updates'], total_tokens=d['total_tokens'],
    valid_fraction=d['valid_fraction'], truncated_fraction=d['truncated_fraction'],
    mean_generated_tokens=d['mean_tokens']) for r,d in enumerate(records)]
with (HERE/'curve512.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
summary = dict(trajectory=rows, pooled=dict(n=512,correct=sum(pooled['correct']),
    accuracy=pooled['accuracy'],reference_nll=pooled['reference_nll_mean']),
    definitions=dict(accuracy='One greedy response; exact parsed integer answer; identical 512 held-out questions',
    reference_nll='Mean over 512 questions of per-reference-token negative log likelihood; nats/token',
    x_axis='Completed self-improvement rounds, not elapsed wall time',
    dashed_line='Final model fitted on all 458 adopted demonstrations jointly from the same initialization',
    scope='One training trajectory; no average over training seeds'))
(HERE/'summary.json').write_text(json.dumps(summary,indent=2))
(HERE/'audit.json').write_text(json.dumps(dict(passed=True,checks=checks,worker_validations=validations,
    probes_sha256=sha(ROOT/'heldout_probes.json')),indent=2))

plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight'})
fig, axes=plt.subplots(1,2,figsize=(12,4.5))
x=np.arange(21)
for ax,ys,base,ylabel in [
    (axes[0],[d['reference_nll_mean'] for d in records],pooled['reference_nll_mean'],'Reference-solution NLL (nats/token)'),
    (axes[1],[100*d['accuracy'] for d in records],100*pooled['accuracy'],'Exact-answer accuracy (%)')]:
    ax.plot(x,ys,color='#2166AC',lw=2,marker='o',ms=4,label='Sequential SFT self-improvement')
    ax.axhline(base,color='#D47A17',lw=2,ls=(0,(5,3)),label='Pooled SFT on all collected data')
    ax.set(xlabel='Self-improvement round',ylabel=ylabel,xlim=(-.4,20.5),xticks=np.arange(0,21,2))
    ax.grid(alpha=.18)
axes[0].set_title('Fixed reference text · lower is better',loc='left',fontsize=12)
axes[1].set_title('Greedy answers · higher is better',loc='left',fontsize=12)
axes[1].set_ylim(40,100)
axes[1].text(.98,.95,f"Pooled: {100*pooled['accuracy']:.2f}%",transform=axes[1].transAxes,
             ha='right',va='top',color='#A45B0C',fontsize=10)
axes[1].annotate(f"Final: {100*records[-1]['accuracy']:.2f}%",(20,100*records[-1]['accuracy']),
                 xytext=(-5,-18),textcoords='offset points',ha='right',color='#2166AC',fontsize=10)
fig.suptitle('Same 512 held-out problems at every checkpoint',fontsize=15,y=1.02)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.055),ncol=2,frameon=False)
fig.tight_layout()
for ext in ['png','pdf']:
    fig.savefig(HERE/f'curve512.{ext}',dpi=200)
plt.close(fig)

report = ['# Full 512-problem trajectories','',
    'All 21 points (initial model and rounds 1–20) use the identical ordered set of 512 held-out multiplication problems. '
    'The dashed lines are the pooled endpoint on those same problems. No new training was performed.','',
    'Accuracy is one greedy answer per problem. NLL averages the per-token loss of a fixed reference solution within each problem, '
    'then averages across problems. Reference NLL also depends on solution wording and format, so it is not equivalent to mathematical correctness.','',
    '| Round | Correct / 512 | Accuracy | Reference NLL |','|---:|---:|---:|---:|']
report += [f"| {d['round']} | {d['correct']} | {100*d['accuracy']:.4f}% | {d['reference_nll']:.6f} |" for d in rows]
report += [f"| Pooled | {sum(pooled['correct'])} | {100*pooled['accuracy']:.4f}% | {pooled['reference_nll_mean']:.6f} |",'',
    'Saved endpoint evaluations and even-round 128-problem prefixes are reused. Each worker reproduced all output fields for '
    '64 known endpoint problems and checked reference NLL before evaluating missing problems. Checkpoint hashes, '
    'probe hashes, frozen source hashes, raw generations, per-problem losses and audit results are retained.','',
    'This is a single finite training trajectory. Averaging over test problems does not estimate an expectation over training trajectories.']
(HERE/'RESULTS.md').write_text('\n'.join(report)+'\n')
print(json.dumps(summary,indent=2))
