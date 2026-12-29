"""Descriptive paired comparison; no new training or evaluation."""
import json
import math
from pathlib import Path

from common import OUT, dump


def read(path):
    return json.loads(Path(path).read_text())


def main():
    result = read(OUT/'result.json')
    assert result['status']=='complete'
    assert read(OUT/'audit.json')['passed']
    losses={r['checkpoint']:r for r in result['aligned_loss']}
    seq=losses['round_05']; pooled=losses['pooled']
    a={e['seed']:e['success'] for e in read(OUT/'rollouts/test_round_05/results.json')['episodes']}
    b={e['seed']:e['success'] for e in read(OUT/'rollouts/test_pooled/results.json')['episodes']}
    assert a.keys()==b.keys()
    seq_only=sum(a[s] and not b[s] for s in a)
    pooled_only=sum(b[s] and not a[s] for s in a)
    discordant=seq_only+pooled_only
    exact_p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(seq_only,pooled_only)+1))/2**discordant) if discordant else 1.
    raw=result['raw_weight_fixed_loss']
    audit=read(OUT/'audit.json')
    summary=dict(
        target='handle-press', training_seeds=1, heldout_states=len(a),
        initial_successes=round(result['online_metrics'][0]['heldout_success']*len(a)),
        sequential_successes=sum(a.values()),pooled_successes=sum(b.values()),
        sequential_only_successes=seq_only,pooled_only_successes=pooled_only,
        paired_exact_mcnemar_p=exact_p,
        sequential_fixed_mse=seq['mean'],pooled_fixed_mse=pooled['mean'],
        fixed_mse_gap=seq['mean']-pooled['mean'],
        fixed_mse_relative_gap=seq['mean']/pooled['mean']-1,
        common_noise_gap_values=[x-y for x,y in zip(seq['mc_values'],pooled['mc_values'])],
        raw_sequential_fixed_mse=raw['round_05']['mean'],
        raw_pooled_fixed_mse=raw['pooled']['mean'],
        raw_fixed_mse_gap=raw['round_05']['mean']-raw['pooled']['mean'],
        adopted_trajectories=result['adopted_trajectories'],
        online_steps=audit['online_steps'],pooled_steps=audit['pooled_steps'],
        online_window_exposures=audit['online_window_exposures'],
        pooled_window_exposures=audit['pooled_window_exposures'],
        interpretation='Empirical finite-budget comparison on one realized corpus and one training seed; not a population-risk or asymptotic sequential-price estimate.',
        dashed_line='Pooled uses the final five-round corpus; only the final online checkpoint is the same-data endpoint comparison.')
    dump(OUT/'comparison_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
