"""Read-only saved-checkpoint evaluation, preserving the frozen batch protocol."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'natural_run'
sys.path.insert(0, str(ROOT))
import closed_loop as frozen
import numpy as np
import torch


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Evaluator(frozen.Run):
    def __init__(self, worker):
        self.worker = worker
        self.args = SimpleNamespace(**read(ROOT / 'config.json'))
        self.start = time.time()
        self.probes = read(ROOT / 'heldout_probes.json')
        assert len(self.probes) == 512
        self.probe_hash = digest(ROOT / 'heldout_probes.json')
        self.source_hash = {n: digest(ROOT/n) for n in ['closed_loop.py', 'mechanism.py', 'config.json']}
        packages = {n: importlib.metadata.version(n) for n in ['torch', 'transformers', 'peft', 'accelerate']}
        assert packages == read(ROOT / 'environment.json')['packages']
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(8)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tokenizer = frozen.AutoTokenizer.from_pretrained(self.args.model, revision=self.args.revision)
        self.tokenizer.padding_side = 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = frozen.AutoModelForCausalLM.from_pretrained(self.args.model, revision=self.args.revision,
            torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map='cuda')
        self.model = frozen.get_peft_model(base, frozen.LoraConfig(
            r=self.args.rank, lora_alpha=2*self.args.rank, lora_dropout=0.,
            target_modules='all-linear', task_type='CAUSAL_LM', bias='none'))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.model.enable_input_require_grads()
        self.log('loaded', packages=packages, gpu=torch.cuda.get_device_name(), probes=self.probe_hash)

    def log(self, event, **kw):
        row = dict(event=event, worker=self.worker, seconds=round(time.time()-self.start, 3), **kw)
        print(json.dumps(row), flush=True)
        with (HERE/f'worker_{self.worker}.events.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    def checkpoint(self, round_id):
        path = ROOT / 'fits' / f'online_{round_id:03d}' / 'final_adapter.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.load(state)
        expected = frozen.state_hash(state)
        assert frozen.state_hash(self.state()) == expected
        self.current_hash = expected
        return expected

    def references(self, begin, end):
        return [dict(prompt_ids=self.prompt_ids(q['prompt']),
                     response_ids=self.tokenizer.encode(q['reference'], add_special_tokens=False))
                for q in self.probes[begin:end]]

    def validate_protocol(self):
        self.checkpoint(20)
        saved_final = torch.load(ROOT/'online_final_adapter.pt', map_location='cpu', weights_only=True)
        assert frozen.state_hash(saved_final) == self.current_hash
        old = read(ROOT/'eval'/'online_final.json')
        actual = self.generate([q['prompt'] for q in self.probes[:64]], sampled=False)
        assert actual == old['outputs'][:64], 'Greedy output does not reproduce frozen endpoint'
        losses = self.measure(self.references(0, 64))['per_record']
        error = max(abs(a-b) for a,b in zip(losses, old['reference_nll'][:64]))
        assert error < 1e-7, f'Reference loss mismatch: {error}'
        report = dict(worker=self.worker, checkpoint_hash=self.current_hash,
            probes_sha256=self.probe_hash, frozen_sources=self.source_hash,
            identical_output_records=64, max_reference_nll_error=error)
        frozen.write_json(HERE/f'worker_{self.worker}.validation.json', report)
        self.log('protocol_validated', **{k:v for k,v in report.items() if k != 'worker'})

    def evaluate_round(self, round_id):
        name = f'online_{round_id:03d}'
        self.checkpoint(round_id)
        identity = dict(checkpoint_sha256=self.current_hash, probes_sha256=self.probe_hash,
                        frozen_sources=self.source_hash)
        result_path = HERE/'eval'/f'{name}.json'
        if result_path.exists():
            result = read(result_path)
            assert result['identity'] == identity and result['n'] == 512
            self.log('round_reused', round=round_id)
            return
        outputs, losses = [], []
        prefix = ROOT/'eval'/f'{name}.json'
        if prefix.exists():
            saved = read(prefix)
            assert saved['n'] == 128
            outputs, losses = saved['outputs'], saved['reference_nll']
            assert len(outputs) == len(losses) == 128
            for q,o in zip(self.probes, outputs):
                assert q['prompt'] == o['prompt'] and self.prompt_ids(q['prompt']) == o['prompt_ids']
        reused = len(outputs)
        for begin in range(reused, 512, 64):
            end = begin+64
            cache = HERE/'batches'/name/f'{begin:03d}.json'
            if cache.exists():
                batch = read(cache)
                assert batch['identity'] == identity and batch['begin'] == begin
            else:
                out = self.generate([q['prompt'] for q in self.probes[begin:end]], sampled=False)
                ref = self.measure(self.references(begin, end))
                batch = dict(identity=identity, begin=begin, outputs=out, reference_nll=ref['per_record'])
                frozen.write_json(cache, batch)
            assert len(batch['outputs']) == len(batch['reference_nll']) == 64
            for q,o in zip(self.probes[begin:end], batch['outputs']):
                assert q['prompt'] == o['prompt']
            outputs.extend(batch['outputs']); losses.extend(batch['reference_nll'])
            self.log('batch_done', round=round_id, evaluated=len(outputs), generated=len(outputs)-reused)
        good = [frozen.answer(o['text']) == q['answer'] for q,o in zip(self.probes, outputs)]
        strict = [frozen.answer(o['text'], strict=True) == q['answer'] for q,o in zip(self.probes, outputs)]
        fit = read(ROOT/'fits'/name/'complete.json')
        result = dict(name=name, round=round_id, n=512, identity=identity,
            reused_prefix_n=reused, reused_prefix_path=str(prefix) if reused else None,
            reused_prefix_sha256=digest(prefix) if reused else None,
            accuracy=float(np.mean(good)), strict_accuracy=float(np.mean(strict)),
            correct=good, strict_correct=strict, reference_nll=losses,
            reference_nll_mean=float(np.mean(losses)), reference_nll_std=float(np.std(losses)),
            error_std=float(np.std([1-int(x) for x in good])),
            valid_fraction=float(np.mean([frozen.answer(o['text']) is not None for o in outputs])),
            truncated_fraction=float(np.mean([o['truncated'] for o in outputs])),
            mean_tokens=float(np.mean([len(o['response_ids']) for o in outputs])),
            total_updates=fit['total_updates'], total_tokens=fit['total_tokens'], outputs=outputs)
        assert len(outputs) == len(losses) == len(good) == 512
        frozen.write_json(result_path, result)
        self.log('round_done', round=round_id, accuracy=result['accuracy'], nll=result['reference_nll_mean'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', type=int)
    p.add_argument('--rounds', nargs='+', type=int)
    a = p.parse_args()
    if a.worker is not None:
        runner = Evaluator(a.worker)
        runner.validate_protocol()
        for round_id in a.rounds:
            runner.evaluate_round(round_id)
        runner.log('worker_complete', rounds=a.rounds)
        return
    devices = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    assignments = [[] for _ in devices]
    loads = [0 for _ in devices]
    for r in sorted(range(1, 20), key=lambda r: (r % 2 == 0, r)):
        i = min(range(len(devices)), key=lambda i: loads[i])
        assignments[i].append(r)
        loads[i] += 8 if r % 2 else 6
    frozen.write_json(HERE/'assignment.json', dict(devices=devices, rounds=assignments, missing_batches=loads))
    children = []
    handles = []
    for i,(gpu, rounds) in enumerate(zip(devices, assignments)):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
        handle = (HERE/f'worker_{i}.log').open('w'); handles.append(handle)
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(i), '--rounds', *map(str,sorted(rounds))]
        children.append(subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT))
    while any(c.poll() is None for c in children):
        failures = [c.returncode for c in children if c.poll() is not None and c.returncode != 0]
        if failures:
            for c in children:
                if c.poll() is None: c.terminate()
            raise RuntimeError(f'Worker failed: {failures}')
        time.sleep(5)
    for h in handles: h.close()
    assert all(c.returncode == 0 for c in children)
    frozen.write_json(HERE/'evaluation_complete.json', dict(workers=len(devices), rounds=19, exit_code=0))


if __name__ == '__main__':
    main()
