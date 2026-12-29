"""Pure helpers for outcome-verified self-questioning and empirical convergence."""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import re
import struct
from collections import Counter

SOLVER = ("Let's think step by step and enclose the reasoning process and answer within <think> </think> "
          'and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> '
          '<answer> RESULT_NUMBER </answer>. ')


def answer(text, strict=False):
    found = re.findall(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if not found:
        return None
    value = found[-1].strip()
    if not strict:
        value = re.sub(r'[,\s]', '', value)
    if not re.fullmatch(r'[+-]?\d+', value):
        return None
    return int(value)


def question(text):
    found = re.findall(r'<question>\s*(\d{3})\s*[*×x]\s*(\d{3})\s*</question>', text)
    if not found:
        # The task is the arithmetic expression; optional XML is only formatting.
        # Accept no prose, equality, answer, or additional operations here.
        plain = re.fullmatch(r'\s*(\d{3})\s*[*×x]\s*(\d{3})\s*', text)
        if plain:
            found = [plain.groups()]
    if len(found) != 1:
        return None
    a, b = map(int, found[0])
    if not (100 <= a <= 999 and 100 <= b <= 999):
        return None
    return {'a': a, 'b': b, 'answer': a*b, 'prompt': SOLVER+f'Calculate {a} × {b}.'}


def key(q):
    return tuple(sorted((q['a'], q['b'])))


def proposal_prompt(previous):
    context = ''
    if previous:
        lines = [f"{q['a']} × {q['b']}: {q['correct']}/{q['attempts']} correct attempts."
                 for q in previous]
        context = ('\nYour previous practice results were:\n' + '\n'.join(lines) +
                   '\nUse this feedback to choose a useful next practice problem. '
                   'Prefer informative variations; avoid repeating exactly these problems.\n')
    return ('You are choosing arithmetic practice for yourself. Generate one multiplication problem '
            'with two integers from 100 through 999. Choose varied, nontrivial operands. ' + context +
            'Return only <question>A * B</question> with actual integers in place of A and B. '
            'Do not solve it or give its answer.')


def data_hash(records):
    payload = [{'id': r['id'], 'prompt_ids': r['prompt_ids'], 'response_ids': r['response_ids']}
               for r in records]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def empirical_prefix_bound(records):
    """Unrestricted autoregressive empirical optimum, preserving multiplicity.

Two different next tokens after the same full prompt/response prefix cannot
both have probability one. This data-only bound separates that entropy from
optimization error. It is a lower bound for our parameterized model too.
"""
    counts = {}
    total = 0
    for r in records:
        h = hashlib.sha256()
        for token in r['prompt_ids']:
            h.update(struct.pack('<I', token))
        for token in r['response_ids']:
            counts.setdefault(h.digest(), Counter())[token] += 1
            total += 1
            h.update(struct.pack('<I', token))
    entropy, correct = 0., 0
    for c in counts.values():
        n = sum(c.values())
        entropy -= sum(v*math.log(v/n) for v in c.values())
        correct += max(c.values())
    return dict(nll_lower_bound=entropy/total,token_accuracy_upper_bound=correct/total,
                tokens=total,distinct_prefixes=len(counts))


@dataclass
class Convergence:
    """Only training-set metrics enter decisions; cap is deliberately not success."""
    min_epochs: int = 8
    target_nll: float = .02
    target_accuracy: float = .995
    patience: int = 4
    min_delta: float = .0001
    relative_delta: float = .005
    best: float = math.inf
    anchor: float = math.inf
    bad: int = 0
    reductions: int = 0
    confirmation_epoch: int = 0

    def observe(self, epoch, loss, accuracy):
        if not math.isfinite(loss):
            raise ValueError('Nonfinite fitting loss')
        self.best = min(self.best, loss)
        threshold = max(self.min_delta, self.relative_delta * self.anchor) if math.isfinite(self.anchor) else 0.
        if not math.isfinite(self.anchor) or loss < self.anchor - threshold:
            self.anchor, self.bad = loss, 0
        else:
            self.bad += 1
        if epoch < self.min_epochs:
            return 'continue'
        if loss <= self.target_nll and accuracy >= self.target_accuracy:
            if self.confirmation_epoch:
                if epoch - self.confirmation_epoch >= 4:
                    return 'fit_confirmed'
            else:
                self.confirmation_epoch = epoch
                self.bad = 0
                return 'confirm_at_lower_lr'
        elif self.confirmation_epoch:
            self.confirmation_epoch = 0
        if self.bad >= self.patience:
            self.bad = 0
            if self.reductions < 2:
                self.reductions += 1
                self.anchor = loss
                return 'reduce_lr'
            return 'plateau_confirmed'
        return 'continue'

    def state(self):
        return asdict(self)
