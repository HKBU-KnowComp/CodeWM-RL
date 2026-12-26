"""Validation (dev14), test (test16 discrete + confirm6 = 19) and All-33 closed-loop success for the
rows of the paper's Table 1, from revised-planner (wm-planner-v3, effect_prec_opt) control results.

All-33 is the mean over the 33 per-environment success rates (14 dev14 + 14 test16 discrete + 5
confirm6; paper_exclusions.EXCLUDED_ENVS are dropped).  Multi-run rows average the per-run values.
An arm missing from an environment (no compiled candidate) scores 0.

    python scripts/table1_val_all34.py            # Table 1 columns
    python scripts/table1_val_all34.py --domains  # test-set grid / arcade / all, mean +- SD
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from eval_wm_control import _episode_success  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402

ROOT = 'runs/v2/control'
VB, RB = 'rev_valbase_dev14', 'rev_revbase_{}'
GIF3, CWGIF, DABL = 'rev_gif3_{}', 'rev_cwgif_{}', 'rev_dabl_ue_{}'
SUFFIX = '_effect_prec_opt'

# row -> list of runs; each run = (arm, dev14 dir, test16 dir, confirm6 dir)
def same(arm, d):
    return (arm, d.format('dev14'), d.format('test16'), d.format('confirm6'))

def vb(arm, test_tmpl):
    return (arm, VB, test_tmpl.format('test16'), test_tmpl.format('confirm6'))

ROWS = [
    ('Random policy', [vb('random', RB)]),
    ('Base 4B (Best-of-N)', [vb('base4b', RB)]),
    ('Base 4B + WorldCoder', [vb('base4b_worldcoder', RB)]),
    ('Base 4B + GIF-MCTS', [vb('base4b_gifmcts', RB)]),
    ('SFT (Best-of-N)', [same('sft3', RB)]),
    ('SFT + GIF-MCTS', [vb('sft3_gifmcts', RB)]),
    ('Uniform reward', [same(f'uniform_s{s}', RB) for s in range(3)]),
    ('Action-balanced reward', [same(f'macro_s{s}', RB) for s in range(3)]),
    # action-balanced run 0 is the original GRPO v3 adapter (runs/v2/py_grpo/v3)
    ('Action-balanced + GIF-MCTS', [vb('grpo3_gifmcts', RB)] + [vb(f'macro_s{s}_gifmcts', GIF3) for s in (1, 2)]),
    ('Effect-strat. GRPO, shared', [same(f'effect_s{s}', RB) for s in range(3)]),
    ('CodeWM (decoupled)', [same(f'codewm_s{s}', DABL) for s in range(3)]),
    ('Effect-strat. + GIF-MCTS', [vb('effect_s0_gifmcts', RB)] + [vb(f'effect_s{s}_gifmcts', GIF3) for s in (1, 2)]),
    ('CodeWM + GIF-MCTS', [vb(f'cwgif_s{s}', CWGIF) for s in range(3)]),
    ('Teacher', [vb('teacher', RB)]),
]

_cache: dict[str, dict] = {}


def load(d):
    if d not in _cache:
        out = {}
        for f in sorted(glob.glob(f'{ROOT}/{d}{SUFFIX}/*/results.json')):
            envs = json.load(open(f))['envs']
            items = envs.items() if isinstance(envs, dict) else [(x['env'], x) for x in envs]
            for name, x in items:
                if is_excluded(name):
                    continue
                out[name] = {p: [float(_episode_success(name, ep, int(x['max_steps']))) for ep in v['episodes']]
                             for p, v in x['policies'].items()}
        if not out:
            raise FileNotFoundError(d)
        _cache[d] = out
    return _cache[d]


def rates(d, arm, n_env):
    m = load(d)
    if not any(arm in e for e in m.values()):
        raise KeyError(f'{arm} not in {d}')
    assert len(m) == n_env, (d, len(m))
    return [100 * sum(m[e].get(arm, [0] * 10)) / 10 for e in sorted(m)]


def mean(x):
    return sum(x) / len(x)


def domain(spec):
    return 'grid' if spec.startswith('minigrid:') else 'arcade' if spec.startswith(('game:', 'lite:')) else 'other'


def test_domains():
    """Test-set success by domain: mean and SD over evaluation-seed columns, pooling runs as columns."""
    print(f'{"row":28s} {"grid":>12s} {"arcade":>12s} {"all":>12s}')
    for name, runs in ROWS:
        cols = {g: [] for g in ('grid', 'arcade', 'all')}
        for arm, _, dt, dc in runs:
            m = {**load(dt), **load(dc)}
            for g in cols:
                envs = [e for e in sorted(m) if g == 'all' or domain(e) == g]
                cols[g] += [100 * mean([m[e].get(arm, [0] * 10)[j] for e in envs]) for j in range(10)]
        out = []
        for g, c in cols.items():
            mu = mean(c)
            sd = (sum((x - mu) ** 2 for x in c) / (len(c) - 1)) ** 0.5
            out.append(f'{mu:5.1f} +- {sd:4.1f}')
        print(f'{name:28s} ' + ' '.join(f'{o:>12s}' for o in out))


def main():
    print(f'{"row":28s} {"runs":>4s} {"val14":>6s} {"test19":>6s} {"all33":>6s}   per-run val / test19 / all33')
    for name, runs in ROWS:
        vals, tests, alls = [], [], []
        for arm, dv, dt, dc in runs:
            v, t, c = rates(dv, arm, 14), rates(dt, arm, 14), rates(dc, arm, 5)
            vals.append(mean(v)); tests.append(mean(t + c)); alls.append(mean(v + t + c))
        per = ' | '.join(f'{a:.1f}/{b:.1f}/{c:.1f}' for a, b, c in zip(vals, tests, alls))
        print(f'{name:28s} {len(runs):4d} {mean(vals):6.1f} {mean(tests):6.1f} {mean(alls):6.1f}   {per}')


if __name__ == '__main__':
    test_domains() if '--domains' in sys.argv else main()
