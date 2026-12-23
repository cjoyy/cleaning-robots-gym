"""Tables comparing the baselines with the saved RL evaluations. Run from the repo root.

Remaining dirt is the share of the whole-grid capacity (dirt left / (3 x cleanable cells)).
RL: mean over episodes per training seed, then mean and median over the 10 seeds.
Baselines: mean and median over the 10 evaluation episodes (same reset seeds as the RL evaluation).
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
CELLS = {14: 181, 20: 371, 25: 580, 40: 1487, 50: 2324}
NAMES = {'ppo': 'PPO', 'trpo': 'TRPO', 'a2c': 'A2C', 'dqn': 'DQN', 'sac': 'SAC',
         'sweep': 'Heuristik sapu', 'random': 'Random'}
SOURCES = {
    'static': [('experiments/logs/benchmark_results_v3/eval/eval_primary.csv',
                {'ppo': '40m', 'trpo': '40m', 'a2c': '40m', 'dqn': '40m', 'sac': '40m'})],
    'dynamic': [('tmp/pilot_dyn/eval_dyn_20m.csv', {'ppo': '20m', 'trpo': '20m'}),
                ('tmp/pilot_dyn/eval_dyn_a2c_dqn_sac.csv', {'a2c': '40m', 'dqn': '40m', 'sac': '20m'})],
}


def read(path):
    with open(path, encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def metrics(row):
    grid = int(row['grid'])
    capacity = 3 * CELLS[grid]
    out = {'depletions': float(row['depletions']), 'return': float(row['return'])}
    if row.get('remaining_pct') and 'final_dirt' not in row:  # baselines already use grid capacity
        out['remaining'] = float(row['remaining_pct'])
        out['mean_remaining'] = float(row['mean_remaining_pct'])
    else:
        out['remaining'] = 100 * float(row['final_dirt']) / capacity
        if row.get('mean_dirt_pct'):  # stored relative to the initial dirt
            out['mean_remaining'] = float(row['mean_dirt_pct']) * float(row['initial_dirt']) / capacity
    return out


def collect(setting):
    """{(grid, label): {unit: [episode metrics]}}; unit is a training seed (RL) or an episode."""
    table = {}
    for path, wanted in SOURCES[setting]:
        rows = read(os.path.join(REPO, path))
        for algo, ckpt in wanted.items():
            part = [r for r in rows if r['algo'] == algo and r['ckpt'] == ckpt and r['battery'] == 'random'
                    and r['mode'] == ('argmax' if algo == 'dqn' else 'sample')]
            assert len(part) == 500, (setting, algo, ckpt, len(part))
            for r in part:
                key = (int(r['grid']), f'{NAMES[algo]} {ckpt.upper()}')
                table.setdefault(key, {}).setdefault(r['seed'], []).append(metrics(r))
    for r in read(os.path.join(HERE, 'baselines.csv')):
        if r['setting'] == setting:
            key = (int(r['grid']), NAMES[r['policy']])
            table.setdefault(key, {}).setdefault(r['episode'], []).append(metrics(r))
    return table


def summarise(units):
    per_unit = [{k: np.mean([e[k] for e in episodes]) for k in episodes[0]} for episodes in units.values()]
    result = {k: float(np.mean([u[k] for u in per_unit])) for k in per_unit[0]}
    result['median'] = float(np.median([u['remaining'] for u in per_unit]))
    return result


def main():
    lines = ['# Baseline vs RL', '',
             'Sisa dirt = % dari kapasitas seluruh grid pada step terakhir (makin kecil makin baik). '
             'Return = jumlah reward mentah satu episode (makin besar makin baik); hanya sebanding di '
             'dalam setting yang sama.', '']
    for setting in ('static', 'dynamic'):
        table = collect(setting)
        timed = setting == 'dynamic'
        for grid in CELLS:
            rows = {label: summarise(units) for (g, label), units in table.items() if g == grid}
            lines += [f'## {setting.capitalize()} {grid}x{grid}', '']
            head = ['Metode', 'Sisa dirt mean %', 'median %'] + (['rata-rata sepanjang episode %'] if timed else []) \
                + ['Depletion/episode', 'Return']
            lines += ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
            for label, row in sorted(rows.items(), key=lambda item: -item[1]['return']):
                cells = [label, f"{row['remaining']:.1f}", f"{row['median']:.1f}"]
                if timed:
                    cells.append(f"{row['mean_remaining']:.1f}")
                cells += [f"{row['depletions']:.2f}", f"{row['return']:,.0f}"]
                lines.append('| ' + ' | '.join(cells) + ' |')
            lines.append('')
    text = '\n'.join(lines)
    with open(os.path.join(HERE, 'comparison.md'), 'w', encoding='utf-8') as handle:
        handle.write(text)
    print(text)


if __name__ == '__main__':
    main()
