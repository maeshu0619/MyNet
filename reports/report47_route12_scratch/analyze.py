"""Compare saved CPU probes without pooling them with historical hybrid runs."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from reports.report46_route12_final.progress_audit import summarize, matched_rows
from reports.report46_route12_final.analyze import initial_equivalence
from .initialization import same_state_tensor


def read(path):
    return json.loads(path.read_text())


def state_equal(a, b):
    return a.keys() == b.keys() and all(same_state_tensor(v, b[k]) for k, v in a.items())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('low', 'low-control', 'high', 'high-control'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--rates', type=Path)
    p.add_argument('--broad', type=Path)
    p.add_argument('--broad-control', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    roots = {k: getattr(a, k.replace('-', '_')) for k in ('low', 'low-control', 'high', 'high-control')}
    if a.rates is not None:
        roots['rates'] = a.rates
    if (a.broad is None) != (a.broad_control is None):
        p.error('Broad Amount learning and its own frozen control are a pair')
    if a.broad is not None:
        roots.update({'broad': a.broad, 'broad-control': a.broad_control})
    results, histories = {}, {}
    contracts = set()
    for name, root in roots.items():
        cfg, h, v, summary = summarize(root)
        histories[name] = (cfg, h)
        initial = list(root.glob('initial_training_*.json'))
        summary['initial_training_bd'] = {k: read(initial[0])['summary'][k] for k in ('d1', 'd2', 'j_bd')}
        summary['initialization'] = read(root / 'fresh_initialization.json')
        summary['new_actual'] = read(root / 'actual_budget.json')['used'] if (root / 'actual_budget.json').exists() else 0
        contracts.add(read(root / 'runtime_guard.json')['native_contract'])
        before = torch.load(root / 'initial.pth', map_location='cpu')
        after = torch.load(root / 'latest.pth', map_location='cpu')
        summary['model_unchanged'] = state_equal(before['model'], after['model'])
        summary['observer_unchanged'] = state_equal(before['observer'], after['observer'])
        summary['primary_nonzero_curves'] = {key: sum(r.get('primary_pg_audit', {}).get(key, {}).get('nonzero', 0) > 0 for r in h)
                                           for key in summary['gradients']}
        summary['updated_curves'] = {key: sum(r.get('updates', {}).get(key, 0) > 0 for r in h)
                                    for key in summary['gradients']}
        summary['greedy_measurements'] = [read(root / directory / 'evaluation.json')
            for directory in ('greedy_latest', 'greedy_4', 'greedy_8')
            if (root / directory / 'evaluation.json').exists()]
        summary['greedy_latest'] = max(summary['greedy_measurements'], key=lambda x: x['curve']) if summary['greedy_measurements'] else None
        results[name] = summary
    if len(contracts) != 1:
        raise ValueError('Do not compare different physical Codec contracts as matched results')
    pairs = {}
    for name in ['low', 'high'] + (['rates'] if a.rates is not None else []) + (['broad'] if a.broad is not None else []):
        cfg, h = histories[name]
        control_name = name + '-control' if name != 'rates' else 'high-control'
        control_cfg, control_h = histories[control_name]
        pairs[name] = matched_rows(cfg, h, control_cfg, control_h)
        results[name]['initial_vs_control'] = initial_equivalence(roots[name], roots[control_name])
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, (_, rows) in histories.items():
        for key, ax in [('j_bd', axes[0]), ('pg_loss', axes[1])]:
            ax.plot([r['training_step'] for r in rows], [r[key] for r in rows], '.-', label=name)
    axes[0].set_ylabel('Exploratory measured J_BD (%)')
    axes[1].set_ylabel('PG surrogate (not BD-rate)')
    for ax in axes:
        ax.set_xlabel('Cumulative Training Step')
        ax.legend()
    fig.tight_layout()
    fig.savefig(a.output / 'Training_comparison.png')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for name, summary in results.items():
        measured = sorted(summary['greedy_measurements'], key=lambda x: x['curve'])
        if not measured:
            continue
        for key, ax in zip(('d1', 'd2', 'j_bd'), axes):
            ax.plot([0] + [v['training_step'] for v in measured],
                    [summary['initial_training_bd'][key]] + [v[key] for v in measured],
                    'o-', label=name)
            ax.set_ylabel(key + ' (%)')
            ax.set_xlabel('Cumulative Training Step')
    for ax in axes:
        ax.legend()
    fig.suptitle('Greedy training-frame measurements; only evaluated checkpoints shown')
    fig.tight_layout()
    fig.savefig(a.output / 'Greedy_training_frame.png')
    plt.close(fig)
    (a.output / 'results.json').write_text(json.dumps(dict(runs=results, matched=pairs,
        qualification='CPU, one training frame, short prefixes; not hybrid development/Test qualification'), indent=2))
    print(json.dumps({k: {s: v[s] for s in ('completed_curves', 'training_mean_j_bd', 'primary_nonzero_curves')}
                      for k, v in results.items()}, indent=2))


if __name__ == '__main__':
    main()
