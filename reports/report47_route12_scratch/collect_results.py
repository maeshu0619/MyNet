"""Read completed measurements only; keep CPU diagnostics separate from hybrid."""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path


BASE = Path('/data/maejima/log/20270101/MyNet_train')
RUNS = dict(low='132958', low_fixed='133708', high='133948', high_fixed='134118',
            rates='135506', direct='142742', broad='165701', broad_fixed='165702')


def read(p):
    return json.loads(p.read_text())


def brief(value):
    return {k: value.get(k) for k in ('curve', 'training_step', 'd1', 'd2', 'j_bd', 'valid', 'invalid_reason')}


def p95(values):
    if not values:
        return None
    s = sorted(values)
    index = .95*(len(s)-1)
    lo, hi = math.floor(index), math.ceil(index)
    return s[lo] + (s[hi]-s[lo])*(index-lo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result, raw = {}, {}
    for label, name in RUNS.items():
        root = BASE / name
        if not (root / 'history.json').exists():
            continue
        h = read(root / 'history.json')
        raw[label] = h
        times = [r['update_seconds'] for r in h]
        groups = sorted({k for r in h for k in r.get('updates', {})})
        initial = sorted(root.glob('initial_training_*.json'))
        amount = {op: collections.Counter(i for r in h for i in r.get('observer_amount_indices', {}).get(op, []))
                  for op in ('Add', 'Prune', 'Adjust')}
        value = dict(run=str(root), complete_curves=len(h), history=[brief(r) for r in h],
                     training_initial=brief(read(initial[0])['summary']) if initial else None,
                     initial_receipt=read(root / 'fresh_initialization.json'),
                     physical_contract=read(root / 'runtime_guard.json')['native_contract'],
                     new_actual=read(root / 'actual_budget.json')['used'],
                     primary_pg_curves={k: sum(r.get('primary_pg_audit', {}).get(k, {}).get('nonzero', 0)>0 for r in h) for k in groups},
                     updated_curves={k: sum(r.get('updates', {}).get(k, 0)>0 for r in h) for k in groups},
                     max_primary_pg_elements={k: max([r.get('primary_pg_audit', {}).get(k, {}).get('nonzero', 0) for r in h] or [0]) for k in groups},
                     max_updated_elements={k: max([r.get('updates', {}).get(k, 0) for r in h] or [0]) for k in groups},
                     pre_clip_norm_max={k: max([r.get('gradient_audit', {}).get(k, {}).get('norm', 0) for r in h] or [0]) for k in groups},
                     post_clip_norm_max={k: max([r.get('post_clip_audit', {}).get(k, {}).get('norm', 0) for r in h] or [0]) for k in groups},
                     clipped_curves={k: sum(r.get('gradient_audit', {}).get(k, {}).get('norm', 0)>1 for r in h) for k in groups},
                     relative_update_max={k: max([r.get('relative_updates', {}).get(k, 0) or 0 for r in h] or [0]) for k in groups},
                     amount_bins=dict(amount),
                     completed_curve_wall_seconds=times,
                     mean_curve_seconds=statistics.mean(times) if times else None,
                     median_curve_seconds=statistics.median(times) if times else None,
                     p95_curve_seconds=p95(times),
                     recorded_main_peak_rss_mib=max([r.get('main_peak_rss_mib', 0) for r in h] or [0]),
                     memory_note='Main Python process only; excludes separate Codec workers and other users. GPU diagnostic use is zero.',
                     timing_note='update_seconds starts BEFORE rollout; includes curve construction and backward. Do not add seconds to it.',
                     greedy={})
        for directory in sorted(root.glob('greedy*')):
            f = directory / 'evaluation.json'
            if f.exists():
                e = read(f)
                value['greedy'][directory.name] = dict(brief(e), path=str(f))
        if label == 'broad':
            p = Path('/data/maejima/log/independent_experiments/report47_broad_cpu_greedy2/evaluation.json')
            if p.exists():
                value['greedy']['read_only_source_after2'] = dict(brief(read(p)), path=str(p))
        result[label] = value
    development = {}
    for label in ('initial', 'after4', 'after8', 'broad_after4', 'broad_after8'):
        name = ('report47_broad_cpu_dev4_' + label[6:] if label.startswith('broad_') else 'report47_cpu_dev4_' + label)
        p = Path('/data/maejima/log/independent_experiments') / name / 'evaluation.json'
        if p.exists():
            e = read(p)
            development[label] = dict(brief(e), path=str(p),
                frames=[dict(name=s.get('series'), **brief(s.get('summary', s))) for s in e['series']])
        else:
            development[label] = dict(complete=False, expected=str(p))
    contracts = {v['physical_contract'] for v in result.values()}
    if len(contracts) != 1:
        raise ValueError('Physical contracts differ: do not pool CPU/hybrid results')
    report = dict(backend='CPU diagnostic only; no hybrid qualification', runs=result,
                  development=development,
                  interpretation='One seed/one training frame. Development is not independent Test. '
                  'Unmeasured values are absent; exploratory curves are not greedy validation.')
    (args.output / 'measurements.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for label in ('low', 'low_fixed', 'high', 'high_fixed', 'broad', 'broad_fixed'):
        if label not in raw:
            continue
        h = raw[label]
        for key, ax in [('j_bd', axes[0, 0]), ('pg_loss', axes[1, 0])]:
            ax.plot([r['training_step'] for r in h], [r[key] for r in h], '.-', label=label)
        points = [(0, result[label]['training_initial'])] if result[label]['training_initial'] else []
        points += [(v['training_step'], v) for v in result[label]['greedy'].values()]
        points.sort(key=lambda item: item[0])
        for key, ax in [('d1', axes[0, 1]), ('d2', axes[1, 1])]:
            ax.plot([s for s, _ in points], [v[key] for _, v in points], '.-', label=label)
    titles = ['Raw exploratory J_BD (%)', 'Greedy training-frame D1 (%)',
              'PG surrogate loss (not BD-rate)', 'Greedy training-frame D2 (%)']
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel('Actual cumulative Training Step')
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output / 'Learning_and_frozen_control.png')
    plt.close(fig)
    # Keep separately executed validation out of the raw training histories.
    # Broad only changes the stochastic branch: the fresh theta0 greedy
    # function is identical, with the same model and observer state hashes.
    initial = development['initial']
    if initial.get('valid'):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for method, labels in [('original Amount', ('after4','after8')),
                               ('broad Amount', ('broad_after4','broad_after8'))]:
            if method == 'broad Amount':
                if not all(result['high']['initial_receipt'][k]==result['broad']['initial_receipt'][k]
                           for k in ('model_sha256','observer_sha256')):
                    raise ValueError('Cannot reuse theta0 validation for different initial weights')
            measured = [initial] + [development[k] for k in labels if development[k].get('valid')]
            for key, ax in zip(('d1','d2','j_bd'), axes):
                ax.plot([0]+[v['training_step'] for v in measured[1:]],
                        [v[key] for v in measured], '.-', label=method)
        for key, ax in zip(('D1','D2','J_BD'), axes):
            ax.set_title('Greedy development4 '+key+' (%) — CPU only')
            ax.set_xlabel('Actual cumulative Training Step')
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.output/'Development_validation.png')
        plt.close(fig)
    print(json.dumps(dict(completed={k: v['complete_curves'] for k, v in result.items()}, development=development), indent=2))


if __name__ == '__main__':
    main()
