"""Read-only audit of measured progress; never load weights or alter a Run.

PG loss is a score-function surrogate, not a measured compression cost.
The output directory must be new. No missing/invalid BD value is imputed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_blocks(rows, width):
    """Non-overlapping, complete data sweeps only; raw observations stay intact."""
    result = []
    for start in range(0, len(rows) - width + 1, width):
        block = rows[start:start + width]
        if not all(r.get('valid') and finite(r.get('j_bd')) for r in block):
            continue
        if len({r['series'] for r in block}) != width:
            continue
        result.append(dict(training_step=block[-1]['training_step'],
                           mean_j_bd=sum(r['j_bd'] for r in block) / width,
                           curves=[r['curve'] for r in block]))
    return result


def summarize(root):
    root = Path(root).resolve()
    config = read(root / 'config.json')
    history = read(root / 'history.json')
    validation = read(root / 'validation_history.json')
    if len({r['curve'] for r in history}) != len(history):
        raise ValueError('Duplicate completed curve')
    if [r['curve'] for r in history] != list(range(1, len(history) + 1)):
        raise ValueError('Missing/out-of-order curve; do not silently bridge a gap')
    if any(r['training_step'] != 9 * r['curve'] for r in history):
        raise ValueError('Unexpected curve/Training Step correspondence')
    horizon = config['horizon_curves']
    valid = [r for r in history if r.get('valid') and finite(r.get('j_bd'))]
    modules = {}
    for r in history:
        for name, g in r.get('gradient_audit', {}).items():
            m = modules.setdefault(name, dict(observations=0, clipped=0, max_norm=0.))
            norm = g.get('norm')
            if finite(norm):
                m['observations'] += 1
                m['clipped'] += int(norm > config.get('clip', 1.))
                m['max_norm'] = max(m['max_norm'], norm)
    good_validation = [r for r in validation if r.get('valid') and
                       all(finite(r.get(k)) for k in ('d1', 'd2', 'j_bd'))]
    initial = next((r for r in good_validation if r['curve'] == 0), None)
    final = good_validation[-1] if good_validation else None
    delta = {k: final[k] - initial[k] for k in ('d1', 'd2', 'j_bd')} if initial and final else None
    data = dict(root=str(root), source_manifest_sha256=digest(root / 'sources.json'),
                completed_curves=len(history), planned_horizon=horizon,
                completed_fraction=len(history) / horizon,
                midpoint_reached=len(history) >= math.ceil(horizon / 2),
                full_horizon_completed=len(history) >= horizon,
                valid_curves=len(valid), invalid_curves=len(history) - len(valid),
                training_mean_j_bd=sum(r['j_bd'] for r in valid) / len(valid) if valid else None,
                validation_delta_pp=delta,
                final_validation_both_non_degrading=all(delta[k] <= 0 for k in ('d1', 'd2')) if delta else None,
                gradients=modules,
                note='Training 3 frames and development 4 frames are different populations; '
                     'their absolute means are not a train-to-validation convergence test.')
    return config, history, validation, data


def matched_rows(config, history, other_config, control):
    keys = ('seed', 'series', 'horizon_curves', 'epsilon', 'epsilon_floor',
            'temperature', 'amount_sigma_scale', 'exploration_profile')
    different = [k for k in keys if config.get(k) != other_config.get(k)]
    if different:
        raise ValueError('Unmatched exploration/control settings: ' + ', '.join(different))
    if other_config.get('learn') != 'none':
        raise ValueError('Control must have frozen weights (learn=none)')
    result = []
    for a, b in zip(history, control):
        for k in ('curve', 'training_step', 'series', 'epsilon', 'temperature', 'amount_sigma'):
            if a.get(k) != b.get(k):
                raise ValueError('Unmatched per-curve condition: ' + k)
        valid = bool(a.get('valid') and b.get('valid') and
                     finite(a.get('j_bd')) and finite(b.get('j_bd')))
        result.append(dict(curve=a['curve'], training_step=a['training_step'],
                           series=a['series'], valid_pair=valid,
                           learned_j_bd=a.get('j_bd'), frozen_j_bd=b.get('j_bd'),
                           delta_pp=a['j_bd'] - b['j_bd'] if valid else None))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = [p for root in (args.run, args.control) for p in
              [root / 'config.json', root / 'sources.json', root / 'history.json',
               root / 'validation_history.json']]
    before = {str(p.resolve()): digest(p) for p in inputs}
    ca, ha, va, a = summarize(args.run)
    cb, hb, vb, b = summarize(args.control)
    pairs = matched_rows(ca, ha, cb, hb)
    args.output.mkdir(parents=True, exist_ok=False)
    good = [p['delta_pp'] for p in pairs if p['valid_pair']]
    report = dict(learned=a, frozen=b, matched_pairs=pairs,
                  mean_matched_training_delta_pp=sum(good) / len(good) if good else None,
                  interpretation='Descriptive one-seed, short-prefix comparison, not a '
                  'convergence/generalization guarantee. Same seed does not guarantee '
                  'identical downstream random draws after policy-dependent branches.')
    with (args.output / 'matched_training.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]) if pairs else ['curve'])
        writer.writeheader()
        writer.writerows(pairs)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for label, rows, val in [('Learned A', ha, va), ('Frozen B', hb, vb)]:
        for key, ax in [('j_bd', axes[0, 0]), ('pg_loss', axes[1, 0])]:
            points = [r for r in rows if r.get('valid') and finite(r.get(key))]
            ax.plot([r['training_step'] for r in points], [r[key] for r in points], '.-', label=label)
        blocks = completed_blocks(rows, len(ca['series'].split(',')))
        axes[0, 1].plot([r['training_step'] for r in blocks],
                        [r['mean_j_bd'] for r in blocks], 'o-', label=label)
        points = [r for r in val if r.get('valid') and finite(r.get('j_bd'))]
        axes[1, 1].plot([r['training_step'] for r in points], [r['j_bd'] for r in points], '.-', label=label)
    titles = ['Raw exploratory measured J_BD (%)',
              'Complete 3-frame sweep mean J_BD (%)',
              'PG surrogate loss (not BD-rate)', 'Greedy development J_BD (%)']
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title)
        ax.set_xlabel('Cumulative Training Step')
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / 'Progress_separated.png')
    plt.close(fig)
    after = {str(p.resolve()): digest(p) for p in inputs}
    report['input_hashes_before'] = before
    report['input_files_unchanged'] = before == after
    (args.output / 'audit.json').write_text(json.dumps(report, indent=2))
    if before != after:
        raise RuntimeError('Input files changed during audit; comparison is not a fixed snapshot')
    print(json.dumps({k: report[k] for k in ('mean_matched_training_delta_pp', 'input_files_unchanged')}, indent=2))


if __name__ == '__main__':
    main()
