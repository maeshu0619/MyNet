"""Compare isolated production-training runs without rounding measured values."""
import argparse
import json
from pathlib import Path
import re
import statistics

import torch


METRICS = ('StepLoss ', 'StepGeometry ', 'StepBits ', 'StepOps ',
           'CompressionConditionStep:')


def tensor_differences(left, right, prefix=''):
    result = []
    if isinstance(left, torch.Tensor):
        if left.shape != right.shape or left.dtype != right.dtype:
            return [dict(path=prefix, error='shape/dtype mismatch')]
        equal = left == right
        if left.is_floating_point():
            equal = equal | (torch.isnan(left) & torch.isnan(right))
        if not bool(equal.all()):
            delta = (left.double()-right.double()).abs()
            result.append(dict(path=prefix, max_absolute_difference=float(delta[~equal].max())))
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            return [dict(path=prefix, error='key mismatch')]
        for key in left:
            result += tensor_differences(left[key], right[key], f'{prefix}/{key}')
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return [dict(path=prefix, error='length mismatch')]
        for i, (a, b) in enumerate(zip(left, right)):
            result += tensor_differences(a, b, f'{prefix}/{i}')
    elif left != right:
        result.append(dict(path=prefix, left=left, right=right))
    return result


def compare(before, after):
    files = [next((folder/'log').rglob('*.txt')) for folder in (before, after)]
    logs = [file.read_text().splitlines() for file in files]
    metrics = {}
    for key in METRICS:
        lines = [[line for line in log if line.startswith(key)] for log in logs]
        metrics[key] = dict(before_count=len(lines[0]), after_count=len(lines[1]),
                            exactly_equal=(lines[0] == lines[1]) if any(lines) else None)
    durations = []
    for folder in (before, after):
        lines = folder.with_suffix('.log').read_text()
        durations.append([float(s) for s in re.findall(r'Epi\d+/Epo\d+/Step\d+:([\d.]+)s', lines)])
    means = [statistics.mean(items[1:]) for items in durations]
    states = []
    for a in sorted(before.glob('step_*.pth')):
        b = after/a.name
        # Only load checkpoints produced by this local isolated experiment.
        left = torch.load(a, map_location='cpu')
        right = torch.load(b, map_location='cpu')
        states.append(dict(step=a.stem, differences=tensor_differences(left, right)))
    return dict(before=str(before), after=str(after), metrics=metrics,
                step_seconds_before=durations[0], step_seconds_after=durations[1],
                mean_excluding_first_before=means[0], mean_excluding_first_after=means[1],
                reduction_percent=100*(1-means[1]/means[0]), state_comparisons=states)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = compare(args.before, args.after)
    # Exclusive output protects previously recorded experimental evidence.
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    print(json.dumps({key: value[key] for key in ('metrics', 'mean_excluding_first_before',
          'mean_excluding_first_after', 'reduction_percent')}, indent=2))


if __name__ == '__main__':
    main()
