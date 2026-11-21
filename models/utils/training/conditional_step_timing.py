"""Truthful console breakdown for conditional training; no CUDA operations."""
import math
import time


def _seconds(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0.0 else None


def conditional_step_timing_suffix(args, compression, elapsed, scope, step, now=None):
    """Separate GT preparation from MINE evaluation and remaining Step work.

    The interval is time between consecutive Step log lines in the same Epoch.
    It includes cleanup/data-loading gaps that the existing Step stopwatch
    excludes. It is omitted across Epochs or skipped log lines.
    """
    if not bool(getattr(args, 'multi_condition_training', False)):
        return ''
    current = time.perf_counter() if now is None else float(now)
    previous = getattr(args, '_conditional_console_step_clock', None)
    args._conditional_console_step_clock = (scope, int(step), current)
    context = getattr(args, '_autonomous_native_context_debug', None) or {}
    gt = _seconds(context.get('prepare_seconds'))
    actual = _seconds((compression or {}).get('actual_encode_time_total'))
    duration = _seconds(elapsed)
    other = _seconds(duration - gt - actual) if None not in (duration, gt, actual) else None
    values = [('GTprep', gt), ('Actual', actual), ('other', other)]
    if previous is not None and previous[0] == scope and previous[1] + 1 == int(step):
        values.append(('log_interval', _seconds(current - previous[2])))
    return ' | ' + ', '.join(name + ('=n/a' if value is None else '={:.2f}s'.format(value))
                             for name, value in values)
