"""Reproduce the frozen study in a NEW directory, never overwrite old artifacts.

This repeats the same registered frames; it is a reproducibility run, not a new
independent generalization test. Requires the existing native weights and data.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.route4_frozen_rd.runner import initial
from utils.bdrate.io import save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol-source', type=Path, required=True,
                        help='Completed study directory containing frozen metric/normal conventions')
    args = parser.parse_args()
    source = args.protocol_source.resolve()
    root = args.output.resolve()
    initial(root, '25')  # Refuses an existing destination.
    normal = json.loads((source / 'normal_convention_v2.json').read_text())
    control = json.loads((source / 'metric_release_control.json').read_text())
    if not control['all_identical'] or sha256(control['binary']) != control['sha256']:
        raise RuntimeError('Verified metric executable does not match protocol')
    save_json(root / 'normal_convention_v2.json', normal)
    save_json(root / 'metric_release_control.json', control)
    registered = json.loads((source / 'rd_oracle_preregistration.json').read_text())
    registered['script_sha256'] = sha256(Path(__file__).with_name('rd_pool_oracle.py'))
    save_json(root / 'rd_oracle_preregistration.json', registered)
    save_json(root / 'reproduction.json', dict(
        protocol_source=str(source), role='Reproducibility only; same frames are NOT new independent tests',
        normal_convention_sha256=sha256(root / 'normal_convention_v2.json'),
        no_training=True, no_existing_artifacts_overwritten=True))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    def command(name, *arguments):
        return [sys.executable, '-B', str(Path(__file__).with_name(name)), *map(str, arguments)]
    def run(name, *arguments):
        subprocess.run(command(name, *arguments), cwd=ROOT, env=env, check=True)
    run('runner.py', '--output', root, '--stage', 'pilot', '--resume')
    # Validate the fixed family ablation BEFORE Test; its test controller waits
    # until the primary curves/report are complete, avoiding GPU contention.
    with (root / 'fixed_prune.stdout.txt').open('x') as out, (root / 'fixed_prune.stderr.txt').open('x') as err:
        fixed = subprocess.Popen(command('fixed_prune.py', '--root', root), cwd=ROOT, env=env, stdout=out, stderr=err)
        try:
            run('runner.py', '--output', root, '--stage', 'select', '--resume')
            run('runner.py', '--output', root, '--stage', 'test', '--resume')
            run('runner.py', '--output', root, '--stage', 'report', '--resume')
            if fixed.wait() != 0:
                raise RuntimeError('Fixed Prune comparison failed; see its preserved stderr')
            run('finish_oracle.py', '--root', root)
            run('analysis_report.py', '--root', root)
            run('independent_integral.py', '--root', root)
            run('density_audit.py', '--root', root)
            run('finalize_report.py', '--root', root)
        except BaseException:
            # Never terminate a user process. This child is our own controller;
            # no checkpoint or original log is modified by its termination.
            if fixed.poll() is None:
                fixed.terminate()
            raise


if __name__ == '__main__':
    main()
