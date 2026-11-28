"""Extend the existing independent phase audit to larger integer grid phases.

Only the experiment module's phase generator is replaced in this process.
Encoding, serialized inverse-origin metadata, independent decoding, physical
GT metrics and stream accounting reuse sparsepcgc_grid_phase_actual.py.
No training or codec source is modified. This is not a learned Voxel result.

Example (SparsePCGC Python environment):
  python -B experiments/sparsepcgc_extended_grid_phase.py --phase-step 2 \
    --out NEW_DIRECTORY --frame TRAINING_GT.ply --conditions 2 3
"""
import argparse
import importlib.util
import itertools
from pathlib import Path
import sys


def phase_corners(values, repeat, step):
    if tuple(values)!=(0,1) or repeat!=3:
        raise ValueError('Unexpected base-experiment phase-generator contract')
    return itertools.product((0,step),repeat=repeat)


def main():
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument('--phase-step',type=int,required=True)
    args,forwarded=parser.parse_known_args()
    if not 1<=args.phase_step<=8:
        parser.error('This finite audit supports integer phase steps from 1 to 8')
    if any(v in forwarded for v in ('--axis-permutations','--phases-json','--permutations-json')):
        parser.error('Run orientation or fixed-panel experiments separately')
    source=Path(__file__).with_name('sparsepcgc_grid_phase_actual.py')
    spec=importlib.util.spec_from_file_location('extended_phase_base',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.product=lambda values,repeat:phase_corners(values,repeat,args.phase_step)
    sys.argv=[str(source)]+forwarded
    module.main()


if __name__=='__main__':main()
