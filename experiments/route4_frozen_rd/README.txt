Frozen Route-4 RD study: no training or changes to existing routes/native codec.

Run from myNet using the myOA Python:
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B experiments/route4_frozen_rd/runner.py --stage pilot --output NEW_DIRECTORY --comparison-checkpoint 25
Then:
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B experiments/route4_frozen_rd/continue_study.py --root NEW_DIRECTORY

Base checkpoint: 20261104/174041/42.pth. Comparison is a filename stem in that
run's existing checkpoint directory. Protocol and split precede measurements.
No checkpoint optimizer/update/save is performed. --resume appends a new pilot
journal, retains failures and reuses completed immutable measurement caches.

Existing Route4 network_output and the original test.py worker are reused.
capture_worker only observes the executed atomic plan. Its full replay must
equal Route4 output. Strength retains deterministic priority prefixes, atomic
Adjust moves and dependencies; it is not random thinning or a learned policy.

The resident native codec serializes scale/origin/stage counts in MYSP0001.
Existing origin fields cost 192 bits within the always-charged 584-bit wrapper.
Checkpoint/strength indices are not decoder inputs. A fresh standalone process
verifies decoding from weights and streams without GT or a Network checkpoint.

Stages: pilot -> Validation-only select -> frozen held-out test -> report.
Test checks frozen source and selection hashes. It never tunes settings from
aggregate test BD-rate. Existing measured frames are not final test evidence.

A_steps is nine-point measurement of the SAME mapping, not a new compressor.
Six-vs-nine differences indicate interpolation sensitivity. Fixed phase,
strength, combined policy and encoder best-of-N are reported independently.
Fair Baselines get the same phase/quantization candidate set; origin-zero
Baseline is an additional anchor. No extrapolation or post-test point removal.

Encoder targets allow a specified 0.25dB loss per metric for feasibility.
BD STILL uses actual measured PSNR: this is NOT a PSNR equivalence tolerance.
serialized_translation sends a bounded global correction in existing origin
fields and applies the same algorithm to Baseline. untransmitted_projection
is ONLY a GT-assisted diagnostic: per-point correction bits are absent and its
optimistic BD must never be claimed as implemented or learned performance.

Normals: Original GT, Open3D KNN16, float32; NOT official CTC normals.
Before held-out testing, a GT-only kNN16 minimum-spanning-forest sign
orientation was added because MPEG averages signed normals. Only normal signs
change; point positions/normal axes/bits/D1 do not. Validation decodes are
re-measured under this fixed convention, retaining old unoriented logs.
Held-out frames share sequences with training; no cross-sequence claim.
Caches retain actual streams/decoded geometry/metric logs. They require equal
grids/transforms/codec weights. Costs distinguish cache reuse, fresh encodes,
verification decodes and inference. Native GT observations are additional work.

Complete reproduction of the final study, including the fixed GT normal
convention, pre-Test registration, fixed Prune comparison and final finite-pool
RD selector (uses NEW_DIRECTORY exclusively):
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B experiments/route4_frozen_rd/reproduce.py --output NEW_DIRECTORY --protocol-source /data/maejima/log/independent_experiments/20261129_route4_frozen_rd_d7dsungc/study_v2

This repeats already measured frames and is NOT new independent test evidence.
Requires the repository's saved Native weights/data and the immutable original
Route4 archives referenced in runner.py. It can take hours; candidate search is
not a fast single-Network inference. No train.py process is started.

Reporting-only commands after final_results.json exists:
python -B experiments/route4_frozen_rd/analysis_report.py --root STUDY_DIRECTORY
python -B experiments/route4_frozen_rd/independent_integral.py --root STUDY_DIRECTORY
They exclusively create new interpretation/verification files, and refuse
overwriting them. Decoder target quality loss 0.25dB is an encoder constraint,
never a PSNR equivalence or metric rounding tolerance.
