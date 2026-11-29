# Frozen-checkpoint Prune-position Actual RD study

This adds independent experiments only. Existing Routes 1–4, train/test/args,
SparsePCGC, checkpoints and old logs are never edited. No optimizer is run.

From `myNet`, use the existing myOA environment:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -B experiments/route4_prune_search/runner.py --output NEW_DIRECTORY
```

The destination must not exist. Stages can also be run separately:

```bash
python -B experiments/route4_prune_search/runner.py --output NEW_DIRECTORY --stage screen
python -B experiments/route4_prune_search/continue.py --root NEW_DIRECTORY
```

Five frozen checkpoints (25, 42, 100, 136, 177 from 20261104/174041) are screened
at voxel sizes 1.5, 2, 3 on the two existing Validation frames. The top two
checkpoints receive bounded score/geometry filters, fixed spatial ablations,
and same-count legal candidate replacement. These are encoder preprocessing
rules using frozen Network outputs, not newly learned Network performance.

Actual bits and decoded D1/D2 determine selection against a PCHIP log-rate
Original-GT curve. Both metrics must improve before a full nine-point Validation
check, and both full Validation BD metrics must improve before new test frames
are evaluated. A failed gate means no costly independent test, not a fabricated
zero or an omitted unfavorable RD point.

All test policies are frozen before any test measurement. There is no test-time
Actual best-of-N selection. Validation pointwise best results, if reported, are
diagnostic Oracle results only. Normal convention, physical transforms, actual
stream accounting and Original-point bpp denominator reuse the previous study.

`capture_worker.py` observes original controller return locals. It records full
proposal pools, scores and executed candidates without changing the return.
Full Plan replay must reproduce Route4. Candidate critic and Actor arrays are
stored separately; a score's existence is not evidence of its Actual accuracy.

Results, raw logs, per-Plan exact coordinates, arrays and Excel reside in the
new output directory. This implementation depends on the existing native/data
paths and immutable archives declared in `runner.py`. It is a research runner,
not a self-contained redistribution of codec weights or evaluation datasets.

If the first complete Validation fails and the primary test was skipped, check
at most the two remaining already promising rules without touching old results:

```bash
python -B experiments/route4_prune_search/followup.py --parent NEW_DIRECTORY
```

This writes `NEW_DIRECTORY/../validation_followup`. It refuses refinement after
the primary test starts. If all complete Validation gates fail, consolidate:

```bash
python -B experiments/route4_prune_search/finalize.py --parent NEW_DIRECTORY
```

The failure-gate consolidation deliberately refuses a successful-test study so
that a future successful experiment cannot inherit a hardcoded failure claim.
