# Route12 measured nine-point BD experiment (Report41)

**NO-GO for formal long training.** This is an independent experimental path. Adapter/fusion unfreezing and automatic development-validation gates are not integrated; only `fixed` and conditional `where` are selectable. Existing joint/half/shared routes are unchanged. No performance improvement is established.

The collector freezes weights for all nine quantization conditions, accumulates sampled-action log probabilities, calculates strict physical-rate Akima BD (PCHIP confirmation), then performs one optimizer update. The final implementation measures a same-weight deterministic nine-point baseline once at initialization, restores RNGs, then uses the previous-curve EMA as an action-independent baseline. Old log probabilities/RD points are never mixed into the current reward curve. This avoids doubling all later updates. An invalid strict curve stops before update; points are not removed or imputed. Failed/partial curves are retained for diagnosis and are not training successes. The scorer uses counterfactual whole-curve BD teachers, not the former single-point J targets.

One curve is currently one Episode and nine environment Training Steps. A curve checkpoint includes model/conditional observer, optimizers, EMA baseline and RNG states. Resume is only at completed-curve boundaries; a partial curve is restarted, never reused with stale log probabilities. Source-hash mismatch blocks resume. Full real-cloud split/continuous equality has not been verified.

Only new directories should be used. CPU results are not comparable with formal hybrid thresholds. The CLI below is implemented; end-to-end qualification is incomplete.

```bash
# Independent CPU diagnostic only; not a long-training recommendation
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd_pilot_new \
 --cpu-diagnostic --curves 1 --series loot --observer-stage where --budget 100

# Resume the same unchanged revision to a cumulative target of 2 curves
python -B train.py --test_route 12 --bd-curve-policy \
 --run-root /data/maejima/log/independent_experiments/route12_bd_pilot_new \
 --cpu-diagnostic --curves 2 --series loot --observer-stage where --budget 100 --resume

# Deterministic evaluation writes a separate new directory; never overwrites training
python -B train.py --test_route 12 --bd-curve-policy --mode evaluate \
 --run-root /data/maejima/log/independent_experiments/route12_bd_pilot_new \
 --output /data/maejima/log/independent_experiments/route12_bd_pilot_eval_new \
 --cpu-diagnostic --curves 1 --series loot --observer-stage where --budget 100
```

`--checkpoint PATH` is evaluation-only; use `initial.pth` for update-zero and `latest.pth` for post-update evaluation. Evaluation can select a registered development frame with `--series`; it is not an independent Test. A clean arbitrary-PLY entry, automatic full development grouping, best-checkpoint selection, and formal stage progression are not supplied by this experimental CLI. Do not treat it as a replacement for JOINT_README's established runner.

The fixed Encoder's existing feature cache remains available. `bd_prefix.FusionPrefix` implements and unit-tests a 384-channel pre-fusion cache with a recomputed differentiable suffix, but is not yet connected to the observer's real Prune graph. Learned outputs/final Plans are never served from a frozen-output cache.

`--learn none` is a frozen-weight exploration control (no optimizer updates). `--epsilon 0 --learn none` disables sampling and updates; formal train/infer zero-exploration equivalence remains to be checked on all 18 hybrid conditions. Training frame names are restricted to the declared training split; evaluation can address registered development frames.

During training with epsilon>0 the two additional proposals are sampled from the inherited actor policy at every eligible width, so proposal PG is not lost when a short seed happens to choose only exploit branches. Inference and epsilon0 preserve the greedy proposal algorithm. The initial observer residual uses `base + (current - reference)` to preserve exact zero adaptation, including small logits.

CPU runs v4/v5/v6 and the two post-update evaluations are archived in Report41. v6 shows nonzero measured-BD-PG gradients for the basic policy, additional actor, and observer MLP. Deterministic evaluation did not improve the initial combined BD objective. These runs are independent one-update diagnostics, not a successful long-training trajectory.
