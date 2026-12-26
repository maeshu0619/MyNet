"""Route11 monitoring and equivalent training features from measured decode."""

from datetime import datetime
import fcntl
import json
from pathlib import Path

import numpy as np

from experiments.route9.log_paths import JST
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_rd_explore.run import get_grid
from experiments.route10.monitor import DATED_FILES
from experiments.route10.preview import geometry


def measured_features(state, row):
    """Use the same rate/geometry inputs as direct SR after an Actual measurement."""
    current = signature(row)
    if any(current[k] != state.sig[k] for k in ("counts", "origin", "width")):
        raise ValueError("The second-stage edit changed the Native geometry contract")
    reference = get_grid(state.anchor) * state.q
    if not hasattr(state, "before_geometry"):
        state.before_geometry = geometry(reference, decoded(state.anchor), state.q)
    # The SR worker produces coordinates in local physical units. Actual export
    # includes the dataset origin, which must be removed for identical features.
    origin = np.asarray(state.record["entry"]["origin"])
    after = geometry(reference, decoded(row) - origin, state.q)
    delta = 100 * np.log((after + 1) / (state.before_geometry + 1))
    return dict(bits=row["bits"], rate=float(100*np.log(row["bits"]/state.anchor["bits"])),
                order=row["actual"]["low"], geometry=delta.tolist())


def publish(root, log_root):
    when = datetime.fromtimestamp((root/"config.json").stat().st_mtime, JST)
    parent = Path(log_root) / when.strftime("%Y%m%d/MyNetwork_train/SparsePCGC")
    parent.mkdir(parents=True, exist_ok=True)
    label = when.strftime("%H%M%S_route11")
    files = dict(DATED_FILES, **{"_training.jsonl": "training.jsonl"})
    raw = root / "training.jsonl"
    if not raw.exists() and not raw.is_symlink():
        raw.symlink_to(root/"MyNetwork_train.txt")
    with (parent/".route11_logs.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        index = 0
        while True:
            prefix = label if index == 0 else f"{label}_{index:02d}"
            links = {parent/(prefix+suffix): root/name for suffix,name in files.items()}
            if all((p.is_symlink() and p.resolve() == t.resolve())
                   or not (p.exists() or p.is_symlink()) for p,t in links.items()):
                break
            index += 1
        for link, target in links.items():
            if not link.is_symlink():
                link.symlink_to(target)
    return parent/(prefix+".txt")


def record(root, row):
    print(f"Episode {row['episode']}/{row['episodes']} "
          f"Step {row['episode_step']}/{row['episode_steps']} "
          f"update={row['step']} time={row['seconds']:.2f}s "
          f"{row['series']} q={row['q']:g} phase={row['phase']} "
          f"RD={row['measured_rd']:+.6f} loss={row['loss']:+.5f} "
          f"Actual={row['new_actual']} cache={row['reused']} "
          f"ETA={row.get('eta_seconds', 0):.0f}s", flush=True)
    with (root/"MyNetwork_train.txt").open("a") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")


def install_deferred_measurements(env):
    """Cache Native outputs and measure Original-GT quality at the credited stage."""
    if hasattr(env, "full_encode"):
        return
    from experiments.route9.fast_environment import canonical, digest
    from experiments.route9.run import atomic_json

    env.full_encode = env.encode
    env.deferred_quality = False
    env.skipped_quality = 0

    def cached_full(key):
        relative = Path(str(env.v))/key/env.metric_key/"row.json"
        paths = [env.global_root/relative, env.legacy/relative]
        roots = list(getattr(env, "caches", ()))
        if getattr(env, "run_cache", None):
            roots.append(env.run_cache)
        paths += [Path(p)/"actual_cache"/env.worker.contract/env.entry["source_sha256"]/relative
                  for p in roots]
        for path in paths:
            if path.is_file():
                return json.loads(path.read_text())
        return None

    def encode(points):
        if not env.deferred_quality:
            key = digest(points)
            full = cached_full(key)
            if full is not None:
                env.reused_calls += 1
                return full
            native = env.global_root/str(env.v)/key/"native_only"/"row.json"
            if native.is_file():
                env.reused_calls += 1
                return ensure_quality(json.loads(native.read_text()))
            return env.full_encode(points)
        points = canonical(points)
        key = digest(points)
        full = cached_full(key)
        if full is not None:
            env.reused_calls += 1
            return full
        folder = env.global_root/str(env.v)/key/"native_only"
        folder.mkdir(parents=True, exist_ok=True)
        env.skipped_quality += int(not (folder/"row.json").is_file())
        quality, metric_key = env.quality, env.metric_key
        try:
            env.quality, env.metric_key = False, "native_only"
            return env._encode_one(points, folder)
        finally:
            env.quality, env.metric_key = quality, metric_key

    def ensure_quality(row):
        if "d1_psnr" in row and "d2_psnr" in row:
            return row
        key = digest(get_grid(row))
        full = cached_full(key)
        if full is not None:
            return full
        folder = env.global_root/str(env.v)/key/env.metric_key
        folder.mkdir(parents=True, exist_ok=True)
        q = env.metric.evaluate(row["actual"]["decoded_path"], folder/"metric")
        result = dict(row, **q, quality_contract=env.metric_key)
        atomic_json(folder/"row.json", result)
        return result

    env.encode = encode
    env.ensure_quality = ensure_quality
