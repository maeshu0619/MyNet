"""実測済みのActor64＋採点器64を読み取り専用で選ぶ。"""
import math
import os
from pathlib import Path

from utils.bdrate.io import sha256

LOG = Path("/data/maejima/log/independent_experiments")
RUN = LOG / "route9_actor_long_U1VRvO"
ACTOR_SHA = "a6a933458874dc59b8e9c14245b34844726e8d8e653c36ceb9f1d90fb5148def"
SELECTOR_SHA = "d1e9e9f80f8eb9e1396cf563f441ac85cf72c0c29edd1b6bfcea9458a1e430d8"
EXPORT = RUN / "exports" / ACTOR_SHA
ACTOR = EXPORT / "checkpoint.pth"
SELECTOR = EXPORT / "selector.pth"
EVIDENCE = RUN / "validation" / SELECTOR_SHA[:16]


def verified_selector():
    if sha256(ACTOR) != ACTOR_SHA or sha256(SELECTOR) != SELECTOR_SHA:
        raise ValueError("64更新版の署名が検証済みの値と一致しません")
    return SELECTOR


def infer_best(args, run):
    if args.input is None or args.output is None:
        raise ValueError("--input と --output を指定してください")
    if not args.input.is_file():
        raise FileNotFoundError(args.input)
    if not math.isfinite(args.voxel_size) or args.voxel_size <= 0:
        raise ValueError("--voxel-size は有限な正の値を指定してください")
    if args.peak != 1023.0:
        raise ValueError("検証済み64更新版は --peak 1023 を使用します")
    if args.output.exists():
        raise FileExistsError(args.output)

    from experiments.route9_online.foundation import Foundation
    from experiments.route9_online.run import lock
    from experiments.route9_selector.evaluate import infer

    cp = verified_selector()
    os.environ.setdefault(
        "ROUTE9_JOINT_NATIVE_MEMORY_MIB", str(args.native_memory_mib or 6144)
    )
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        infer(run, cp, args.input, args.voxel_size, args.output, Foundation(run), True)
