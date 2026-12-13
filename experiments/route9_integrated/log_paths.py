"""Route1と同じ日付別フォルダで統合版のログを開けるようにする。"""

from datetime import datetime
import fcntl
from pathlib import Path

from experiments.route9.log_paths import JST, LOG_ROOT


LOG_FILES = {
    ".txt": "monitor/console.log",
    "_training.jsonl": "training.jsonl",
    "_training.csv": "training.csv",
    "_epi_metrics.csv": "episodes.csv",
    "_epi_loss.png": "episode_losses.png",
    "_step_loss.png": "progress.png",
    "_candidates.csv": "candidates.csv",
    "_validation.csv": "validation.csv",
}


def dated_parent(log_root, when):
    return Path(log_root) / when.strftime("%Y%m%d") / "MyNetwork_train" / "SparsePCGC"


def new_run(log_root=LOG_ROOT):
    now = datetime.now(JST)
    parent = dated_parent(log_root, now)
    parent.mkdir(parents=True, exist_ok=True)
    label = now.strftime("%H%M%S") + "_route9_integrated"
    index = 0
    while True:
        folder = parent / (label if index == 0 else f"{label}_{index:02d}")
        try:
            folder.mkdir()
            return folder.resolve()
        except FileExistsError:
            index += 1


def publish_logs(run, log_root=LOG_ROOT, remember_start=False):
    run = Path(run).resolve()
    log_root = Path(log_root).resolve()
    initial = run / "steps/000000.pth"
    recorded = run / "monitor/log_started_at.txt"
    if recorded.is_file():
        when = datetime.fromisoformat(recorded.read_text()).astimezone(JST)
    elif initial.is_file():
        when = datetime.fromtimestamp(initial.stat().st_mtime, JST)
    else:
        when = datetime.now(JST)
        if remember_start:
            recorded.write_text(when.isoformat())
    parent = dated_parent(log_root, when)
    if (
        run.parent.parent.parent.parent == log_root
        and run.parent.name == "SparsePCGC"
        and run.parent.parent.name == "MyNetwork_train"
    ):
        parent, label = run.parent, run.name
    else:
        label = when.strftime("%H%M%S") + "_route9_integrated"
    parent.mkdir(parents=True, exist_ok=True)
    with (parent / ".route9_integrated_logs.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        index = 0
        while True:
            prefix = label if index == 0 else f"{label}_{index:02d}"
            view = parent / prefix
            links = {
                parent / (prefix + ext): run / src for ext, src in LOG_FILES.items()
            }
            if view != run:
                links[view] = run
            if all(
                path.is_symlink()
                and path.resolve() == target.resolve()
                or not (path.exists() or path.is_symlink())
                for path, target in links.items()
            ):
                break
            index += 1
        for path, target in links.items():
            if not path.is_symlink():
                path.symlink_to(target, target_is_directory=(target == run))
    return view, parent / (prefix + ".txt")
