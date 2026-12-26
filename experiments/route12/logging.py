"""Expose Route12 logs in the existing date-based Route1 layout."""
from datetime import datetime
from pathlib import Path
from experiments.route9.log_paths import JST
from experiments.route10.monitor import DATED_FILES


def publish(root,log_root=None):
    when=datetime.fromtimestamp((root/'config.json').stat().st_mtime,JST)
    parent=Path(log_root or '/data/maejima/log')/when.strftime('%Y%m%d/MyNetwork_train/SparsePCGC')
    parent.mkdir(parents=True,exist_ok=True)
    prefix=when.strftime('%H%M%S_route12_')+root.name
    for suffix,name in DATED_FILES.items():
        link=parent/(prefix+suffix)
        if link.is_symlink() and link.resolve()==(root/name).resolve():continue
        # Never replace another experiment's file or dangling symlink.
        if link.exists() or link.is_symlink():raise FileExistsError(link)
        link.symlink_to(root/name)
    raw=root/'training.jsonl'
    if not raw.exists() and not raw.is_symlink():raw.symlink_to(root/'MyNetwork_train.txt')
    return parent/(prefix+'.txt')
