"""v2専用の可変状態を原子的に保存する。旧成果物には使用しない。"""
import json
import time
from pathlib import Path


def replace_json(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp_'+str(time.time_ns()))
    with tmp.open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
    tmp.replace(path)
