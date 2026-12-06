"""中断されたRoute8出力だけを退避し、完了cacheは変更せず再利用する。"""
import json,time
from pathlib import Path
from experiments.native_rd_search.worker import Worker

def archive(path):
    path=Path(path)
    if not path.exists():return None
    target=path.with_name(path.name+'.interrupted_'+str(time.time_ns()))
    path.rename(target);return target

def pending_folder(folder):
    folder=Path(folder)
    if not folder.exists():return
    try:
        with(folder/'result.json').open() as handle:json.load(handle)
    except (FileNotFoundError,json.JSONDecodeError):archive(folder)

class ResumableWorker(Worker):
    def request(self,command,folder,**kwargs):
        pending_folder(folder)
        return super().request(command,folder,**kwargs)
