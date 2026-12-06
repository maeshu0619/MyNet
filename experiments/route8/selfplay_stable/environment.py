"""Codecとv1の座標規約を維持し、新規cacheへの書き込みだけを排他化する。"""
import fcntl
import hashlib
from pathlib import Path
from experiments.route8.selfplay.environment import Environment as Original
from experiments.route8.selfplay.actions import canonical,digest


def native_signature(row):
    h=hashlib.sha256()
    for p in row['actual']['streams']:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


class Environment(Original):
    def encode(self,points):
        points=canonical(points);folder=self.root/str(self.v);folder.mkdir(parents=True,exist_ok=True)
        with (folder/(digest(points)+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return super().encode(points)

    def gt_state(self):
        folder=self.root/str(self.v);folder.mkdir(parents=True,exist_ok=True)
        with (folder/'GT_start.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return super().gt_state()
