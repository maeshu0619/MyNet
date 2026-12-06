"""旧cacheを読み取り再利用し、Native実証済みの等価性だけを記録する。"""
import hashlib
import copy
import fcntl
import json
from pathlib import Path
import numpy as np
from experiments.route8.selfplay.environment import Environment as Original
from experiments.route8.selfplay.actions import canonical, digest
from experiments.route8.selfplay_v2.actions import key
from utils.bdrate.io import save_json
from experiments.route8.selfplay_v2.io import replace_json


class Environment(Original):
    def __init__(self, root, record, reuse_roots=(), quality=True):
        super().__init__(root, record, quality)
        self.reuse_roots = [Path(p) for p in reuse_roots]
        self.hits = 0
        self.evidence_path = self.root/'equivalence.json'
        self.evidence = json.loads(self.evidence_path.read_text()) if self.evidence_path.exists() else {}

    def prepare(self, voxel):
        result = super().prepare(voxel)
        # 未知入力と同じ条件で開始。過去の候補探索の証拠をActorへ持ち込まない。
        self.policy_evidence = {}
        return result

    def encode(self, points):
        points = canonical(points); k = digest(points)
        directory = self.root/str(self.v);directory.mkdir(parents=True, exist_ok=True)
        # 実験間で同じ新規状態に到達しても、未完了folderを互いに退避しない。
        with (directory/(k+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._encode_locked(points, k)

    def _encode_locked(self, points, k):
        for parent in self.reuse_roots:
            p = parent/'actual'/self.entry['id']/str(self.v)/k/'row.json'
            if p.exists():
                row = json.loads(p.read_text())
                if row['voxel_size'] != self.v:
                    raise ValueError('量子化条件が異なるcache')
                self.hits += 1
                return row
        return super().encode(points)

    def gt_state(self):
        directory = self.root/str(self.v);directory.mkdir(parents=True, exist_ok=True)
        with (directory/'GT_start.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return super().gt_state()

    def snapshot(self):
        result = {k: getattr(self, k) for k in ('points', 'current', 'inp', 'before_reward', 'invalid', 'last_operations')}
        result['policy_evidence'] = copy.deepcopy(self.policy_evidence)
        return result

    def restore(self, state):
        for k, v in state.items():
            setattr(self, k, copy.deepcopy(v) if k == 'policy_evidence' else v)

    def transition(self, action, root=False):
        prefix = digest(self.points)
        row, done = super().transition(action, root)
        if not root and not self.invalid and 'low' in row['actual']:
            raw = row['actual']
            # ordered X2・物理streamの両方が完全一致した観測のみを証拠とする。
            h = hashlib.sha256(np.load(raw['low']).tobytes())
            for stream in raw['streams']:
                h.update(Path(stream).read_bytes())
            signature = h.hexdigest()
            self.evidence.setdefault(prefix, {})[key(action)] = signature
            self.policy_evidence.setdefault(prefix, {})[key(action)] = signature
            replace_json(self.evidence_path, self.evidence)
        return row, done

    def merge_verified(self, rows):
        # 枝間で更新が漏れると比較baselineの条件付き独立性が壊れる。
        evidence = getattr(self, 'policy_evidence', self.evidence).get(digest(self.points), {})
        seen, result, merged = {}, [], []
        for a in rows:
            signature = evidence.get(key(a))
            if signature is not None and signature in seen:
                merged.append(dict(removed=key(a), retained=seen[signature], native_signature=signature))
            else:
                result.append(a)
                if signature is not None:
                    seen[signature] = key(a)
        return result, merged
