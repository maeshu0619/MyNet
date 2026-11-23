"""Lossless disk cache for repeatedly parsed original geometry (route 3).

Source identity includes content SHA256, inode/ctime/mtime/size and loader convention. Array
shape, dtype and content digest are checked before reuse. No point is sampled,
quantized or reordered; cache publication never replaces an existing file.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np

from ..data.dataset import load_ply


def source_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


class OriginalGeometryCache:
    def __init__(self, root):
        self.root = Path(root)/'original_geometry_float32_v1'

    def get(self, path, loader='numpy'):
        source = Path(path).resolve()
        stat = source.stat()
        identity = dict(path=str(source), source_sha256=source_digest(source), stat=(stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns), loader=loader, geometry_dtype='float32')
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        file, meta = self.root/(key+'.npy'), self.root/(key+'.json')
        if meta.is_file() and file.is_file():
            expected = json.loads(meta.read_text())
            points = np.load(file, mmap_mode='r', allow_pickle=False)
            if (points.dtype!=np.float32 or points.ndim!=2 or points.shape[1]!=3 or not len(points)
                    or list(points.shape)!=expected['shape'] or not np.isfinite(points).all()
                    or hashlib.sha256(points.tobytes()).hexdigest()!=expected['sha256']):
                raise ValueError('Corrupt immutable original-geometry cache: '+str(file))
            return points
        points = np.ascontiguousarray(load_ply(str(source), return_color=False, loader=loader)[:, :3], dtype=np.float32)
        after = source.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)!=(after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('Original geometry changed while loading: '+str(source))
        self.root.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=str(self.root))
        try:
            with os.fdopen(fd, 'wb') as handle:
                np.save(handle, points, allow_pickle=False)
            try:
                os.link(temporary, str(file))
            except FileExistsError:
                existing = np.load(file, allow_pickle=False)
                if not np.array_equal(existing, points):
                    raise ValueError('Conflicting immutable geometry cache')
        finally:
            Path(temporary).unlink()
        try:
            with meta.open('x') as handle:
                json.dump(dict(identity=identity, shape=list(points.shape),
                    sha256=hashlib.sha256(points.tobytes()).hexdigest()), handle)
        except FileExistsError:
            pass
        return points
