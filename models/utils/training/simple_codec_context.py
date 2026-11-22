"""Route 3 frozen GT cache; resident codec and original recorder are reused."""
import hashlib
import json
from pathlib import Path
import time
import os
import tempfile

from utils.bdrate.native_context import InferenceNativeContext
from utils.bdrate.io import json_safe


class SimpleCodecContext(InferenceNativeContext):
    def prepare(self, points, cache_key):
        started = time.perf_counter()
        frame = Path(cache_key).resolve()
        self.args._current_input_file = str(frame)
        stat = frame.stat()
        encoder = self._get_actual_encoder(self.args)
        values = points.detach().cpu().contiguous().numpy()
        identity = dict(schema='simple_original_GT_v1', frame=str(frame),
            stat=(stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns),
            input_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
            codec=encoder._codec_cache_fingerprint(),
            d2_measured=str(self.args.trainORtest).lower()=='train' and self.args.conditional_rd_mode!='legacy')
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        key = str(frame)+'|simple:'+digest
        root = Path(self.args.simple_cache_dir)/'original_gt_actual_v1'
        file = root/(digest+'.json')
        payload = json.loads(file.read_text()) if file.is_file() else None
        # Native cells and bits are immutable GT observations, never learned
        # feature tensors or replay actions. Missing context forces re-encode.
        if payload and Path(payload['native_path']).is_file():
            self.gt_cache[key] = dict(payload['stats'])
            path = payload['native_path']
            self.args._autonomous_native_context_path = path
            self.args._conditional_q_gt_baseline = dict(payload['stats'])
            encoded = False
        else:
            path = super().prepare(points, key)
            payload = dict(identity=identity, stats=self.gt_cache[key], native_path=str(path))
            root.mkdir(parents=True, exist_ok=True)
            # Do not replace an existing cache entry or a legacy run artifact.
            if not file.exists():
                fd, temporary = tempfile.mkstemp(dir=str(root))
                try:
                    with os.fdopen(fd, 'w') as handle:
                        json.dump(json_safe(payload), handle)
                    try:
                        os.link(temporary, str(file))
                    except FileExistsError:
                        pass
                finally:
                    Path(temporary).unlink()
            encoded = True
        self.current_baseline = dict(self.gt_cache[key])
        self.args._autonomous_native_context_debug = dict(gt_encoded=encoded, context_file=str(path),
            prepare_seconds=time.perf_counter()-started)
        return path

    def encode_edited(self, xyz):
        from .compression_conditions import condition
        import torch
        with torch.inference_mode():
            result = dict(self._get_actual_encoder(self.args).encode_bits(xyz))
        if result.get('sparsepcgc_condition') != condition(self.args):
            raise ValueError('Route 3 Actual condition does not match its action')
        parts = sum(result[k] for k in ('sparsepcgc_sopa_main_bits','sparsepcgc_slne_bits','sparsepcgc_wrapper_bits'))
        if parts!=result['bit'] or (not self.args.sparsepcgc_scale_ae and result['sparsepcgc_slne_bits']!=0):
            raise ValueError('Route 3 Actual stream accounting mismatch')
        return result
