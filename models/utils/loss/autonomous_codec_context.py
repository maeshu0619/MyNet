"""Read-only observations from the native dense coder's first coded level.

Probabilities describe the unchanged GT context, never a counterfactual
Actual improvement. Native coder methods and arithmetic streams are retained.
"""
import json
import os
from pathlib import Path
import tempfile
import hashlib
import time
import zipfile

import numpy as np


def _write_lossless_observation(stream,values):
    """NPZ at DEFLATE level one; arrays and dtype are unchanged."""
    with zipfile.ZipFile(stream,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        for name,value in values.items():
            with archive.open(name+'.npy','w',force_zip64=True) as member:
                np.lib.format.write_array(member,np.asarray(value),allow_pickle=False)


def codec_context_enabled(args):
    from ..training.sparsepcgc_autonomous_policy import autonomous_search_enabled
    if bool(getattr(args, 'multi_condition_training', False)):
        return autonomous_search_enabled(args) and bool(getattr(args, 'test_route_codec_context', False))
    return (autonomous_search_enabled(args) and bool(getattr(args, 'test_route_codec_context', False))
            and str(getattr(args, 'sparsepcgc_mode', '')).lower() == 'dense_lossy'
            and int(getattr(args, 'sparsepcgc_scale_ae', 0)) == 0
            and float(getattr(args, 'sparsepcgc_voxel_size', 1.)) == 1.
            and int(getattr(args, 'sparsepcgc_pos_quantscale', 1)) == 1)


def prepare_codec_context(args, loss, gt_xyz, cache_key):
    """Use the one initial GT encode also as a frozen native observation.

    No edited alternative is encoded here. Existing GT caches/logs are not
    overwritten: the new native accounting/context fingerprint has its own key.
    """
    args._autonomous_native_context_path = ''
    if not codec_context_enabled(args):
        return None
    import torch
    if gt_xyz.ndim != 3 or gt_xyz.shape[:2] != (1, 3):
        raise ValueError('Native autonomous context requires one full GT cloud')
    conditional = bool(getattr(args, 'multi_condition_training', False))
    if not bool(torch.isfinite(gt_xyz).all()) or (not conditional and not torch.equal(gt_xyz, gt_xyz.round())):
        raise ValueError('Native autonomous context currently requires exact integer GT coordinates')
    if conditional and bool((gt_xyz < 0).any()):
        raise ValueError('Conditional native context currently requires nonnegative coordinates; origin-shift features are not implemented')
    sr = int(getattr(args, 'sparsepcgc_scale_sr', 2))
    ae = int(getattr(args, 'sparsepcgc_scale_ae', 0))
    def values(value):
        return [int(v) for v in value] if isinstance(value, (list, tuple)) else [int(v) for v in str(value).split(',')]
    if (values(getattr(args, 'sparsepcgc_dense_scale_ae_list', '0')) != [ae]
            or values(getattr(args, 'sparsepcgc_dense_scale_sr_list', str(sr))) != [sr]):
        raise ValueError('Native autonomous context requires one matching dense RD setting')
    encoder = loss._get_actual_encoder(args)
    fingerprint = encoder._codec_cache_fingerprint()
    from ..pointcloud.autonomous_context_proposals import canonical_voxel_sha
    rows = gt_xyz[0].T.detach().to(device='cpu', dtype=torch.float64 if conditional else torch.int64).numpy()
    original_rows=rows
    if conditional:
        # The pool operates on codec-grid voxel coordinates. Keep its input
        # identity in that frame; actual encode still receives raw coordinates.
        rows = np.unique(np.round(rows/float(args.sparsepcgc_voxel_size)).astype(np.int64), axis=0)
    voxel_sha = canonical_voxel_sha(rows)
    metadata = dict(schema='native_cdf_context_v1', input_voxel_sha256=voxel_sha,
                    scale=2**(sr+ae), codec_fingerprint=fingerprint)
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    path = Path(str(getattr(args, 'heuristic_guidance_online_cache_dir')))/'native_context_v1'/(key+'.npz')
    cached_gt = loss._get_cached_actual_gt(cache_key)
    started = time.perf_counter()
    encoded = False
    if not path.is_file() or cached_gt is None:
        previous = {k: getattr(args, k, None) for k in (
            '_native_codec_context_output', '_native_codec_context_metadata', '_sparsepcgc_force_fresh_actual_encode')}
        args._native_codec_context_output = str(path) if not path.is_file() else ''
        args._native_codec_context_metadata = metadata
        if not path.is_file():
            args._sparsepcgc_force_fresh_actual_encode = True
        try:
            stats = loss._encode_actual_batch(args, gt_xyz)
        finally:
            for k, value in previous.items():
                if value is None:
                    if hasattr(args, k):delattr(args, k)
                else:setattr(args, k, value)
        if not path.is_file():
            raise RuntimeError('GT encode did not produce its native occupancy context')
        loss._store_cached_actual_gt(cache_key, stats)
        encoded = True
    args._autonomous_native_context_path = str(path)
    if conditional and getattr(args,'conditional_rd_mode','legacy')=='rate_aux':
        # Immutable GT-only statistics for a same-unit Q control variate.
        # They precede this action and cannot contain its Actual outcome.
        args._conditional_q_gt_baseline=dict(loss._get_cached_actual_gt(cache_key))
        if str(getattr(args,'trainORtest','train')).lower()=='train':
            from ..training.quantization_reference import prepare_reference
            prepare_reference(args,loss,original_rows,rows,args._conditional_q_gt_baseline,
                training=not bool(getattr(args,'_inside_condition_validation',False)))
    args._autonomous_native_context_debug = dict(gt_encoded=encoded, context_file=str(path),
        prepare_seconds=time.perf_counter()-started, scale=2**sr)
    return str(path)


class NativeOccupancyRecorder:
    def __init__(self, encoder, extended=False):
        self.path = None
        self.metadata = {}
        self.parts = []
        self.level = 0
        self.extended = bool(extended)
        self.extra = {}
        self.stages = []
        basic = encoder.coder.basic_coder
        encode = basic.encode
        forward = basic.model.upsampler.forward

        def observed_encode(*args, **kwargs):
            self.level = 0
            return encode(*args, **kwargs)

        def observed_forward(x_low, x_high=None, *args, **kwargs):
            result = forward(x_low, x_high, *args, **kwargs)
            if self.path is not None and (self.level == 0 or self.extended):
                from data_utils.sparse_tensor import sort_sparse_tensor, isin
                from decoder import BinaryArithmeticCoding
                from torchac.torchac import _convert_to_int_and_normalize
                import torch
                bac = BinaryArithmeticCoding()
                for output in result['out_cls_list']:
                    output = sort_sparse_tensor(output)
                    prob = torch.sigmoid(output.F).detach().cpu()
                    cdf = _convert_to_int_and_normalize(bac._get_cdf(prob), True).to(torch.int64).numpy() % 65536
                    cdf = cdf.reshape(-1, 3)
                    cdf[:, -1] = 65536
                    p = np.diff(cdf, axis=1)[:, 1].astype(np.float64)/65536.
                    occupied = isin(output.C, x_high.C).detach().cpu().numpy().reshape(-1).astype(np.uint8)
                    if self.level == 0:
                        self.parts.append((output.C[:, 1:].detach().cpu().numpy().copy(), p, occupied))
                    if self.extended:
                        probability_true = np.where(occupied, p, 1.-p)
                        prefix = 'sopa_stage_%03d_' % len(self.stages)
                        self.extra[prefix+'coords'] = output.C[:,1:].detach().cpu().numpy().copy()
                        self.extra[prefix+'probability'] = p.copy()
                        self.extra[prefix+'occupied'] = occupied.copy()
                        self.stages.append(dict(level=self.level, symbols=len(p),
                            occupied=int(occupied.sum()), integer_cdf_nll_bits=float(-np.log2(probability_true).sum())))
            self.level += 1
            return result

        basic.encode = observed_encode
        basic.model.upsampler.forward = observed_forward
        if self.extended:
            original_ae = encoder.coder.model_AE.downsampler.forward
            def observed_ae(*a, **kw):
                result = original_ae(*a, **kw)
                if self.path is not None:
                    latent = result['latent']
                    self.extra['slne_coords'] = latent.C[:, 1:].detach().cpu().numpy().copy()
                    self.extra['slne_features'] = latent.F.detach().cpu().numpy().copy()
                    self.extra['slne_summary'] = self.extra['slne_features'].mean(axis=0)
                    likelihood = result['likelihood'].detach().cpu().numpy()
                    self.extra['slne_nll_bits'] = np.asarray(-np.log2(np.maximum(likelihood, 1e-30)).sum())
                return result
            encoder.coder.model_AE.downsampler.forward = observed_ae

    def begin(self, path, metadata):
        self.path = Path(path)
        self.metadata = dict(metadata)
        self.parts = []
        self.extra = {}
        self.stages = []

    def finish(self):
        if self.path is None:
            return None
        path = self.path
        try:
            if not self.parts:
                raise RuntimeError('Native occupancy recorder saw no coded-level predictions')
            coords = np.concatenate([x[0] for x in self.parts])
            p = np.concatenate([x[1] for x in self.parts])
            occupied = np.concatenate([x[2] for x in self.parts])
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=str(path.parent), suffix='.npz', delete=False) as f:
                temporary = Path(f.name)
                extra = dict(self.extra)
                if self.extended:
                    extra['sopa_stages'] = json.dumps(self.stages)
                values=dict(coords=coords,probability=p,occupied=occupied,
                            metadata=json.dumps(self.metadata,sort_keys=True),**extra)
                if self.extended:
                    _write_lossless_observation(f,values)
                else:
                    np.savez_compressed(f,**values)
            try:
                # An existing observation is immutable. Two workers may race
                # to create the same content-keyed GT cache file.
                os.link(str(temporary), str(path))
            except FileExistsError:
                pass
            finally:
                temporary.unlink()
            return str(path)
        finally:
            self.path = None
            self.parts = []

    def cancel(self):
        self.path = None
        self.parts = []
