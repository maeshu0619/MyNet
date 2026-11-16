"""Prepare the frozen GT observation required by autonomous SparsePCGC inference.

This adapter calls the existing context recorder and actual encoder. It has no
Network, Surrogate, optimizer or candidate-search loop. Its GT encode is only an
input observation; BD-rate always uses the independent final decoded RD streams.
"""


def inference_voxel_context(points, args, legacy_builder):
    """Autonomous inference needs the same minimal canonical context as train."""
    from models.utils.training.sparsepcgc_autonomous_policy import autonomous_search_enabled
    if autonomous_search_enabled(args):
        from models.utils.training.train_runtime import _build_full_cloud_octree_context_for_train
        return _build_full_cloud_octree_context_for_train(points[:, :3, :], args, coord_scale=None)
    return legacy_builder(points, args)


class InferenceNativeContext:
    def __init__(self, args, writer=None):
        self.args = args
        self.writer = writer
        self.encoder = None
        self.gt_cache = {}

    def _get_actual_encoder(self, args):
        if self.encoder is None:
            from models.utils.loss.actual_encoder import build_actual_encoder
            self.encoder = build_actual_encoder(args, writer=self.writer)
        return self.encoder

    def _get_cached_actual_gt(self, cache_key):
        return self.gt_cache.get(cache_key)

    def _store_cached_actual_gt(self, cache_key, stats):
        self.gt_cache[cache_key] = dict(stats)

    def _encode_actual_batch(self, args, xyz):
        import torch
        # prepare_codec_context has already validated B=1 and integer GT.
        with torch.inference_mode():
            return dict(self._get_actual_encoder(args).encode_bits(xyz[0].to(torch.float32)))

    def prepare(self, points, cache_key):
        from models.utils.loss.autonomous_codec_context import prepare_codec_context
        if bool(getattr(self.args, 'multi_condition_training', False)):
            self.args._current_input_file = str(cache_key).split('|', 1)[0]
        return prepare_codec_context(self.args, self, points[:, :3, :], cache_key)

    def close(self):
        if self.encoder is not None:
            self.encoder.close()
            self.encoder = None
