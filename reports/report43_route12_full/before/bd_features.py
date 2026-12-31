"""Prune-only feature residual on a frozen candidate pool and frozen Amount.

The original observer still builds every pool and all non-Prune decisions.
Only the conditional ordering receives the learned feature residual. No cached
learned tensor is reused. Prefix cache contains the immutable 384ch input only.
"""
import copy
import inspect
import textwrap
import types
import torch
from torch import nn
from .bd_prefix import FusionPrefix


def differentiable_pool_score(value, args):
    """Same inherited forward, with the complete derivative of learned statistics.

    The legacy observer stops gradients through centering/scaling. Those are
    constants in its frozen path; they depend on theta in the new suffix.
    """
    value=torch.nan_to_num(value.float(),nan=0.,posinf=0.,neginf=0.)
    if value.numel()<=1:return value-value
    centered=value-value.mean()
    # A clamp AFTER sqrt(0) still creates NaN in its backward (0/0).
    # This positive inner floor is far below the mandatory outer scale floor.
    scale=centered.square().mean().clamp_min(1e-24).sqrt().clamp_min(max(float(getattr(args,'heuristic_guidance_network_score_scale',1.)),1e-6))
    temperature=max(float(getattr(args,'heuristic_guidance_network_score_temperature',1.)),1e-6)
    return .5*torch.tanh(centered/scale/temperature)


def differentiable_standardize(value):
    value=value.float().reshape(-1)
    if value.numel()<=1:return value*0.
    centered=value-value.mean()
    eps=torch.finfo(value.dtype).eps
    return centered/centered.square().mean().clamp_min(eps*eps).sqrt()


def feature_rms(value):
    return value.float().square().mean((1,2),keepdim=True).clamp_min(1e-12).sqrt()


def normalized_prune_delta(actuator, baseline, delta):
    """Keep the inherited slot's normalization and units, including at tiny pool variance."""
    with torch.no_grad():
        reference=actuator._standardize_candidate_feature(actuator._normalize_candidate_network_score(baseline))
    current=differentiable_standardize(differentiable_pool_score(baseline+delta,getattr(actuator,'args',None)))
    return current-reference


class PruneFeatures(nn.Module):
    def __init__(self, observer):
        super().__init__()
        self.adapter = copy.deepcopy(observer.point_transformer_feature_adapter)
        self.fusion = copy.deepcopy(observer.geometry_encoder.fuse_mlp)
        # Affine BN parameters may learn, running statistics remain inherited.
        self.adapter.eval()
        self.fusion.eval()
        self.reference = (observer,)
        self.prefix = FusionPrefix(observer.geometry_encoder, capacity=32)
        self.stage = 2
        self.live_features = None
        self.fixed_features = None
        self.head_input = None
        self.candidate_delta = None
        self.set_stage(2)

    def set_stage(self, stage):
        self.stage = stage
        self.adapter.requires_grad_(stage >= 3)
        self.fusion.requires_grad_(stage >= 4)

    def attach(self):
        observer = self.reference[0]
        original = observer._point_transformer_features_for_nodes
        method = original.__func__
        source = textwrap.dedent(inspect.getsource(method))
        marker = 'frozen_encoder = bool(getattr(self.args, "encoder_0grad", True))'
        if source.count(marker) != 1:
            raise RuntimeError('Frozen node feature source contract changed')
        source = source.replace(marker, 'frozen_encoder = False')
        namespace = dict(method.__globals__)
        exec(compile(source, inspect.getsourcefile(method), 'exec'), namespace)
        replay = namespace[method.__name__]
        owner = self

        class Context:
            frozen = False
            def __getattr__(self, name):
                return getattr(observer, name)

            def geometry_encoder(self, xyz, feat=None):
                return None, owner.prefix(xyz, feat, suffix=observer.geometry_encoder.fuse_mlp if self.frozen else owner.fusion)

            def _get_point_transformer_feature_cache(self, *args):
                return None

            def _put_point_transformer_feature_cache(self, *args):
                pass

            def _adapt_point_transformer_features(self, x):
                rms = feature_rms(x)
                scale = max(float(getattr(observer.args, 'point_transformer_node_feature_scale', .25)), 0.)
                adapter = observer.point_transformer_feature_adapter if self.frozen else owner.adapter
                return adapter((x / rms.to(x)).clamp(-8., 8.)) * scale

        context = Context()

        def node_features(_self, *args, **kwargs):
            result = original(*args, **kwargs)
            owner.candidate_delta = None
            owner.fixed_features = result[0].detach()
            if owner.stage >= 3:
                context.frozen = True
                with torch.no_grad():
                    owner.fixed_features = replay(context, *args, **kwargs)[0]
                context.frozen = False
                with torch.enable_grad():
                    owner.live_features = replay(context, *args, **kwargs)[0]
            else:
                owner.live_features = None
            return result  # Frozen original feeds every other latent decision.

        observer.__dict__['_point_transformer_features_for_nodes'] = types.MethodType(node_features, observer)
        actuator = observer.actuator
        run_head = actuator._run_large_head

        def capture(_self, head, inputs):
            if head is actuator.prune_location_head:
                owner.head_input = inputs.detach()
            return run_head(head, inputs)

        actuator.__dict__['_run_large_head'] = types.MethodType(capture, actuator)
        gather = actuator._gather_candidate_head_scores

        def scores(_self, guidance, *args, **kwargs):
            result = gather(guidance, *args, **kwargs)
            if owner.live_features is not None:
                mapping = guidance['candidate_tensor_map']['Prune']
                ids = mapping['source_index'].long()
                if len(ids) and bool(((ids < 0) | (ids >= owner.head_input.shape[-1])).any()):
                    raise ValueError('Prune source map not aligned with fixed actuator nodes')
                if len(ids):
                    with torch.enable_grad():
                        fixed = owner.head_input.index_select(2, ids)
                        feature_delta = (owner.live_features - owner.fixed_features).index_select(2, ids)
                        end = int(observer.structure_analyzer.feature_dim)
                        start = end - feature_delta.shape[1]
                        if start < 0 or end > fixed.shape[1]:
                            raise ValueError('Structure feature residual dimension mismatch')
                        gate, _ = observer._point_transformer_fusion_gate(fixed)
                        live = torch.cat((fixed[:, :start], fixed[:, start:end] + gate * feature_delta,
                                          fixed[:, end:]), 1)
                        raw_live = actuator.prune_location_head(live).flatten()
                        with torch.no_grad():
                            raw_fixed = actuator.prune_location_head(fixed).flatten()
                        scale = max(float(getattr(observer.args, 'repair_drop_where_logit_scale', 6.)), 1e-6)
                        # Use a same-shape frozen reference to avoid chunk/kernel roundoff at zero adaptation.
                        delta = scale * (torch.tanh(raw_live / scale) - torch.tanh(raw_fixed / scale))
                        if not isinstance(result,tuple) or len(result)!=3:
                            raise RuntimeError('Prune feature adaptation requires the original raw-score contract')
                        baseline=result[1]['Prune'].detach()
                        owner.candidate_delta = normalized_prune_delta(actuator,baseline,delta)
            return result

        actuator.__dict__['_gather_candidate_head_scores'] = types.MethodType(scores, actuator)

    def actor_features(self, fixed):
        if self.candidate_delta is None:
            return fixed.detach()
        delta = self.candidate_delta
        if len(delta) != len(fixed):
            raise ValueError('Feature residual and conditional Prune pool disagree')
        # Preserve the inherited standardized point-head score and all other slots.
        value = fixed.detach().clone()
        value[:, 0] = value[:, 0] + delta
        return value
