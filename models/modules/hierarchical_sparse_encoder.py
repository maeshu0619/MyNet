"""Route 5 Phase1: shared sparse hierarchy encoder, without an editing policy.

    integer COO -> exact dyadic occupancy -> shared feature projection
                -> child-to-parent mean -> sparse-neighbor/parent fusion
                -> aligned X0..X_L embeddings and per-batch summaries

No rate surrogate, BCE, Critic, Gate, discrete edit, or Actual codec lives here.
"""
from dataclasses import dataclass

import torch
from torch import nn

from ..utils.pointcloud.hierarchical_occupancy import (
    build_hierarchy, mean_pool, native_features, compare_hierarchies, integer_coordinates,
)


STRUCTURE_FEATURE_GROUPS = (
    ('child_mask_bits', 8), ('sibling_mask_bits', 8), ('neighbor_occupancy', 26),
    ('child_slot_xyz', 3), ('log_N0_N1_N2', 3), ('hierarchy_level', 1),
    ('entropy_input_or_above', 1), ('native_node_and_full_child_context', 8),
)
STRUCTURE_DIM = sum(n for _, n in STRUCTURE_FEATURE_GROUPS)


class _SparseNeighborMean(torch.autograd.Function):
    """Exact linear gather/mean with one sparse-scatter gradient allocation.

    A naive chunked gather creates a full [N,D] gradient per chunk during
    backward. This analytic derivative keeps the same forward reduction and
    avoids that O(N * number_of_chunks) allocation/accumulation traffic.
    """
    @staticmethod
    def forward(ctx,features,index):
        valid=index>=0;degree=valid.sum(1).clamp_min(1)
        out=features.new_empty(features.shape)
        for start in range(0,len(index),4096):
            i=index[start:start+4096];mask=valid[start:start+4096]
            out[start:start+4096]=(features[i.clamp_min(0)]*mask[:,:,None]).sum(1)/degree[start:start+4096,None]
        ctx.save_for_backward(index,degree)
        return out

    @staticmethod
    def backward(ctx,grad_output):
        index,degree=ctx.saved_tensors
        result=torch.zeros_like(grad_output);scaled=grad_output/degree[:,None]
        for start in range(0,len(index),4096):
            rows=index[start:start+4096];valid=rows>=0
            contributions=scaled[start:start+4096,None,:].expand(-1,rows.shape[1],-1)[valid]
            result.index_add_(0,rows[valid],contributions)
        return result,None


@dataclass
class HierarchicalEncoding:
    hierarchy: object
    level_features: tuple          # One [N_l,D] tensor per canonical COO level.
    input_features: torch.Tensor   # [N_input,D], original order, duplicates mapped.
    global_features: torch.Tensor  # [B,L,D], B follows hierarchy.batch_ids.


@dataclass
class FrozenEncoderObservation:
    hierarchy: object
    native: tuple  # Fixed GT observations only; never learned embeddings.


class HierarchicalSparseEncoder(nn.Module):
    """One shared stem, one upward block, one fusion block; default width32.

    Optional scalar/channel input features are mean-pooled for duplicate
    coordinates. Occupancy-only use defaults to ones. Coordinates must already
    be on the codec integer grid; no hidden origin change or quantization.
    """
    phase = 1
    supports_editing = False
    allowed_operations = ('Add', 'Prune')  # Phase2 contract, not enabled actions.
    compression_condition = (1.0, 0, 2)

    def __init__(self, width=32, max_level=4, input_feature_dim=1):
        super().__init__()
        if width < 4 or not 2 <= max_level <= 16 or input_feature_dim < 1:
            raise ValueError('width>=4, max_level=2..16, input_feature_dim>=1 required')
        self.width = width; self.max_level = max_level; self.input_feature_dim = input_feature_dim
        def block(n):
            return nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.LayerNorm(width))
        self.stem = block(STRUCTURE_DIM+input_feature_dim)
        self.upward = block(2*width)
        self.fusion = block(3*width)

    def prepare_hierarchy(self, coordinates):
        """Reusable GT topology only; no trainable embeddings or retained graph."""
        return build_hierarchy(coordinates.to(self.stem[0].weight.device), self.max_level)

    def prepare_observation(self, coordinates, context=None):
        graph=self.prepare_hierarchy(coordinates)
        native=tuple(native_features(graph,context,self.stem[0].weight.dtype))
        if any(t.requires_grad for t in native):raise ValueError('Only frozen native observations can be reused')
        return FrozenEncoderObservation(graph,native)

    def forward(self, coordinates, input_features=None, native_context=None, hierarchy=None, observation=None):
        # Accept MinkowskiEngine-like .C/.F without importing/installing ME.
        if hasattr(coordinates, 'C') and hasattr(coordinates, 'F'):
            if input_features is not None:
                raise ValueError('Supply either SparseTensor.F or explicit features, not both')
            if hasattr(coordinates, 'tensor_stride') and tuple(coordinates.tensor_stride) != (1, 1, 1):
                raise ValueError('Supply unit-stride X0; pooled SparseTensor coordinates need an explicit grid conversion')
            input_features = coordinates.F; coordinates = coordinates.C
        device = self.stem[0].weight.device; dtype = self.stem[0].weight.dtype
        coordinates = coordinates.to(device=device)
        if observation is not None:
            if hierarchy is not None or native_context is not None:raise ValueError('Supply one prepared observation or raw inputs')
            hierarchy=observation.hierarchy
        occupancy_only=input_features is None
        if occupancy_only:
            input_features = torch.ones((len(coordinates), self.input_feature_dim), device=device, dtype=dtype)
        if input_features.shape != (len(coordinates), self.input_feature_dim):
            raise ValueError('Feature rows/channels must match original coordinate rows and input_feature_dim')
        input_features = input_features.to(device=device, dtype=dtype)
        if not torch.isfinite(input_features).all():
            raise ValueError('Input features must be finite')
        if hierarchy is None:
            hierarchy = build_hierarchy(coordinates, self.max_level)
        elif (len(hierarchy.levels) != self.max_level+1
                or hierarchy.levels[0].coordinates.device != device
                or len(hierarchy.input_inverse) != len(coordinates)
                or not torch.equal(hierarchy.levels[0].coordinates[hierarchy.input_inverse], integer_coordinates(coordinates))):
            raise ValueError('Prepared hierarchy must match this exact input/order/device/depth')
        if any(x.neighbor_index.shape!=(len(x.coordinates),26)for x in hierarchy.levels):
            raise ValueError('Encoder requires full neighborhood topology')
        native = observation.native if observation is not None else native_features(hierarchy, native_context, dtype)
        features = input_features if hierarchy.input_is_canonical else mean_pool(input_features, hierarchy.input_inverse, len(hierarchy.levels[0].coordinates))
        hidden = []; bits = torch.arange(8, device=device)
        for l, level in enumerate(hierarchy.levels):
            child = ((level.child_mask[:, None] >> bits) & 1).to(dtype)
            if level.parent_index is None:
                siblings = torch.zeros_like(child)
            else:
                mask = hierarchy.levels[l+1].child_mask[level.parent_index]
                siblings = ((mask[:, None] >> bits) & 1).to(dtype)
            bi = torch.searchsorted(hierarchy.batch_ids, level.coordinates[:, 0].contiguous())
            raw = torch.cat((child, siblings, (level.neighbor_index >= 0).to(dtype),
                level.coordinates[:, 1:].remainder(2).to(dtype),
                torch.log1p(hierarchy.counts[bi, :3].to(dtype))/16.,
                features.new_full((len(features), 1), l/self.max_level),
                features.new_full((len(features), 1), float(l >= 2)), native[l], features), 1)
            hidden.append(self.stem(raw))
            if level.parent_index is not None:
                features = features.new_ones((len(hierarchy.levels[l+1].coordinates),self.input_feature_dim))if occupancy_only else mean_pool(features, level.parent_index, len(hierarchy.levels[l+1].coordinates))
        # Bottom-up aggregation exposes each ancestor to its occupied children.
        for l in range(1, len(hidden)):
            pooled = mean_pool(hidden[l-1], hierarchy.levels[l-1].parent_index, len(hidden[l]))
            hidden[l] = hidden[l]+self.upward(torch.cat((hidden[l], pooled), 1))
        encoded = []; summaries = []
        # Top-down propagation plus 26-neighbor sparse mean, shared weights.
        for l in range(len(hidden)-1, -1, -1):
            level = hierarchy.levels[l]; ni = level.neighbor_index; valid = ni >= 0
            # Same per-row 26-neighbor reduction, bounded temporary allocation.
            neighbor=_SparseNeighborMean.apply(hidden[l],ni)
            parent = torch.zeros_like(hidden[l]) if not encoded else encoded[-1][level.parent_index]
            out = hidden[l]+self.fusion(torch.cat((hidden[l], neighbor, parent), 1))
            encoded.append(out)
            bi = torch.searchsorted(hierarchy.batch_ids, level.coordinates[:, 0].contiguous())
            summaries.append(mean_pool(out, bi, len(hierarchy.batch_ids)))
        encoded = tuple(reversed(encoded))
        return HierarchicalEncoding(hierarchy, encoded, encoded[0]if hierarchy.input_is_canonical else encoded[0][hierarchy.input_inverse],
                                    torch.stack(list(reversed(summaries)), 1))

    def plan_structure_difference(self, before_coordinates, after_coordinates):
        """Recompute whole edited hierarchy; never reuse before-edit CDF as gain."""
        return compare_hierarchies(build_hierarchy(before_coordinates, self.max_level),
                                   build_hierarchy(after_coordinates, self.max_level))
