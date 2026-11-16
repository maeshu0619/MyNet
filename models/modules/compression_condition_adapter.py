"""Trainable conditioning; native GT context is an observation, not an oracle.

Coordinates remain in original units for editing and the actual codec. Global
scaling X/v is used ONLY for context lookup; native voxelization runs once.
"""
from collections import OrderedDict
import json
import math

import numpy as np
import torch
from torch import nn


class CompressionConditionAdapter(nn.Module):
    # condition3 + p/known/occupancy/NLL4 + SLNE32 + active1 + rate-context4
    def __init__(self, output_channels):
        super().__init__()
        self.projection = nn.Sequential(nn.Conv1d(44, 48, 1), nn.SiLU(),
                                        nn.Conv1d(48, output_channels, 1), nn.Tanh())
        self._observations = OrderedDict()

    @staticmethod
    def global_scale(points, voxel_size):
        return points / float(voxel_size)

    @staticmethod
    def inverse_scale(points, voxel_size):
        return points * float(voxel_size)

    def forward(self, features, points, args):
        from models.utils.training.compression_conditions import condition_features
        path = str(getattr(args, '_autonomous_native_context_path', ''))
        if not path:
            raise RuntimeError('Condition adapter requires real GT native context')
        if path not in self._observations:
            with np.load(path, allow_pickle=False) as data:
                self._observations[path] = {k: data[k].copy() for k in data.files}
            while len(self._observations) > 2:
                self._observations.popitem(last=False)
        data = self._observations[path]
        self._observations.move_to_end(path)
        # Sparse coordinate lookup has no gradient. Projection and every
        # downstream Where/Amount/Actor head retain their normal graph.
        xyz = self.global_scale(points.detach(), args.sparsepcgc_voxel_size)
        scale = 2**(int(args.sparsepcgc_scale_ae)+int(args.sparsepcgc_scale_sr))
        query = torch.floor(xyz/scale).transpose(1, 2).long().cpu().numpy()
        coords = data['coords'].astype(np.int64)
        low = np.minimum(coords.min(0), query.reshape(-1,3).min(0))
        span = np.maximum(coords.max(0), query.reshape(-1,3).max(0))-low+1
        if math.prod(map(int, span)) >= 2**63:
            raise ValueError('Native context coordinate range exceeds int64 packing')
        def keys(rows):
            r = rows-low
            return (r[...,0]*span[1]+r[...,1])*span[2]+r[...,2]
        k = keys(coords); order = np.argsort(k); q = keys(query)
        pos = np.searchsorted(k[order], q); bounded = pos.clip(0, len(k)-1)
        known = (pos < len(k)) & (k[order][bounded] == q)
        ids = order[bounded]
        p = np.where(known, data['probability'][ids], .5)
        occ = np.where(known, data['occupied'][ids], 0)
        nll = -np.log2(np.where(occ, p, 1-p)) / 16.
        local = np.stack((p, known.astype(float), occ, nll), axis=1)
        local = torch.as_tensor(local, device=features.device, dtype=features.dtype)
        condition = condition_features(args, features).view(1,3,1).expand(features.shape[0],-1,features.shape[-1])
        if int(args.sparsepcgc_scale_ae):
            from scipy.spatial import cKDTree
            # Native SLNE latent has its own coordinates at stride four;
            # preceding SR stages changed the coordinate units by 2**SR.
            latent_coords = data['slne_coords']*2**int(args.sparsepcgc_scale_sr)
            ids = cKDTree(latent_coords).query(xyz.transpose(1,2).cpu().numpy(), workers=2)[1]
            latent = np.tanh(data['slne_features'][ids]/10.).transpose(0,2,1)
            slne = torch.as_tensor(latent, device=features.device, dtype=features.dtype)
        else:
            slne = features.new_zeros((features.shape[0],32,features.shape[-1]))
        active = features.new_full((features.shape[0],1,features.shape[-1]), float(args.sparsepcgc_scale_ae))
        stages = json.loads(str(data['sopa_stages'].reshape(())))
        symbols = max(sum(s['symbols'] for s in stages),1)
        occupancy_nll = sum(s['integer_cdf_nll_bits'] for s in stages)/symbols
        count = max(int(data['context_input_points']),1)
        costs = features.new_tensor([float(data['sopa_main_bits'])/count,
            float(data['slne_actual_bits'])/count,float(data.get('slne_nll_bits',0.))/count,
            occupancy_nll]).view(1,4,1).expand(features.shape[0],-1,features.shape[-1])
        observed = torch.cat((condition, local, slne, active, costs), dim=1)
        return features + self.projection(observed)
