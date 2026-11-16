"""Trainable conditioning; native GT context is an observation, not an oracle.

Coordinates remain in original units for editing and the actual codec. Global
scaling X/v is used ONLY for context lookup; native voxelization runs once.
"""
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path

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
        self._context_hashes = OrderedDict()
        self._correspondences = None
        self._disk_correspondences = None

    def _context_identity(self,path):
        stat=Path(path).stat()
        identity=(path,stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
        if identity not in self._context_hashes:
            digest=hashlib.sha256()
            with open(path,'rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            self._context_hashes[identity]=digest.hexdigest()
            while len(self._context_hashes)>128:self._context_hashes.popitem(last=False)
        return identity,self._context_hashes[identity]

    def _arrays(self,path,identity,names):
        if identity not in self._observations:
            self._observations[identity]={}
            while len(self._observations)>2:self._observations.popitem(last=False)
        data=self._observations[identity]
        missing=[name for name in names if name not in data]
        if missing:
            # Diagnostic per-stage arrays are not needed by this projection.
            # Load selected fields rather than decompressing the whole trace.
            with np.load(path,allow_pickle=False) as source:
                for name in missing:data[name]=source[name].copy()
        self._observations.move_to_end(identity)
        return data

    def _caches(self,args):
        if self._correspondences is None:
            from models.utils.cache.lossless_tensor_ram import LosslessTensorRAM
            from models.utils.cache.frozen_student_feature_cache import FrozenStudentFeatureCache
            self._correspondences=LosslessTensorRAM(128*1024**2,600)
            root=str(getattr(args,'structure_fixed_disk_cache_dir','')).strip()
            if root:
                self._disk_correspondences=FrozenStudentFeatureCache(
                    str(Path(root)/'condition_correspondences_v1'),compressed=True)
        return self._correspondences,self._disk_correspondences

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
        # Sparse coordinate lookup has no gradient. Projection and every
        # downstream Where/Amount/Actor head retain their normal graph.
        xyz = self.global_scale(points.detach(), args.sparsepcgc_voxel_size)
        xyz_host=xyz.transpose(1,2).cpu().numpy()
        identity,context_sha=self._context_identity(path)
        fingerprint=dict(schema='condition_correspondences_v1',context_sha256=context_sha,
            xyz_shape=list(xyz_host.shape),xyz_dtype=str(xyz_host.dtype),
            xyz_sha256=hashlib.sha256(np.ascontiguousarray(xyz_host).view(np.uint8)).hexdigest(),
            feature_dtype=str(features.dtype),ae=int(args.sparsepcgc_scale_ae),sr=int(args.sparsepcgc_scale_sr),
            voxel_size=float(args.sparsepcgc_voxel_size))
        key=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
        fingerprint['fingerprint_sha256']=key
        ram,disk=self._caches(args)
        fixed=ram.get(key)
        if fixed is None and disk is not None:
            try:fixed=disk.load(fingerprint)
            except FileNotFoundError:pass
            if fixed is not None:ram.put(key,fixed)
        self.last_correspondence_cache_hit=fixed is not None
        if fixed is None:
            fixed=self._prepare_correspondences(features,xyz,xyz_host,args,path,identity)
            ram.put(key,fixed)
            if disk is not None:disk.write(fingerprint,fixed)
        local=fixed['local'].to(device=features.device,dtype=features.dtype)
        condition = condition_features(args, features).view(1,3,1).expand(features.shape[0],-1,features.shape[-1])
        if int(args.sparsepcgc_scale_ae):
            data=self._arrays(path,identity,('slne_features',))
            ids=fixed['slne_ids'].numpy()
            # Many input voxels reference the same latent. Apply the same
            # elementwise float32 transform once per latent, then gather it.
            if 'slne_transformed' not in data:
                data['slne_transformed']=np.tanh(data['slne_features']/10.)
            latent=data['slne_transformed'][ids].transpose(0,2,1)
            slne=torch.as_tensor(latent,device=features.device,dtype=features.dtype)
        else:
            slne=features.new_zeros((features.shape[0],32,features.shape[-1]))
        active=features.new_full((features.shape[0],1,features.shape[-1]),float(args.sparsepcgc_scale_ae))
        costs=fixed['costs'].to(device=features.device,dtype=features.dtype).view(1,4,1).expand(features.shape[0],-1,features.shape[-1])
        observed=torch.cat((condition,local,slne,active,costs),dim=1)
        # Only immutable observations/correspondences are cached. Projection
        # is recomputed on EVERY forward, retaining all parameter gradients.
        return features+self.projection(observed)

    def _prepare_correspondences(self,features,xyz,xyz_host,args,path,identity):
        data=self._arrays(path,identity,('coords','probability','occupied','sopa_stages',
            'context_input_points','sopa_main_bits','slne_actual_bits'))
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
        slne_ids=torch.empty(0,dtype=torch.long)
        if int(args.sparsepcgc_scale_ae):
            from scipy.spatial import cKDTree
            data=self._arrays(path,identity,('slne_coords','slne_nll_bits'))
            # Native SLNE latent has its own coordinates at stride four;
            # preceding SR stages changed the coordinate units by 2**SR.
            latent_coords = data['slne_coords']*2**int(args.sparsepcgc_scale_sr)
            ids = cKDTree(latent_coords).query(xyz_host, workers=2)[1]
            slne_ids=torch.from_numpy(ids.copy())
        stages = json.loads(str(data['sopa_stages'].reshape(())))
        symbols = max(sum(s['symbols'] for s in stages),1)
        occupancy_nll = sum(s['integer_cdf_nll_bits'] for s in stages)/symbols
        count = max(int(data['context_input_points']),1)
        costs = features.new_tensor([float(data['sopa_main_bits'])/count,
            float(data['slne_actual_bits'])/count,float(data.get('slne_nll_bits',0.))/count,
            occupancy_nll])
        return dict(local=local.detach().cpu(),slne_ids=slne_ids,costs=costs.detach().cpu())
