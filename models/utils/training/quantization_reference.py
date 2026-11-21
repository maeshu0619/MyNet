"""GT-only no-edit reference for an unchanged measured training objective.

Changing the policy baseline does not change C, G, RD or their forward sum.
In particular, no-edit quantization distortion must not inject a large
action-independent offset into every score-function sample or condition priority.
"""
from collections import OrderedDict
import hashlib
import numpy as np


def prepare_reference(args, loss, raw, grid, baseline, training):
    from models.utils.loss.exact_geometry_reference import GeometryReferenceCache
    from .training_rd_curves import TrainingRDCurves
    if not np.array_equal(raw,np.trunc(raw)):
        raise ValueError('Recovered grid policy currently requires integer physical GT coordinates')
    state=getattr(loss,'_conditional_quantization_reference',None)
    if state is None:
        state=dict(geometry=OrderedDict(),references=GeometryReferenceCache(max_bytes=128*1024**2,max_entries=2),
                   bank=TrainingRDCurves(args.conditional_rd_curve_root))
        loss._conditional_quantization_reference=state
    identity=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
    key=(identity,float(args.sparsepcgc_voxel_size))
    if key not in state['geometry']:
        if float(args.sparsepcgc_voxel_size)==1.:
            g=0.
        else:
            reference=state['references'].get(identity,lambda:raw)
            g=float(reference.measure(grid*float(args.sparsepcgc_voxel_size),workers=2)['chamfer'])
        state['geometry'][key]=g
        while len(state['geometry'])>2048:state['geometry'].popitem(last=False)
    state['geometry'].move_to_end(key);g=state['geometry'][key]
    if training:state['bank'].observe_training(args,baseline)
    rd=state['bank'].evaluate(args,dict(baseline,file_size=float(baseline['bit'])))
    r=float(np.mean(list(rd['values'].values()))) if rd['available'] else 0.
    cost=float(args.cp_lambda_geom)*max(g-float(getattr(args,'cp_tau_geom',0.)),0.)+float(args.conditional_rd_aux_weight)*r
    args._conditional_known_reference=dict(cost=cost,geometry=g,rd_loss=r,rd_available=rd['available'],
        source='GT quantization geometry and measured GT codec RD; independent of sampled Plan')
    return args._conditional_known_reference
