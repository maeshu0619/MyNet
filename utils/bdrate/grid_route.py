"""Route 4: run a frozen route-1 policy AFTER quantization, once per RD point.

Only the coordinate adapter is new. The existing isolated test.py worker still
loads/strictly audits the checkpoint and executes the original route-1 policy.
No validation/test outcome, replay or saved best Plan selects a checkpoint here.
"""
import copy
from pathlib import Path
import numpy as np


def validate_voxel_size(value):
    value=float(value)
    if not np.isfinite(value) or value<=0:
        raise ValueError('Route 4 voxel size must be finite and positive')
    return value


def checkpoint_stem(name):
    name=str(name).strip()
    if name.endswith('.pth'):name=name[:-4]
    if not name or name in ('.','..') or '/' in name or '\\' in name:
        raise ValueError('Model name must be a checkpoint filename stem; use --checkpoint for an explicit path')
    return name


def integer_rows(points):
    points=np.asarray(points,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Route 4 requires a nonempty finite [N,3] cloud')
    if not np.array_equal(points,np.rint(points)):
        raise ValueError('Route 4 requires integer Original GT / hard integer Network output; no silent extra quantization is allowed')
    if (points<0).any() or (points>np.iinfo(np.int32).max).any():
        raise ValueError('Route 4 currently supports nonnegative int32 coordinates')
    return points


def quantize_original(points,voxel_size):
    """Match Native round(int32 Original GT / v), including NumPy tie-to-even."""
    points=integer_rows(points)
    grid=np.rint(points/validate_voxel_size(voxel_size))
    # Keep first-seen order: v=1 must not gratuitously permute the legacy
    # point-based Encoder input. Native codec input is independently sorted.
    _,indices=np.unique(grid,axis=0,return_index=True)
    return integer_rows(grid[np.sort(indices)])


def physical_output(grid,voxel_size):
    return integer_rows(grid)*validate_voxel_size(voxel_size)


def codec_grid(points,voxel_size):
    """GT is integer; MINE is already on the v-grid. Do not truncate MINE."""
    points=np.asarray(points,dtype=np.float64);v=validate_voxel_size(voxel_size)
    if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid Route 4 codec input')
    q=np.rint(points/v)
    if not np.array_equal(points,np.rint(points)) and not np.allclose(points,q*v,rtol=0,atol=1e-6):
        raise ValueError('Fractional Route 4 MINE is not on the declared codec grid')
    return integer_rows(np.unique(q,axis=0))


def without_switches(tokens,names):
    """Remove owned scalar/list switches, supporting both --x v and --x=v."""
    result=[];i=0
    while i<len(tokens):
        token=tokens[i];i+=1
        if token.split('=',1)[0] not in names:
            result.append(token);continue
        if '=' not in token:
            while i<len(tokens) and not tokens[i].startswith('--'):i+=1
    return result


def network_output(args,gt,folder,checkpoint,point,run_base):
    if point is None:raise ValueError('Route 4 requires separate inference for each RD point')
    from .io import read_vertices,write_geometry,save_json,sha256
    from .rd_settings import sparsepcgc_network_switches
    folder=Path(folder);folder.mkdir()
    v=validate_voxel_size(point.get('voxel_size',1.))
    raw,_=read_vertices(gt);grid=quantize_original(raw,v)
    source=folder/'quantized_gt.ply'
    identity_quantization=np.array_equal(raw,grid)
    if identity_quantization:
        # Legacy candidate reservoirs seed from the PLY BYTE hash. Preserve
        # attributes/header as well as XYZ when quantization is the identity.
        source.symlink_to(Path(gt).resolve())
    else:
        write_geometry(source,grid)
    child=copy.copy(args);child.grid_route4=False;child.conditioned_network=False
    owned={'--test_route','--test-route','--sparsepcgc_voxel_size','--test_force_single_plan_student',
        '--sparsepcgc_scale_ae','--sparsepcgc_scale_sr','--sparsepcgc_scale_m',
        '--sparsepcgc_native_bit_depth','--sparsepcgc_dense_scale_ae_list','--sparsepcgc_dense_scale_sr_list'}
    child.network_extra_args=without_switches(args.network_extra_args,owned)
    child.network_extra_args+=['--test_route','1','--test_force_single_plan_student','false','--sparsepcgc_voxel_size','1']
    child.network_extra_args+=sparsepcgc_network_switches(int(point['scale_ae']),int(point['scale_sr']),args.sp_native_bit_depth)
    before=sha256(checkpoint)
    produced=run_base(child,source,folder/'network',checkpoint,point=None)
    edited,_=read_vertices(produced)
    mine=folder/'mine_physical.ply';write_geometry(mine,physical_output(edited,v))
    if sha256(checkpoint)!=before:raise RuntimeError('Route 4 checkpoint changed during inference')
    save_json(folder/'route4_provenance.json',dict(route=4,base_network_route=1,
        checkpoint=str(checkpoint),checkpoint_name=Path(checkpoint).stem,checkpoint_sha256=before,
        original_gt=str(gt),original_sha256=sha256(gt),original_points=len(raw),grid_points=len(grid),
        edited_grid_points=len(edited),voxel_size=v,network_voxel_size=1.,codec_input_voxel_size=1.,
        grid_input=str(source),grid_input_sha256=sha256(source),network_output=str(produced),
        output=str(mine),output_sha256=sha256(mine),operation_ratio_denominator='current quantized unique voxel count',
        physical_grid_unit=v,per_rd_point_inference=True,training=False,checkpoint_selection='explicit user choice; no test/oracle selection',
        identity_quantization_preserved_original_ply=identity_quantization,
        note='Original GT is the metric reference; all output scaling must be serialized by the codec wrapper'))
    return mine
