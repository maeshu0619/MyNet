"""Read-only native load/downscale tracing for existing AE=0 RD measurements.

No encode, training, checkpoint save or codec source edits. Side-record stage
counts are cross-checked against the actual native downscaler.
"""
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def compare_sets(before, after):
    import numpy as np
    # Both tensors contain exact integers. Packing avoids large Python sets.
    origin = np.minimum(before.min(0), after.min(0))
    span = int(np.maximum(before.max(0), after.max(0)).max()-origin.min())+1
    if span**3 >= 2**63:
        raise ValueError('Coordinate range exceeds lossless packed-key bounds')
    def packed(coords):
        shifted = coords-origin
        return np.unique((shifted[:,0]*span+shifted[:,1])*span+shifted[:,2])
    left, right = packed(before), packed(after)
    removed = int(np.setdiff1d(left, right, assume_unique=True).size)
    added = int(np.setdiff1d(right, left, assume_unique=True).size)
    return dict(before=len(left), after=len(right), removed=removed, added=added,
                symmetric_difference=removed+added, identical=bool(removed+added==0))


def side_counts(row):
    import numpy as np
    side = next(Path(s['path']) for s in row['streams'] if Path(s['path']).name=='geometry.side.bin')
    raw = side.read_bytes()
    fmt = '<8sBId3dIQ'
    length = struct.calcsize(fmt)
    magic, ae, sr, voxel, rx, ry, rz, count, ae_bytes = struct.unpack(fmt, raw[:length])
    if magic != b'MYSP0001' or ae != 0 or ae_bytes != 0:
        raise ValueError('Only actual AE=0 side records supported')
    counts = np.frombuffer(raw[length:length+8*count], dtype='<u8').tolist()
    return counts, [rx,ry,rz], sr, voxel


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    config, rows = request['config'], request['rows']
    native = ROOT.parent/'compress/octree/SparsePCGC'
    spec = importlib.util.spec_from_file_location('rd_boundary_native_encoder',native/'encoder_multiple.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.SparsePCGCEncoder(SimpleNamespace(
        device=config['codec_device'],mode='dense_lossy',
        ckptdir=Path(config['sp_checkpoint']),ckptdir_sr=Path(config['sp_sr_checkpoint']),
        ckptdir_ae=Path(config['sp_ae_checkpoint'])))
    torch = encoder.torch
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_SR,encoder.coder.model_AE):
        model.eval()
    output = []
    keys = sorted({(row['cloud'],row['rate_index']) for row in rows})
    for cloud, index in keys:
        pair = {row['series']:row for row in rows if row['cloud']==cloud and row['rate_index']==index}
        observed = {}
        for series, row in pair.items():
            point = row['parameters']
            if point['scale_ae'] != 0:
                raise ValueError('Only AE=0 tracing is supported')
            source = str(Path(row['decoded_path']).parent/'geometry_input.ply')
            with torch.inference_mode():
                x = encoder.coder.basic_coder.load_data(source, voxel_size=point['voxel_size'],posQuantscale=1)
                input_coords = x.C[:,1:].detach().cpu().long().numpy().copy()
                low, ae_bytes, counts = encoder.coder.downscale(x,scale_AE=0,scale_SR=int(point['scale_sr']))
                low_coords = low.C[:,1:].detach().cpu().long().numpy().copy()
            expected, offset, sr, voxel = side_counts(row)
            if sr != point['scale_sr'] or voxel != point['voxel_size']:
                raise ValueError('Serialized AE/SR/voxel_size differs from RD record')
            if list(counts)!=expected or any(offset):
                raise ValueError('Native stage counts or coordinate origin differ from recorded experiment')
            # Verify the simple parent-cell explanation against native pooling.
            derived = torch.from_numpy(input_coords).div(2**sr,rounding_mode='floor').numpy()
            if not compare_sets(derived,low_coords)['identical']:
                raise ValueError('Native downscale does not match this parent-cell formula')
            observed[series] = dict(input=input_coords,low=low_coords,counts=list(counts))
            del x, low
        a,b = observed['Baseline'],observed['MINE']
        record = dict(cloud=cloud,rate_index=index,parameters=pair['Baseline']['parameters'],
                      codec_input=compare_sets(a['input'],b['input']),
                      coded_occupancy=compare_sets(a['low'],b['low']),
                      baseline_stage_counts=a['counts'],mine_stage_counts=b['counts'],
                      native_counts_match_serialized_side=True,native_parent_formula_verified=True)
        output.append(record)
        print(json.dumps(record),flush=True)
    with Path(request['output']).open('x') as stream:
        json.dump(output,stream,indent=2)


if __name__=='__main__':
    main()
