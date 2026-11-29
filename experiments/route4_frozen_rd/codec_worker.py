"""Resident immutable native codec. Request/response IO belongs to this experiment."""
import contextlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from utils.bdrate.io import read_vertices, write_geometry, save_json, sha256
    from utils.bdrate.learned_worker import sparsepcgc
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    config = json.loads(Path(sys.argv[1]).read_text())
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with open(config['bootstrap_log'], 'x') as log, contextlib.redirect_stdout(log):
        source = ROOT.parent / 'compress/octree/SparsePCGC/encoder_multiple.py'
        spec = importlib.util.spec_from_file_location('frozen_rd_native', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        settings = config['settings']
        encoder = module.SparsePCGCEncoder(SimpleNamespace(device=settings['codec_device'], mode='dense_lossy',
            ckptdir=Path(settings['sp_checkpoint']), ckptdir_ae=Path(settings['sp_ae_checkpoint']),
            ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        for model in (encoder.coder.basic_coder.model, encoder.coder.model_AE, encoder.coder.model_SR):
            model.eval()
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        task = json.loads(line)
        if task['command'] == 'stop':
            break
        try:
            folder = Path(task['folder'])
            folder.mkdir(parents=True, exist_ok=False)
            save_json(folder/'request.json',task)
            started = time.perf_counter()
            with (folder / 'native.stdout.txt').open('x') as log, contextlib.redirect_stdout(log):
                if task['command'] == 'decode':
                    xyz = decode_saved(encoder, Path(task['main']), Path(task['side']))
                    output = folder / 'decoded.ply'
                    write_geometry(output, xyz)
                    result = dict(decoded_path=str(output), decoded_points=len(xyz),
                                  decoder_inputs='codec weights + two bitstreams only; no GT/Plan')
                else:
                    timings = dict(encode=0., decode=0.)
                    basic = encoder.coder.basic_coder
                    patched = []
                    for owner, name, kind in ((basic, 'encode', 'encode'), (basic, 'decode', 'decode'),
                            (encoder.coder, 'downscale', 'encode'), (encoder.coder, 'upscale', 'decode')):
                        function = getattr(owner, name)
                        def timed(*args, _fn=function, _kind=kind, **kwargs):
                            start = time.perf_counter()
                            value = _fn(*args, **kwargs)
                            torch.cuda.synchronize()
                            timings[_kind] += time.perf_counter() - start
                            return value
                        patched.append((owner, name, function))
                        setattr(owner, name, timed)
                    try:
                        result = sparsepcgc(dict(source=task['source'], folder=str(folder),
                            point=dict(scale_ae=0, scale_sr=2, voxel_size=1.), settings=settings), encoder=encoder)
                        side = folder / 'geometry.side.bin'
                        raw = side.read_bytes()
                        fmt = '<8sBId3dIQ'
                        size = struct.calcsize(fmt)
                        header = list(struct.unpack(fmt, raw[:size]))
                        v = float(task['voxel_size'])
                        origin = np.asarray(task['origin'], dtype=float)
                        header[3] = v
                        header[4:7] = (np.asarray(header[4:7]) + origin / v).tolist()
                        final_side = folder / 'geometry.final_side.bin'
                        with final_side.open('xb') as handle:
                            handle.write(struct.pack(fmt, *header) + raw[size:])
                        # The final decoder independently re-reads the serialized scale/origin.
                        xyz = decode_saved(encoder, folder / 'occupancy.bin', final_side)
                        output = folder / 'decoded_physical.ply'
                        write_geometry(output, xyz)
                        result.update(decoded_path=str(output), decoded_points=len(xyz),
                            streams=[str(folder / 'occupancy.bin'), str(final_side)],
                            bits=8*((folder / 'occupancy.bin').stat().st_size+final_side.stat().st_size),
                            origin_bits_already_in_wrapper=192, additional_origin_bits=0,
                            output_voxel_size=v, serialized_origin=list(origin),
                            encode_seconds=timings['encode'], decode_seconds=timings['decode'],
                            decode_count=2, encode_count=1,
                            note='Second decode verifies the final serialized transform; decoder needs no GT/Plan')
                    finally:
                        for owner, name, function in patched:
                            setattr(owner, name, function)
            result.update(seconds=time.perf_counter()-started, decoded_sha256=sha256(result['decoded_path']))
            save_json(folder / 'result.json', result)
            print(json.dumps(dict(ok=True, result=result)), flush=True)
        except Exception:
            print(json.dumps(dict(ok=False, error=traceback.format_exc())), flush=True)


if __name__ == '__main__':
    main()
