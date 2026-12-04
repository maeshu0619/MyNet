"""GT/Plan/前処理Networkなしで保存streamだけを独立復号する。Native環境で実行。"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--result',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    import torch
    from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
    from utils.bdrate.route5_actual import default_settings
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    torch.set_num_threads(8);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    settings=default_settings('cpu')
    spec=importlib.util.spec_from_file_location('independent_route6_decoder',ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    encoder=module.SparsePCGCEncoder(SimpleNamespace(device='cpu',mode='dense_lossy',
        ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
    for model in [encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR]:model.eval()
    record=json.loads(a.result.read_text());streams=list(map(Path,record['streams']))
    started=time.perf_counter();coords=decode_saved(encoder,*streams);seconds=time.perf_counter()-started
    # 照合用座標は復号完了後に読む。Decoderへの入力ではない。
    reference=read_vertices(record['decoded_path'])[0]
    def ordered(x):return x[np.lexsort(x.T[::-1])]
    matched=np.array_equal(ordered(coords),ordered(reference))
    write_geometry(a.output/'decoded.ply',coords)
    save_json(a.output/'checks.json',dict(coordinate_set_exact=bool(matched),seconds=seconds,
        total_bits=sum(f.stat().st_size*8 for f in streams),stream_sha256={str(f):sha256(f)for f in streams},
        decoder_inputs='physical streams + Native weights only; no GT/Plan/42.pth/Route6 model',
        comparison_reference_read_only_after_decoding=True))
    if not matched:raise RuntimeError('独立Decoderの座標集合が一致しない')


if __name__=='__main__':main()
