"""Route6専用resident worker。圧縮器は既存の物理stream実装を利用する。"""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class Codec:
    def __init__(self, folder, python, device='cpu', reuse=()):
        from utils.bdrate.route5_actual import default_settings
        from utils.bdrate.io import save_json
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=False)
        config = dict(settings=default_settings(device), bootstrap=str(self.folder/'bootstrap.txt'))
        from utils.bdrate.io import sha256
        self.weights = {k:sha256(v)for k,v in config['settings'].items()if k.endswith('checkpoint')}
        self.device=device;self.cache={};self.cache_hits=0;self.fresh_encodes=0
        # Codec計算部分のAST一致を確認できる、自分の以前のrunだけ参照する。
        import ast
        def worker_ast(p):
            tree=ast.parse(Path(p).read_text())
            return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='worker'),include_attributes=False)
        current=worker_ast(__file__)
        for root in map(Path,reuse):
            source=root/'source_snapshot/models/route6/codec.py'
            if not source.exists()or worker_ast(source)!=current:continue
            for record in root.rglob('result.json'):
                try:
                    result=json.loads(record.read_text())
                    if (result.get('native_weight_sha256')!=self.weights or result.get('CPU_threads')!=8
                            or result.get('device')!=device):continue
                    inputs=[record.parent.parent/name for name in ('MINE_grid.ply','codec_grid.ply','grid.ply')]
                    source=next((p for p in inputs if p.is_file()),None)
                    if source is None or not Path(result['decoded_path']).is_file():continue
                    if sum(Path(p).stat().st_size*8 for p in result['streams'])!=result['bits']:continue
                    key=(sha256(source),result['voxel_size'])
                    if key not in self.cache or result.get('native_context'):
                        self.cache[key]=(record,result)
                except (KeyError,OSError,ValueError):continue
        save_json(self.folder/'config.json', config)
        self.stderr = (self.folder/'stderr.txt').open('x')
        # -m models.route6ではmyNetのmodelsが先にimportされNativeの同名packageを隠す。
        self.process = subprocess.Popen([python, '-B', str(Path(__file__).resolve()), str(self.folder/'config.json')],
            cwd=ROOT, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8'),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1)
        self.responses = queue.Queue()
        def read():
            with (self.folder/'protocol_noise.txt').open('x') as log:
                for line in self.process.stdout:
                    try:
                        r = json.loads(line)
                        if isinstance(r, dict) and ('ready' in r or 'ok' in r):
                            self.responses.put(r); continue
                    except ValueError: pass
                    log.write(line); log.flush()
            self.responses.put(dict(ok=False, error='Native worker終了。stderr参照'))
        self.thread = threading.Thread(target=read, daemon=True); self.thread.start()
        try:
            if not self.responses.get(timeout=300).get('ready'):
                raise RuntimeError('Native workerを初期化できない')
        except BaseException:
            self.close(); raise

    def encode(self, source, folder, voxel=1., context=False):
        from utils.bdrate.io import sha256,save_json
        import shutil
        previous=self.cache.get((sha256(source),float(voxel)))
        if previous is not None and (not context or previous[1].get('native_context')):
            record,old=previous;folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
            result=dict(old,cache_source=str(record),cache_saved_seconds=old['seconds'],seconds=0.,
                        encode_count=0,decode_count=0,cache_input_sha256=sha256(source))
            if context:
                copied=folder/'native_context.npz';shutil.copy2(old['native_context'],copied);result['native_context']=str(copied)
            save_json(folder/'result.json',result);self.cache_hits+=1
            return result
        request = dict(source=str(source), folder=str(folder), voxel=float(voxel), context=context)
        self.process.stdin.write(json.dumps(request)+'\n'); self.process.stdin.flush()
        r = self.responses.get(timeout=900)
        if not r.get('ok'): raise RuntimeError(r.get('error'))
        self.fresh_encodes+=1
        return r['result']

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"stop":true}\n'); self.process.stdin.flush(); self.process.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate(); self.process.wait(timeout=30)
        self.thread.join(timeout=2); self.stderr.close()


def worker(path):
    import contextlib
    import importlib.util
    import struct
    import traceback
    from types import SimpleNamespace
    import torch
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.io import read_vertices, write_geometry, save_json, sha256
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    cfg = json.loads(Path(path).read_text()); settings = cfg['settings']
    torch.set_num_threads(8); torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    with Path(cfg['bootstrap']).open('x') as log, contextlib.redirect_stdout(log):
        spec = importlib.util.spec_from_file_location('route6_native', ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        encoder = module.SparsePCGCEncoder(SimpleNamespace(device=settings['codec_device'], mode='dense_lossy',
            ckptdir=Path(settings['sp_checkpoint']), ckptdir_ae=Path(settings['sp_ae_checkpoint']), ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        spec = importlib.util.spec_from_file_location('route6_recorder', ROOT/'models/utils/loss/autonomous_codec_context.py')
        observed = importlib.util.module_from_spec(spec); spec.loader.exec_module(observed)
        recorder = observed.NativeOccupancyRecorder(encoder, extended=False)
        encoder._autonomous_context_recorder = recorder
        native_encode = encoder.coder.basic_coder.encode
        def observed_encode(*args, **kwargs):
            result = native_encode(*args, **kwargs)
            # 既存adapterが復号前に観測を無効化するより先に保存する。
            if recorder.path is not None: recorder.finish()
            return result
        encoder.coder.basic_coder.encode = observed_encode
    fingerprints = {k: sha256(v) for k, v in settings.items() if k.endswith('checkpoint')}
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get('stop'): break
        try:
            folder = Path(request['folder']); folder.mkdir(parents=True, exist_ok=False)
            started = time.perf_counter()
            if settings['codec_device'] == 'cuda':
                free, _ = torch.cuda.mem_get_info()
                if free < 6*1024**3: raise RuntimeError('Route6: GPU空き6GiB未満。既存processを保護して停止する')
                torch.cuda.reset_peak_memory_stats()
            with (folder/'native.stdout.txt').open('x') as log, contextlib.redirect_stdout(log):
                if request['context']:
                    import hashlib
                    import numpy as np
                    coords = read_vertices(request['source'])[0]
                    recorder.begin(folder/'native_context.npz', dict(schema='native_cdf_context_v1', scale=4,
                        AE=0, SR=2, voxel_size=1., input_voxel_sha256=hashlib.sha256(
                            np.unique(coords.astype(np.int64), axis=0).tobytes()).hexdigest(), codec_fingerprint=fingerprints))
                # 入力は既に量子化済み整数X0。Nativeへvを再適用しない。
                # 既存Route4 adapterが最初から物理scaleをserializeして実復号する。
                # 原点の追加変更がないRoute6では、同じstreamを二度復号しない。
                configured = dict(settings, grid_route4=True, route4_output_voxel_size=request['voxel'])
                result = sparsepcgc(dict(source=request['source'], folder=str(folder),
                    point=dict(scale_ae=0, scale_sr=2, voxel_size=1.), settings=configured), encoder=encoder)
            result.update(decoded_path=str(folder/'decoded.ply'),
                bits=8*sum(Path(f).stat().st_size for f in result['streams']), voxel_size=request['voxel'],
                native_context=str(folder/'native_context.npz') if request['context'] else None,
                seconds=time.perf_counter()-started, device=settings['codec_device'],
                peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2 if settings['codec_device']=='cuda' else 0.,
                decoder_inputs='main + serialized scale/origin/counts + Native weights; no GT/Plan/Route6 model',
                native_weight_sha256=fingerprints, encode_count=1, decode_count=1, CPU_threads=8)
            if result['bits'] != result['sopa_main_bits']+result['slne_side_bits']+result['wrapper_bits']:
                raise ValueError('物理stream課金が一致しない')
            save_json(folder/'result.json', result)
            print(json.dumps(dict(ok=True, result=result)), flush=True)
        except Exception:
            print(json.dumps(dict(ok=False, error=traceback.format_exc())), flush=True)


if __name__ == '__main__': worker(sys.argv[1])
