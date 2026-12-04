"""独立CPU実験。Nativeの順序・top-k・重みを変更せずSR候補を再利用する。"""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.bdrate.io import save_json


class Worker:
    def __init__(self, folder):
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=False)
        self.stderr = (self.folder/'stderr.txt').open('x')
        self.process = subprocess.Popen([
            '/home/maejima/miniconda3/envs/sparsepcgc/bin/python', '-B', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='8', MKL_NUM_THREADS='8'), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.stderr, text=True, bufsize=1)
        self.responses = queue.Queue()
        def read():
            with (self.folder/'noise.txt').open('x') as log:
                for line in self.process.stdout:
                    try:
                        value = json.loads(line)
                        if 'ready' in value or 'ok' in value:
                            self.responses.put(value); continue
                    except (ValueError, TypeError): pass
                    log.write(line); log.flush()
            self.responses.put(dict(ok=False, error='独立SR worker終了。stderr参照'))
        self.reader = threading.Thread(target=read, daemon=True); self.reader.start()
        if not self.responses.get(timeout=300).get('ready'): raise RuntimeError('worker初期化失敗')

    def request(self, command, folder, **kwargs):
        expected = dict(command=command, folder=str(folder), **kwargs)
        if (Path(folder)/'result.json').exists():
            if json.loads((Path(folder)/'request.json').read_text()) != expected:
                raise ValueError('保存済みrequestと異なる再利用を拒否')
            return json.loads((Path(folder)/'result.json').read_text())
        self.process.stdin.write(json.dumps(expected)+'\n')
        self.process.stdin.flush(); reply = self.responses.get(timeout=1800)
        if not reply.get('ok'): raise RuntimeError(reply.get('error'))
        return reply['result']

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"stop":true}\n'); self.process.stdin.flush()
            try: self.process.wait(timeout=30)
            except subprocess.TimeoutExpired: self.process.terminate(); self.process.wait(timeout=30)
        self.reader.join(timeout=2); self.stderr.close()


def worker():
    import numpy as np
    import torch
    from utils.bdrate.route5_actual import default_settings
    from utils.bdrate.io import write_geometry, sha256
    from utils.bdrate.learned_worker import sparsepcgc
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    settings = default_settings('cpu'); torch.set_num_threads(8); torch.manual_seed(0)
    with contextlib.redirect_stdout(sys.stderr):
        spec = importlib.util.spec_from_file_location('rdo_native', ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        encoder = module.SparsePCGCEncoder(SimpleNamespace(device='cpu', mode='dense_lossy',
            ckptdir=Path(settings['sp_checkpoint']), ckptdir_ae=Path(settings['sp_ae_checkpoint']),
            ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        import MinkowskiEngine as ME
        from data_utils.sparse_tensor import istopk
        for model in (encoder.coder.basic_coder.model, encoder.coder.model_SR, encoder.coder.model_AE): model.eval()
    print(json.dumps(dict(ready=True)), flush=True)
    for line in sys.stdin:
        task = json.loads(line)
        if task.get('stop'): break
        try:
            folder = Path(task['folder']); folder.mkdir(parents=True, exist_ok=False)
            save_json(folder/'request.json', task); started = time.perf_counter()
            with (folder/'native.stdout.txt').open('x') as log, contextlib.redirect_stdout(log), torch.inference_mode():
                command = task['command']
                if command == 'profile':
                    # 符号化済みstreamの復号順序を保存し、Native decoderの出力を対照にする。
                    original = encoder.coder.basic_coder.decode
                    def observed(*args, **kwargs):
                        low = original(*args, **kwargs)
                        np.save(folder/'ordered_X2.npy', low.C.cpu().numpy()); return low
                    encoder.coder.basic_coder.decode = observed
                    try: decoded = decode_saved(encoder, Path(task['main']), Path(task['side']))
                    finally: encoder.coder.basic_coder.decode = original
                    write_geometry(folder/'control_decoded.ply', decoded)
                    result = dict(low=str(folder/'ordered_X2.npy'), decoded_path=str(folder/'control_decoded.ply'),
                        entropy_encode_calls=0,entropy_decode_calls=1,SR_calls=2)
                elif command == 'sr_grid':
                    low = np.load(task['low']).astype(np.int32)
                    n1 = int(task['n1']); n0s = list(map(int, task['n0s']))
                    x = ME.SparseTensor(torch.ones(len(low), 1), coordinates=torch.from_numpy(low), device='cpu')
                    captures = []
                    hook = encoder.coder.model_SR.upsampler.classifier.register_forward_hook(
                        lambda _m, _i, out: captures.append(out))
                    try: control = encoder.coder.upscale(x, None, [n0s[0], n1])
                    finally: hook.remove()
                    if len(captures) != 2: raise RuntimeError('SR階層数が2ではない')
                    # 最終classifierはN0に依存しない。Native自身のistopkを再利用する。
                    final = captures[-1]; rows = []
                    np.save(folder/'selected_X1.npy', captures[0].C[istopk(captures[0], [n1])].cpu().numpy())
                    np.savez_compressed(folder/'final_logits.npz', coordinates=final.C.cpu().numpy(),
                        logits=final.F.cpu().numpy(), row_indices=final._batchwise_row_indices[0].cpu().numpy())
                    for n0 in n0s:
                        if n0 > len(final): raise ValueError('Native生成可能点数を超えるN0')
                        mask = istopk(final, [n0]); coords = final.C[mask][:, 1:].cpu().numpy()
                        if n0 == n0s[0] and not np.array_equal(
                                np.unique(coords, axis=0), np.unique(control.C[:, 1:].cpu().numpy(), axis=0)):
                            raise RuntimeError('cached top-kがNative SR出力と不一致')
                        decoded = (coords + np.asarray(task.get('origin', [0, 0, 0]))) * task['voxel']
                        path = folder/('n0_%d.ply' % n0); write_geometry(path, decoded)
                        rows.append(dict(n0=n0, n1=n1, decoded_path=str(path), points=len(coords)))
                    result = dict(rows=rows, exact_native_topk_control=True, SR_calls=2,
                        entropy_encode_calls=0, entropy_decode_calls=0, candidates=len(rows),
                        candidate_sites=len(final), selected_X1=str(folder/'selected_X1.npy'))
                elif command == 'retopk':
                    # 同一batchの保存済みclassifierをNativeと同じCPU torch.topkで再選択する。
                    cache = np.load(task['logits']); coordinates = cache['coordinates']; logits = torch.from_numpy(cache['logits'])
                    if np.any(coordinates[:, 0] != 0): raise ValueError('単一batch専用')
                    row_indices=torch.from_numpy(cache['row_indices']).long()if 'row_indices'in cache else torch.arange(len(logits))
                    rows = []
                    for n0 in task['n0s']:
                        n0 = int(n0)
                        if not 0 < n0 <= len(logits): raise ValueError('不正なtop-k')
                        _, relative = torch.topk(logits[row_indices].squeeze(), n0)
                        mask = np.zeros(len(coordinates), dtype=bool); mask[row_indices[relative].numpy()] = True
                        xyz = (coordinates[mask, 1:] + np.asarray(task.get('origin', [0, 0, 0]))) * task['voxel']
                        path = folder/('n0_%d.ply' % n0); write_geometry(path, xyz)
                        rows.append(dict(n0=n0, n1=task['n1'], decoded_path=str(path), points=len(xyz)))
                    result = dict(rows=rows, SR_calls=0, entropy_encode_calls=0, entropy_decode_calls=0)
                elif command == 'encode':
                    configured = dict(settings, grid_route4=True, route4_output_voxel_size=task['voxel'])
                    original = encoder.coder.basic_coder.decode; captures = []; hook = None
                    if task.get('profile'):
                        def observed(*args, **kwargs):
                            value = original(*args, **kwargs)
                            np.save(folder/'ordered_X2.npy', value.C.cpu().numpy()); return value
                        encoder.coder.basic_coder.decode = observed
                        hook = encoder.coder.model_SR.upsampler.classifier.register_forward_hook(
                            lambda _m, _i, out: captures.append(out))
                    try:
                        result = sparsepcgc(dict(source=task['source'], folder=str(folder), settings=configured,
                            point=dict(scale_ae=0, scale_sr=2, voxel_size=1.)), encoder=encoder)
                        if task.get('profile'):
                            if len(captures) != 2: raise RuntimeError('実復号SRの観測階層数が不正')
                            np.savez_compressed(folder/'final_logits.npz', coordinates=captures[-1].C.cpu().numpy(),
                                logits=captures[-1].F.cpu().numpy(),row_indices=captures[-1]._batchwise_row_indices[0].cpu().numpy())
                            result.update(low=str(folder/'ordered_X2.npy'), logits=str(folder/'final_logits.npz'))
                    finally:
                        encoder.coder.basic_coder.decode = original
                        if hook is not None: hook.remove()
                    result.update(bits=8*sum(Path(p).stat().st_size for p in result['streams']),
                        decoded_path=str(folder/'decoded.ply'), encode_count=1, decode_count=1)
                    if result['bits'] != result['sopa_main_bits']+result['slne_side_bits']+result['wrapper_bits']:
                        raise RuntimeError('物理streamの課金が不一致')
                else: raise ValueError(command)
            import resource
            result.update(seconds=time.perf_counter()-started, device='cpu', CPU_threads=8,
                process_lifetime_peak_CPU_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                native_weight_sha256={k:sha256(v) for k,v in settings.items() if k.endswith('checkpoint')})
            save_json(folder/'result.json', result)
            print(json.dumps(dict(ok=True, result=result)), flush=True)
        except Exception:
            print(json.dumps(dict(ok=False, error=traceback.format_exc())), flush=True)


if __name__ == '__main__': worker()
