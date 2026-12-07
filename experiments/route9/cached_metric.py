"""固定GT・法線のMPEG入力を共有し、毎回の巨大PLY再生成を避ける。"""
import json
import hashlib
import fcntl
from pathlib import Path
import numpy as np
from utils.bdrate.io import read_vertices,write_geometry,sha256,run_command,_ply_module,save_json
from utils.bdrate.metrics import validate_normals,parse_pc_error
from experiments.route8.adapter import METRIC


class CachedMetric:
    def __init__(self,reference,entry,folder,threads=1):
        self.ref=reference;self.entry=entry;self.threads=threads
        self.normal=reference.folder/'normals.ply';self.normal_sha=sha256(self.normal);self.binary_sha=sha256(METRIC)
        signature=dict(source=entry['source_sha256'],normals=self.normal_sha,peak=entry['peak'],binary=self.binary_sha,threads=threads)
        self.root=Path(folder)/hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest();self.root.mkdir(parents=True,exist_ok=True)
        self.signature=signature;self.gt=self.root/'metric_gt.ply';self.norm=self.root/'metric_normals.ply'
        with (self.root/'.prepare.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (self.root/'prepared.json').exists():
                source=reference.folder/'GT.ply';validate_normals(source,self.normal);xyz,_=read_vertices(source)
                _,vertices=read_vertices(self.normal);n=np.column_stack([vertices[k] for k in ('nx','ny','nz')]).astype(np.float32)
                # この名前空間は新経路専用。中断した部分ファイルも完了印がなければ作り直す。
                if self.gt.exists():self.gt.unlink()
                write_geometry(self.gt,xyz)
                if not _ply_module().write_ply(str(self.norm),[xyz,n],['x','y','z','nx','ny','nz']):raise RuntimeError('法線PLY生成失敗')
                (self.root/'prepared.json').write_text(json.dumps(signature))
            elif json.loads((self.root/'prepared.json').read_text())!=signature:raise ValueError('共有MPEG入力の条件変更')

    def evaluate(self,decoded,folder):
        # 入力X0が違っても復号PLYの全byteとGT/法線/設定が同じ場合だけMPEGを共有する。
        cached=self.root/'quality'/sha256(decoded);cached.mkdir(parents=True,exist_ok=True)
        with (cached/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);path=cached/'quality.json'
            if path.exists():return dict(json.loads(path.read_text()),metric_cache_hit=True)
            value=self._evaluate(decoded,folder);save_json(path,value)
            return dict(value,metric_cache_hit=False)

    def _evaluate(self,decoded,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        if (folder/'pc_error.stdout.txt').exists():output=(folder/'pc_error.stdout.txt').read_text()
        else:
            cmd=[str(METRIC),'--fileA='+str(self.gt),'--fileB='+str(decoded),
                '--resolution='+str(self.entry['peak']),'--singlePass=0','--hausdorff=1','--color=0',
                '--dropdups=2','--neighborsProc=1','--averageNormals=1','--nbThreads='+str(self.threads),'--inputNorm='+str(self.norm)]
            run_command(cmd,folder,'pc_error',3600);output=(folder/'pc_error.stdout.txt').read_text()
        values=parse_pc_error(output,True);warnings=[s.strip() for s in output.splitlines() if 'warning' in s.lower()]
        if any('requested neighbors could not be found' in s.lower() for s in warnings):raise ValueError('MPEG近傍取得失敗')
        return dict(values,resolution=self.entry['peak'],metric_binary_sha256=self.binary_sha,normals_sha256=self.normal_sha,
            metric_warnings=warnings,canonical_normals_dtype='float32',canonical_normals_sha256=sha256(self.norm),
            peak_definition='MPEG pc_error PSNR: 10*log10(3*resolution^2 / symmetric_MSE)',
            duplicate_policy='pc_error dropdups=2; Original point count retained as bpp denominator',
            metric_precision='Native tool textual precision; no further rounding')
