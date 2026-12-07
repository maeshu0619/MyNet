"""実Codec・実MPEG品質を保ち、固定観測と整数集合の重複計算を省く。"""
import hashlib
import fcntl
import json
from pathlib import Path
import time
import numpy as np
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from experiments.route8.adapter import physical_record
from experiments.route8.selfplay.environment import reward
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route8.realize import repair_increase
from experiments.native_rd_search.pilot import header
from .array_ops import unique_rows
from .data import Environment
from .cached_metric import CachedMetric
from .feature_cache import structural_context

GLOBAL=Path('/data/maejima/log/independent_experiments/route9_function_cache')


def canonical(x):return unique_rows(np.asarray(x,np.int64).reshape(-1,3))
def digest(x):return hashlib.sha256(canonical(x).tobytes()).hexdigest()


class FastEnvironment(Environment):
    def __init__(self,root,record,worker,quality=True,metric_threads=2):
        super().__init__(root,record,(),quality);self.worker=worker;self.fast_index=True;self.ready=False
        self.global_root=GLOBAL/worker.contract/self.entry['source_sha256']
        self.metric=CachedMetric(self.frame.ref,self.entry,self.global_root/'metric_inputs',metric_threads) if quality else None
        self.metric_key=hashlib.sha256(json.dumps(self.metric.signature if quality else {},sort_keys=True).encode()).hexdigest()
        self.native_stats={};self.baseline_calls=0;self.last_timings={};self.inputs_ready={}

    def close(self):self.frame.close()

    def prepare_baseline(self):
        if self.ready:return
        baseline=[]
        for i,v in enumerate(self.entry['voxels']):
            inp=self.frame.inputs(v);self.v=v;xyz=read_vertices(self.frame.grid_path(inp['grid']))[0].astype(np.int64)
            print('ROUTE9_PREPARE_CODEC '+self.entry['id']+' GT='+str(i+1)+'/'+str(len(self.entry['voxels']))+' voxel='+str(v),flush=True)
            row=self.encode(xyz);baseline.append(row)
        self.baseline_calls=self.actual_calls;self.frame.base=baseline;self.ready=True

    def prepare(self,v):
        # GT全九点は学習Stepの前処理として一度だけ作り、CPU/GPUの品質条件を混ぜない。
        if self.quality:self.prepare_baseline()
        if v in self.inputs_ready:
            self.v=v;self.initial,self.grid,self.pruned,self.native=self.inputs_ready[v]
            self.grid_key=digest(self.grid);self.prune_key=digest(self.pruned)
            self.current=self.initial['baseline'];self.points=self.grid;self.inp=self.initial
            self.invalid=False;self.last_operations={};self.before_reward=0.;return self.inp
        inp=self.frame.inputs(v);self.v=v
        self.grid=read_vertices(self.frame.grid_path(inp['grid']))[0].astype(np.int64)
        self.pruned=read_vertices(inp['prune_path'])[0].astype(np.int64)
        base=next(r for r in self.frame.base if r['voxel_size']==v)
        # 品質を候補選択に使わない推論でも、現在backendのNative観測は必要。
        if not self.quality:base=self.encode(self.grid)
        self.initial=dict(inp,baseline=base)
        self.grid_key=digest(self.grid);self.prune_key=digest(self.pruned)
        self.native={};path=base['actual'].get('native_context')
        if path:
            c=np.load(path);self.native=dict(zip(map(tuple,c['coords']),map(float,c['probability'])))
        # PruneのGPU SR観測も固定入力につき一度だけ。旧CPU品質をそのまま流用しない。
        prune=self.encode(self.pruned);self.initial.update(prune=prune,low=prune['actual']['low'],logits=prune['actual']['logits'])
        self.initial['context']=structural_context(self.initial,unique_rows(self.pruned//4),
            len(self.pruned),len(unique_rows(self.pruned//2)),prune['actual']['logits'],len(self.grid))
        self.current=base;self.points=self.grid;self.inp=self.initial;self.invalid=False;self.last_operations={}
        self.inputs_ready[v]=(self.initial,self.grid,self.pruned,self.native)
        self.before_reward=0.;return self.inp

    def encode(self,points):
        x=canonical(points);key=hashlib.sha256(x.tobytes()).hexdigest()
        folder=self.global_root/str(self.v)/key/self.metric_key;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._encode_one(x,folder)

    def _encode_one(self,x,folder):
        path=folder/'row.json'
        if path.exists():self.reused_calls+=1;return json.loads(path.read_text())
        folder.mkdir(parents=True,exist_ok=True);source=folder/'MINE_grid.ply'
        if not source.exists():write_geometry(source,x)
        t=time.perf_counter();raw=self.worker.request('encode',folder/'codec',source=str(source),voxel=self.v)
        self.actual_calls+=1;actual=physical_record(raw,self.entry,folder/'physical');encoded=time.perf_counter()
        q=self.metric.evaluate(actual['decoded_path'],folder/'metric') if self.quality else {}
        n0,n1,n2=len(x),len(unique_rows(x//2)),len(unique_rows(x//4))
        if header(actual['streams'][1])['counts']!=[n0,n1]:raise RuntimeError('実X0と保存N0/N1が不一致')
        if actual['bits']!=8*sum(Path(s).stat().st_size for s in actual['streams']):raise RuntimeError('物理bits集計不一致')
        row=dict(voxel_size=self.v,bits=actual['bits'],bpp=actual['bits']/self.entry['points'],actual=actual,**q,
            n0=n0,n1=n1,n2=n2,grid=str(source),seconds=time.perf_counter()-t,
            native_seconds=encoded-t,MPEG_seconds=time.perf_counter()-encoded,native_contract=self.worker.contract,
            quality_contract=self.metric_key)
        save_json(path,row);return row

    def gt_state(self):return self.initial['baseline']

    def transition(self,a,root=False):
        t=time.perf_counter();old=self.points;self.last_operations={}
        if a['family']=='Stop':
            self.last_timings=dict(apply_seconds=0.,transition_seconds=time.perf_counter()-t)
            return self.current,True
        if root and a['family']=='StartGT':edited=self.grid;row=self.gt_state()
        elif root and a['family']=='StartPrune':edited=self.pruned;row=self.initial['prune']
        elif a['family']=='Count':
            start=self.pruned if root else self.points
            corrected=correct_counts(start,a['n0'],a['n1'],0,fit_count_budget=True)
            if corrected is None:corrected=repair_increase(start,a['n0'],a['n1'],0)
            if corrected is None:self.invalid=True;return self.current,True
            edited,_=corrected;row=None
        else:
            remove=np.asarray(a.get('remove',[]),np.int64).reshape(-1,3);add=np.asarray(a.get('add',[]),np.int64).reshape(-1,3)
            # 少数編集だけを整数keyへ写し、百万個のPython tuple/set生成を避ける。
            combined=np.concatenate((old,remove,add));_,ids=unique_rows(combined,return_inverse=True)
            before=ids[:len(old)];r=ids[len(old):len(old)+len(remove)];d=ids[len(old)+len(remove):]
            if not np.isin(r,before).all() or np.isin(d,before).any() or np.isin(r,d).any():raise ValueError('不合法Add/Prune')
            edited=canonical(np.concatenate((old[~np.isin(before,r)],add)));row=None
        applied=time.perf_counter()
        if row is None:row=self.encode(edited)
        self.points=canonical(edited);self.current=row
        # 点群を合わせた一つの辞書順indexで差分を計数する。順序・内容は変えない。
        _,inv=unique_rows(np.concatenate((old,self.points)),return_inverse=True)
        b,c=inv[:len(old)],inv[len(old):]
        self.last_operations=dict(Add=int((~np.isin(c,b)).sum()),Prune=int((~np.isin(b,c)).sum()))
        if self.quality:self.before_reward,self.reward_info=reward(self.frame.base,row)
        self.refresh();self.last_timings=dict(apply_seconds=applied-t,transition_seconds=time.perf_counter()-t)
        return row,False

    def refresh(self):
        row=self.current;n0,n1,n2=len(self.points),len(unique_rows(self.points//2)),len(unique_rows(self.points//4))
        raw=row['actual'];context=structural_context(self.initial,unique_rows(self.points//4),n0,n1,raw['logits'],len(self.grid))
        self.inp=dict(self.initial,context=context,n0=n0,n1=n1,n2=n2,prune=row,low=raw['low'],logits=raw['logits'])
        path=raw.get('native_context')
        if path:
            c=np.load(path);self.native=dict(zip(map(tuple,c['coords']),map(float,c['probability'])))
