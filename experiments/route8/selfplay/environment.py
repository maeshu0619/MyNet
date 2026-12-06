"""Actual符号化・復号とOriginal GTのMPEG品質だけで報酬を返す。"""
import hashlib,json,time,math
from pathlib import Path
import numpy as np
from experiments.route8.frame import Frame
from experiments.route8.adapter import physical_record
from experiments.route8.recovery import ResumableWorker
from experiments.route8.realize import repair_increase
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route8.selfplay.actions import canonical,counts,digest,apply
from experiments.route8.rd import matched
from models.route7.features import context_features
from utils.bdrate.io import read_vertices,write_geometry,save_json

def reward(base,row):
    costs=[];out={};outside=False
    for m in ('d1','d2'):
        v=matched(base,row,m);q=row[m+'_psnr']
        if v['GT_bits_at_quality'] is not None:
            c=math.log(row['bits']/v['GT_bits_at_quality'])
        else:
            # 支持範囲外は外挿せず、観測端点のrateと明示した範囲違反を課す。
            end=min(base,key=lambda b:abs(b[m+'_psnr']-q));span=max(b[m+'_psnr'] for b in base)-min(b[m+'_psnr'] for b in base)
            c=math.log(row['bits']/end['bits'])+abs(q-end[m+'_psnr'])/max(span,1e-6)
            outside=True
        out[m]=dict(v,log_rate_cost=c);costs.append(c)
    return -max(costs),dict(metrics=out,outside_support=outside,definition='negative worst natural-log equal-quality rate; endpoint+normalized support violation outside')

class Environment:
    def __init__(self,root,record,quality=True):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.record=record;self.entry=record['entry']
        self.frame=Frame(record['folder'],self.entry,record.get('reuse'),evaluate_quality=quality)
        self.worker=None;self.cache={};self.actual_calls=0;self.quality=quality
    def close(self):
        self.frame.close()
        if self.worker is not None:self.worker.close()
    def prepare(self,v):
        self.v=v;self.initial=self.frame.inputs(v)
        # 完了済み旧cacheの読み取りだけを許し、旧workerやmodelの起動を拒否する。
        if self.frame.worker is not None or self.frame.model is not None or self.frame.calls:raise RuntimeError('未準備の旧観測cacheを自己探索中に変更しない')
        self.grid=read_vertices(self.initial['grid'])[0].astype(np.int64)
        self.pruned=read_vertices(self.initial['prune_path'])[0].astype(np.int64)
        self.grid_key=digest(self.grid);self.prune_key=digest(self.pruned)
        self.native={}
        path=self.initial['baseline']['actual'].get('native_context')
        if path:
            c=np.load(path);self.native=dict(zip(map(tuple,c['coords']),map(float,c['probability'])))
        self.current=self.initial['baseline'];self.points=self.grid;self.inp=self.initial
        self.before_reward=0.;self.invalid=False;self.last_operations={}
        return self.inp
    def encode(self,xyz):
        xyz=canonical(xyz);key=digest(xyz);folder=self.root/str(self.v)/key
        # 操作相殺による集合同一性は元streamへ戻す。単なる再配列をgainにしない。
        if key==self.grid_key:return self.gt_state()
        if key==self.prune_key:return self.initial['prune']
        if(folder/'row.json').exists():return json.loads((folder/'row.json').read_text())
        folder.mkdir(parents=True,exist_ok=True);path=folder/'MINE_grid.ply'
        if not path.exists():write_geometry(path,xyz)
        if self.worker is None:self.worker=ResumableWorker(self.root/('worker_'+str(time.time_ns())))
        fresh=not(folder/'codec/result.json').exists()
        started=time.perf_counter();raw=self.worker.request('encode',folder/'codec',source=str(path),voxel=self.v,profile=True)
        self.actual_calls+=raw.get('encode_count',1) if fresh else 0
        actual=physical_record(raw,self.entry,folder/'physical')
        if actual['bits']!=8*sum(Path(s).stat().st_size for s in actual['streams']):raise RuntimeError('stream総bits不一致')
        q=self.frame.ref.quality(actual['decoded_path'],folder/'metric') if self.quality else {}
        n0,n1,n2=counts(xyz)
        from experiments.native_rd_search.pilot import header
        if header(actual['streams'][1])['counts']!=[n0,n1]:raise RuntimeError('X0集合とNative保存countが不一致')
        row=dict(voxel_size=self.v,bits=actual['bits'],bpp=actual['bits']/self.entry['points'],actual=actual,
            **q,n0=n0,n1=n1,n2=n2,grid=str(path),seconds=time.perf_counter()-started)
        save_json(folder/'row.json',row);return row

    def gt_state(self):
        folder=self.root/str(self.v)/'GT_start';folder.mkdir(parents=True,exist_ok=True)
        if self.worker is None:self.worker=ResumableWorker(self.root/('worker_'+str(time.time_ns())))
        actual=self.initial['baseline']['actual']
        prof=self.worker.request('profile',folder/'profile',main=actual['streams'][0],side=actual['streams'][1])
        from experiments.native_rd_search.pilot import header
        h=header(actual['streams'][1]);n0,n1=h['counts']
        sr=self.worker.request('sr_grid',folder/'sr',low=prof['low'],n1=n1,n0s=[n0],voxel=self.v,origin=h['origin'])
        if not np.array_equal(canonical(read_vertices(sr['rows'][0]['decoded_path'])[0]),canonical(read_vertices(actual['decoded_path'])[0])):
            raise RuntimeError('GT開始状態のNative直接SRと実復号が不一致')
        return dict(self.initial['baseline'],actual=dict(actual,low=prof['low'],logits=str(folder/'sr/final_logits.npz')))
    def transition(self,a,root=False):
        old=self.points;self.last_operations={}
        if a['family']=='Stop':return self.current,True
        if root and a['family']=='StartGT':
            # 同一GT streamを復号観測する。並び替え再符号化による数bit差を報酬にしない。
            row=self.gt_state()
            edited=self.grid
        elif root and a['family']=='StartPrune':
            edited=self.pruned;row=self.initial['prune']
        else:
            if a['family']=='Count':
                start=self.pruned if root else self.points
                corrected=correct_counts(start,a['n0'],a['n1'],0,fit_count_budget=True)
                if corrected is None:corrected=repair_increase(start,a['n0'],a['n1'],0)
                if corrected is None:
                    self.invalid=True;return self.current,True
                edited,_=corrected
            else:edited=apply(self.points,a)
            row=self.encode(edited)
        self.points=canonical(edited);self.current=row
        # 完成した編集の実X0差分を課金し、イベント数と混同しない。
        b=set(map(tuple,old));c=set(map(tuple,self.points));self.last_operations=dict(Add=len(c-b),Prune=len(b-c))
        if self.quality:self.before_reward,self.reward_info=reward(self.frame.base,row)
        self.refresh()
        return row,False
    def refresh(self):
        row=self.current;n0,n1,n2=counts(self.points)
        raw=row['actual'];low=raw.get('low',self.initial['low']);logits=raw.get('logits',self.initial['logits'])
        context=context_features(np.load(low),n0,n1,self.v,self.grid,np.load(logits)['logits'])
        context[0]=np.log(self.v/self.entry['nearest_median'])
        self.inp=dict(self.initial,context=context,n0=n0,n1=n1,n2=n2,prune=row,low=low,logits=logits)
