"""単一GTの共通Codec観測。データセット名では処理を分岐しない。"""
import json,shutil,time
from pathlib import Path
import numpy as np
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256
from experiments.route8.adapter import Reference,physical_record
from experiments.route8.recovery import ResumableWorker as Worker,pending_folder
from experiments.native_rd_search.pilot import header
from experiments.route8.rd import score,curves,optimize
from experiments.route5_spatial.sr_diagnosis import correct_counts

class Frame:
    def __init__(self,root,entry,reuse=None,evaluate_quality=True):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.entry=entry;self.reuse=Path(reuse) if reuse else None
        self.worker=None;self.codec=None;self.model=None;self.points={};self.calls=0
        self.evaluate_quality=evaluate_quality
        mode=self.root/'observation_mode.json'
        if mode.exists() and json.loads(mode.read_text())['quality']!=evaluate_quality:raise ValueError('品質測定の有無が異なるcacheを混用しない')
        if not mode.exists():save_json(mode,dict(quality=evaluate_quality))
        self.ref=None;self.base=None;self.case=None;self._src=None
        if not(self.root/'entry.json').exists():save_json(self.root/'entry.json',entry)
        elif json.loads((self.root/'entry.json').read_text())!=entry:raise ValueError('frame再開条件が異なる')

    def native(self):
        if self.worker is None:self.worker=Worker(self.root/('worker_'+str(time.time_ns())))
        return self.worker

    def close(self):
        if self.model is not None:
            import torch
            if not all(torch.equal(v,self.model.state_dict()[k]) for k,v in self.before.items()):raise RuntimeError('凍結42の状態が変化')
        if self.worker is not None:self.worker.close()
        if self.codec is not None:self.codec.close()

    def prepare(self):
        if self.base is not None:return
        if self.reuse:
            from experiments.route7_distill.data import point_input
            self.case=json.loads((self.reuse/'completed.json').read_text())['cases'][0]
            if self.case['source']!=self.entry['source']:raise ValueError('再利用するsourceが不一致')
            self.base=self.case['baseline'];inp=point_input(self.reuse,self.case,self.base[0]['voxel_size'])
            self.ref=Reference(self.entry,inp['frame']);self._src=read_vertices(self.entry['source'])[0]
            if not np.array_equal(read_vertices(self.ref.folder/'GT.ply')[0],self._src):raise ValueError('再利用GTの座標/順序が元入力と不一致')
            return
        self.ref=Reference(self.entry,self.root/'frames'/self.entry['id']);xyz=self.ref.prepare(self.evaluate_quality);self._src=xyz
        if(self.ref.folder/'baseline_curve.json').exists():self.base=json.loads((self.ref.folder/'baseline_curve.json').read_text());return
        from models.route6.codec import Codec
        self.codec=Codec(self.root/('GT_worker_'+str(time.time_ns())),'/home/maejima/miniconda3/envs/sparsepcgc/bin/python','cpu')
        base=[]
        try:
            for v in self.entry['voxels']:
                f=self.ref.folder/('v_'+str(v));f.mkdir(exist_ok=True)
                if(f/'baseline.json').exists():base.append(json.loads((f/'baseline.json').read_text()));continue
                grid=self.ref.grid(xyz,v);path=f/'grid.ply'
                if not path.exists():
                    if np.array_equal(grid,xyz):path.symlink_to(Path(self.entry['source']))
                    else:write_geometry(path,grid)
                transport=f/'codec_grid.ply'
                if not transport.exists():write_geometry(transport,grid)
                if(f/'codec/result.json').exists():raw=json.loads((f/'codec/result.json').read_text())
                else:
                    pending_folder(f/'codec')
                    raw=self.codec.encode(transport,f/'codec',voxel=v,context=True);self.calls+=1
                actual=physical_record(raw,self.entry,f/'physical');q=self.ref.quality(actual['decoded_path'],f/'metric') if self.evaluate_quality else {}
                row=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/len(xyz),actual=actual,**q)
                save_json(f/'baseline.json',row);base.append(row)
                print('GT8',self.entry['id'],v,actual['bits'],q.get('d1_psnr'),q.get('d2_psnr'),flush=True)
        finally:self.codec.close();self.codec=None
        self.base=base;save_json(self.ref.folder/'baseline_curve.json',base)

    def prune(self,v):
        self.prepare()
        if self.reuse:
            from experiments.route7_distill.data import point_input
            return point_input(self.reuse,self.case,v)
        f=self.root/'results'/self.entry['id']/str(v);p=f/'prune';p.mkdir(parents=True,exist_ok=True)
        base=next(r for r in self.base if r['voxel_size']==v)
        if(p/'row.json').exists():row=json.loads((p/'row.json').read_text())
        else:
            from models.route6.model import configuration,load_model,forward,DEFAULT_CHECKPOINT
            from experiments.route4_frozen_rd.common import compose,canonical
            import torch
            if self.model is None:
                torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
                args=configuration(self.root/'model','cpu');args.route6_allow_adjust=True;args._global_train_step=0
                self.model=load_model(DEFAULT_CHECKPOINT,args,legacy=True)
                self.model.requires_grad_(False)
                self.before={k:x.clone() for k,x in self.model.state_dict().items()}
            gridpath=self.ref.folder/('v_'+str(v))/'grid.ply';grid=read_vertices(gridpath)[0]
            context=p/'context.npz'
            if not context.exists():shutil.copy2(base['actual']['native_context'],context)
            started=time.perf_counter()
            with torch.no_grad():full,debug,_=forward(self.model,grid,gridpath,context,v,False)
            candidates=[dict(operation=str(c['operation']),remove_coords=np.asarray(c['remove_coords'],np.int64).reshape(-1,3).tolist(),
                add_coords=np.asarray(c['add_coords'],np.int64).reshape(-1,3).tolist()) for c in debug['single_plan_shadow_teacher']['candidates']]
            replay,_=compose(grid,candidates)
            if not np.array_equal(canonical(replay),canonical(full)):raise RuntimeError('凍結42のPlan再現が不一致')
            edited,audit=compose(grid,candidates,1.,('Prune',));path=p/'MINE_grid.ply'
            if not path.exists():write_geometry(path,edited)
            raw=self.native().request('encode',p/'codec',source=str(path),voxel=v,profile=True);self.calls+=1
            actual=physical_record(raw,self.entry,p/'physical');q=self.ref.quality(actual['decoded_path'],p/'metric') if self.evaluate_quality else {}
            row=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/self.entry['points'],actual=actual,
                counts=audit['counts'],inference_and_actual_seconds=time.perf_counter()-started,**q)
            save_json(p/'plan.json',dict(candidates=candidates,prune_audit=audit,full_replay_exact=True));save_json(p/'row.json',row)
        from models.route7.features import context_features
        h=header(row['actual']['streams'][1]);low=row['actual']['low'];logits=row['actual']['logits'];gridpath=self.ref.folder/('v_'+str(v))/'grid.ply'
        context=context_features(np.load(low),*h['counts'],v,read_vertices(gridpath)[0],np.load(logits)['logits'])
        return dict(context=context,low=low,logits=logits,n0=h['counts'][0],n1=h['counts'][1],n2=len(np.load(low)),
            frame=str(self.ref.folder),folder=str(f),prune=row,baseline=base,grid=str(gridpath),prune_path=str(p/'MINE_grid.ply'))

    def inputs(self,v):
        if v not in self.points:
            inp=self.prune(v);inp['context']=inp['context'].copy()
            # 8iの近傍距離1ではRoute7を厳密維持し、外部の物理単位を学習入力へ持ち込まない。
            inp['context'][0]=np.log(v/self.entry['nearest_median'])
            self.points[v]=inp
        return self.points[v]

    def direct(self,v,choices):
        inp=self.inputs(v);folder=self.root/'direct'/str(v);folder.mkdir(parents=True,exist_ok=True)
        h=header(inp['prune']['actual']['streams'][1]);rows={};groups={}
        # 旧cacheの品質は同一入力・同一countsに限り再利用する。
        if self.reuse:
            p=Path(inp['folder'])/'direct_candidates.json'
            if p.exists():rows.update({(x['n0'],x['n1']):x for x in json.loads(p.read_text())})
        for a in choices:
            if a['kind']=='NoEdit':continue
            key=(a['n0'],a['n1']);p=folder/('row_%d_%d.json'%key)
            if p.exists():rows[key]=json.loads(p.read_text())
            if key not in rows:groups.setdefault(a['n1'],[]).append(a['n0'])
        for n1,n0s in groups.items():
            saved=inp['logits'] if n1==inp['n1'] else None
            if saved is None:
                possibilities=[folder/('sr_'+str(n1))/'final_logits.npz',Path(inp['folder'])/('sr_'+str(n1))/'final_logits.npz']
                possibilities += [Path(r['decoded_path']).parent/'final_logits.npz' for (a,b),r in rows.items() if b==n1 and r.get('decoded_path')]
                saved=next((str(p) for p in possibilities if p.exists()),None)
            import hashlib
            key=hashlib.sha256(json.dumps(n0s).encode()).hexdigest()[:10]
            if saved:sr=self.native().request('retopk',folder/('topk_'+str(n1)+'_'+key),logits=saved,n1=n1,n0s=n0s,voxel=v,origin=h['origin'])
            else:sr=self.native().request('sr_grid',folder/('sr_'+str(n1)+'_'+key),low=inp['low'],n1=n1,n0s=n0s,voxel=v,origin=h['origin'])
            for r in sr['rows']:
                q=self.ref.quality(r['decoded_path'],folder/('metric_%d_%d'%(r['n0'],n1)))
                row=dict(voxel_size=v,n0=r['n0'],n1=n1,ratio0=r['n0']/inp['n0'],ratio1=n1/inp['n1'],
                    bits=inp['prune']['bits'],decoded_path=r['decoded_path'],quality_trust='direct Native SR; reference main bits; not fresh Actual',**q)
                save_json(folder/('row_%d_%d.json'%(r['n0'],n1)),row);rows[(r['n0'],n1)]=row
        return [dict(inp['baseline'],kind='NoEdit') if a['kind']=='NoEdit' else rows[(a['n0'],a['n1'])] for a in choices]

    def actual(self,v,action,allow_repair=True):
        inp=self.inputs(v)
        if action['kind']=='NoEdit':return dict(inp['baseline'],method='NoEdit')
        if(action['n0'],action['n1'])==(inp['n0'],inp['n1']):return dict(inp['prune'],method='Prune100')
        if self.reuse:
            p=Path(inp['folder'])/'options.json'
            if p.exists():
                for row in json.loads(p.read_text()):
                    if header(row['actual']['streams'][1])['counts']==[action['n0'],action['n1']] and row.get('method')!='NoEdit':return row
        folder=self.root/'actual'/str(v)/('%d_%d'%(action['n0'],action['n1']));folder.mkdir(parents=True,exist_ok=True)
        if(folder/'row.json').exists():return json.loads((folder/'row.json').read_text())
        original=read_vertices(inp['prune_path'])[0].astype(np.int64)
        corrected=correct_counts(original,action['n0'],action['n1'],0,fit_count_budget=True)
        if corrected is None and allow_repair:
            from experiments.route8.realize import repair_increase
            corrected=repair_increase(original,action['n0'],action['n1'],0)
            if corrected is not None:
                folder=self.root/'actual_repaired'/str(v)/('%d_%d'%(action['n0'],action['n1']));folder.mkdir(parents=True,exist_ok=True)
                if(folder/'row.json').exists():return json.loads((folder/'row.json').read_text())
        if corrected is None:
            if not(folder/'infeasible.json').exists():save_json(folder/'infeasible.json',dict(action=action,reason='legal X0 realization failed'))
            return None
        xyz,operations=corrected;path=folder/'MINE_grid.ply'
        if not path.exists():write_geometry(path,xyz)
        started=time.perf_counter();raw=self.native().request('encode',folder/'codec',source=str(path),voxel=v);self.calls+=1
        actual=physical_record(raw,self.entry,folder/'physical')
        if header(actual['streams'][1])['counts']!=[action['n0'],action['n1']]:raise RuntimeError('Actual counts不一致')
        q=self.ref.quality(actual['decoded_path'],folder/'metric') if self.evaluate_quality else {}
        cost,matched=score(self.base,dict(q,bits=actual['bits'])) if self.evaluate_quality and len(self.base)>=4 else (None,None)
        row=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/self.entry['points'],actual=actual,
            **action,**q,method='Route8_count',operations=operations,worst_matched_percent=cost,matched=matched,seconds=time.perf_counter()-started)
        save_json(folder/'row.json',row);return row

    def teacher(self,choices_by_voxel):
        if(self.root/'teacher.json').exists():return json.loads((self.root/'teacher.json').read_text())
        self.prepare();prunes=[];selected=[];pools=[]
        if self.reuse:
            case=json.loads((self.reuse/'final_completed.json').read_text())['cases'][0]
            result=dict(source=self.entry['source'],entry=self.entry,baseline=self.base,Prune100=case['Prune100'],mine=case['mine'],
                BD=curves(self.base,case['mine']),calls=0,selection='immutable prior 35-count Teacher curve reused')
            save_json(self.root/'teacher.json',result);return result
        for v in self.entry['voxels']:
            inp=self.inputs(v);prunes.append(inp['prune']);choices=choices_by_voxel(v,inp)
            rows=self.direct(v,choices);ranked=[]
            for a,row in zip(choices,rows):
                cost=0. if a['kind']=='NoEdit' else score(self.base,row)[0]
                if cost is not None:ranked.append((cost,a,row))
            options=[dict(inp['baseline'],method='NoEdit'),dict(inp['prune'],method='Prune100')];confirmed=0
            for _,a,direct in sorted(ranked,key=lambda p:p[0]):
                if a['kind'] in ('NoEdit','Prune100'):continue
                measured=self.actual(v,a,allow_repair=False)
                if measured is None:continue
                same=np.array_equal(np.unique(read_vertices(measured['actual']['decoded_path'])[0],axis=0),np.unique(read_vertices(direct['decoded_path'])[0],axis=0))
                if not same:raise RuntimeError('Native直接SRとActual復号が不一致。近似を実測と扱わない')
                options.append(dict(measured,direct_equals_Actual=True));confirmed+=1
                if confirmed==2:break
            eligible=[(score(self.base,r)[0],r) for r in options];eligible=[(c,r) for c,r in eligible if c is not None]
            winner=min(eligible,key=lambda p:(p[0],p[1]['bits']))[1];selected.append(winner);pools.append(options)
            print('TEACHER8',self.entry['id'],v,score(self.base,winner)[0],flush=True)
        coordinated=optimize(self.base,selected,pools,3)
        mine=coordinated['mine'] if coordinated['status']=='ok' else selected
        case=dict(source=self.entry['source'],entry=self.entry,baseline=self.base,Prune100=prunes,mine=mine,
            BD=curves(self.base,mine),calls=self.calls,selection='35-count Teacher only; Native direct + 2 Actual; endpoint-fixed curve RDO')
        save_json(self.root/'teacher.json',case);return case
