"""品質整合SR-count RDO。未知frameでも固定規則とGTだけから探索する独立runner。"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256,_ply_module
from experiments.native_rd_search.pilot import PREV,PRUNE,load,header,quality,score,METRIC
from experiments.native_rd_search.worker import Worker
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route6_diagnosis.structure import compare
from experiments.route6_diagnosis.run import curves

VOXELS=[1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.]


class Experiment:
    def __init__(self,a):
        self.started=time.perf_counter()
        self.a=a;self.root=a.output.resolve();self.root.mkdir(parents=True,exist_ok=a.resume)
        self.rule=load(a.rule);self.worker=None;self.codec=None;self.model=None;self.args=None
        self.reuse=[self.root/'results']+list(map(Path,a.reuse));self.rows=[];self.quality_cache={};self.entropy_encodes=0
        self.reused_candidates=0;self.sr_calls=0;self.entropy_decodes=0
        if a.split=='test':
            if not self.rule.get('frozen_after_validation'):raise ValueError('Test前にValidationで規則を固定する')
            for file,digest in self.rule.get('frozen_code_sha256',{}).items():
                if sha256(ROOT/file)!=digest:raise ValueError('Test前に固定したコードが変更された: '+file)
            for file,digest in self.rule.get('validation_evidence_sha256',{}).items():
                if sha256(file)!=digest:raise ValueError('Validation根拠が変更された: '+file)
            if self.rule.get('test_exposure_sha256')and sha256(a.exposure)!=self.rule['test_exposure_sha256']:
                raise ValueError('事前宣言Test監査が変更された')
            for file,digest in self.rule.get('checkpoint_sha256',{}).items():
                if sha256(file)!=digest:raise ValueError('固定checkpointが変更された')
            audited=load(a.exposure)['frames']
            for row in audited:
                if sha256(row['source'])!=row['source_sha256']:raise ValueError('事前宣言Test入力hash不一致')
            self.sources=[Path(x['source'])for x in audited]
        else:self.sources=[Path(c['source'])for c in load(PREV/'validation_final.json')['results']]
        if a.frame_index is not None:self.sources=[self.sources[a.frame_index]]
        protocol=dict(split=a.split,sources=self.sources,rule=self.rule,rule_sha256=sha256(a.rule),
            checkpoint='20261104/174041/42.pth',AE=0,SR=2,voxels=VOXELS,Original_GT_reference=True,
            bpp_denominator='Original GT point count',MPEG=METRIC,metric_sha256=sha256(METRIC),
            runtime_selection='Encoder Original GT + fixed finite SR-count RDO; not learned-Network-only inference',
            side_bits='MYSP0001 existing584bit contains voxel/origin/N0/N1. No Plan/candidate ID is required by decoder.',
            preserved_routes=True,new_training=False)
        if(self.root/'protocol.json').exists():
            if load(self.root/'protocol.json')!=json.loads(json.dumps(protocol,default=str)):raise ValueError('再開条件不一致')
        else:save_json(self.root/'protocol.json',protocol)

    def native(self):
        if self.worker is None:self.worker=Worker(self.root/('worker_'+str(time.time_ns())))
        return self.worker

    def base_codec(self):
        if self.codec is None:
            from models.route6.codec import Codec
            self.codec=Codec(self.root/('baseline_worker_'+str(time.time_ns())),
                '/home/maejima/miniconda3/envs/sparsepcgc/bin/python','cpu')
        return self.codec

    def stage_frame(self,source):
        if self.a.split=='validation':
            case=next(c for c in load(PREV/'validation_final.json')['results']if c['source']==str(source))
            folder=PREV/'frames'/source.stem
            baseline=[dict(r,actual=load(folder/('v_'+str(r['voxel_size']))/'codec/result.json'))for r in case['baseline']]
            return folder,baseline
        from utils.bdrate.grid_route import quantize_original
        folder=self.root/'frames'/source.stem
        if(folder/'baseline_curve.json').exists():return folder,load(folder/'baseline_curve.json')
        folder.mkdir(parents=True,exist_ok=True);gt=read_vertices(source)[0]
        if not(folder/'GT.ply').exists():
            import open3d as o3d
            from experiments.route4_frozen_rd.normals import orient_signs
            write_geometry(folder/'GT.ply',gt)
            cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(gt)
            cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
            normal,audit=orient_signs(gt,np.asarray(cloud.normals).astype(np.float32),16)
            if not _ply_module().write_ply(str(folder/'normals.ply'),[gt,normal.astype(np.float32)],['x','y','z','nx','ny','nz']):
                raise RuntimeError('GT法線保存失敗')
            save_json(folder/'identity.json',dict(source=str(source),source_sha256=sha256(source),points=len(gt),
                unique_points=len(np.unique(gt,axis=0)),normals_sha256=sha256(folder/'normals.ply'),normal_audit=audit))
        base=[]
        for v in VOXELS:
            f=folder/('v_'+str(v));f.mkdir(exist_ok=True)
            if(f/'baseline.json').exists():base.append(load(f/'baseline.json'));continue
            grid=quantize_original(gt,v);path=f/'grid.ply'
            if not path.exists():
                if np.array_equal(grid,gt):path.symlink_to(source.resolve())
                else:write_geometry(path,grid)
            # 元PLYのbyte hashはNetwork用に維持する。Codec環境のbinary専用readerへは同じ座標の転送用PLYを渡す。
            codec_input=f/'codec_grid.ply'
            if not codec_input.exists():write_geometry(codec_input,grid)
            if not np.array_equal(read_vertices(codec_input)[0],grid):raise RuntimeError('Codec転送座標が元gridと不一致')
            actual=load(f/'codec/result.json')if(f/'codec/result.json').exists()else self.base_codec().encode(codec_input,f/'codec',voxel=v,context=True)
            q=quality(folder,actual['decoded_path'],f/'metric')
            row=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/len(gt),actual=actual,
                **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
            save_json(f/'baseline.json',row);base.append(row);self.entropy_encodes+=1;self.entropy_decodes+=1
            print('GT',source.stem,v,row['bits'],row['d1_psnr'],row['d2_psnr'],flush=True)
        save_json(folder/'baseline_curve.json',base)
        return folder,base

    def prune(self,source,gtfolder,baseline,v,folder):
        if self.a.split=='validation':
            old=load(PRUNE/'validation'/source.stem/str(v)/'row.json')
            return old,PRUNE/'validation'/source.stem/str(v)/'MINE_grid.ply'
        rowpath=folder/'prune/row.json'
        if rowpath.exists():return load(rowpath),folder/'prune/MINE_grid.ply'
        from models.route6.model import configuration,load_model,forward,DEFAULT_CHECKPOINT
        from experiments.route4_frozen_rd.common import compose,canonical
        import torch
        if self.model is None:
            torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42)
            self.args=configuration(self.root/'model','cpu');self.args.route6_allow_adjust=True;self.args._global_train_step=0
            self.model=load_model(DEFAULT_CHECKPOINT,self.args,legacy=True)
            self.model_before={n:p.clone()for n,p in self.model.state_dict().items()}
        f=folder/'prune';f.mkdir(parents=True,exist_ok=True)
        actual=baseline['actual'];context=f/'context.npz';shutil.copy2(actual['native_context'],context)
        gridpath=gtfolder/('v_'+str(v))/'grid.ply';grid=read_vertices(gridpath)[0]
        started=time.perf_counter()
        with torch.no_grad():full,debug,_=forward(self.model,grid,gridpath,context,v,False)
        candidates=[dict(operation=str(c['operation']),remove_coords=np.asarray(c['remove_coords'],np.int64).reshape(-1,3).tolist(),
            add_coords=np.asarray(c['add_coords'],np.int64).reshape(-1,3).tolist())for c in debug['single_plan_shadow_teacher']['candidates']]
        all_replayed,_=compose(grid,candidates)
        if not np.array_equal(canonical(full),canonical(all_replayed)):raise RuntimeError('42.pth元Planの完全再現不一致')
        edited,audit=compose(grid,candidates,1.,('Prune',));path=f/'MINE_grid.ply';write_geometry(path,edited)
        save_json(f/'plan.json',dict(candidates=candidates,prune_audit=audit,full_replay_exact=True))
        encoded=self.native().request('encode',f/'codec',source=str(path),voxel=v,profile=True)
        self.entropy_encodes+=1;self.entropy_decodes+=1
        q=quality(gtfolder,encoded['decoded_path'],f/'metric')
        original_points=len(read_vertices(gtfolder/'GT.ply')[0])
        row=dict(voxel_size=v,bits=encoded['bits'],bpp=encoded['bits']/original_points,actual=encoded,
            inference_and_actual_seconds=time.perf_counter()-started,counts=audit['counts'],
            **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
        save_json(rowpath,row);return row,path

    def cached_direct(self,cloud,v,n0,n1):
        for root in self.reuse:
            path=root/cloud/str(v)/('row_%d_%d.json'%(n0,n1))
            if path.exists():
                row=load(path)
                if Path(row['decoded_path']).exists():return row
        return None

    def ordered_low(self,cloud,v,prune,folder):
        actual=prune['actual']
        if actual.get('low'):return actual['low']
        if(folder/'profile/result.json').exists():return load(folder/'profile/result.json')['low']
        for root in self.reuse:
            p=root/cloud/str(v)/'profile/result.json'
            if p.exists():return load(p)['low']
        profile=self.native().request('profile',folder/'profile',main=actual['streams'][0],side=actual['streams'][1])
        self.entropy_decodes+=1
        if not np.array_equal(np.unique(read_vertices(profile['decoded_path'])[0],axis=0),
                              np.unique(read_vertices(actual['decoded_path'])[0],axis=0)):
            raise RuntimeError('実stream再復号が保存結果と不一致')
        return profile['low']

    def choose(self,source,gtfolder,base,prune,prunepath,v,folder):
        started=time.perf_counter();cloud=source.stem;h=header(prune['actual']['streams'][1]);old0,old1=h['counts']
        low=self.ordered_low(cloud,v,prune,folder);direct=[]
        for ratio1 in self.rule['n1_ratios']:
            n1=round(old1*ratio1);targets=list(dict.fromkeys(round(old0*r)for r in self.rule['n0_ratios']))
            cached={n0:self.cached_direct(cloud,v,n0,n1)for n0 in targets}
            missing=[n0 for n0 in targets if cached[n0]is None]
            if missing:
                # N1不変ではActual時の最終classifierを再利用できる。
                saved=prune['actual'].get('logits')if n1==old1 else None
                if not saved:
                    saved=next((str(r/cloud/str(v)/('n1_'+str(n1))/'final_logits.npz')for r in self.reuse
                        if(r/cloud/str(v)/('n1_'+str(n1))/'final_logits.npz').exists()),None)
                if saved:
                    sr=self.native().request('retopk',folder/('topk_'+str(n1)),logits=saved,n1=n1,n0s=missing,voxel=v,origin=h['origin'])
                else:
                    sr=self.native().request('sr_grid',folder/('sr_'+str(n1)),low=low,n1=n1,n0s=missing,voxel=v,origin=h['origin'])
                self.sr_calls+=sr.get('SR_calls',0)
                by_count={r['n0']:r for r in sr['rows']}
                for n0 in missing:
                    c=by_count[n0];q=quality(gtfolder,c['decoded_path'],folder/('metric_direct_%d_%d'%(n0,n1)))
                    if(n0,n1)==(old0,old1):
                        if not np.array_equal(np.unique(read_vertices(c['decoded_path'])[0],axis=0),
                                np.unique(read_vertices(prune['actual']['decoded_path'])[0],axis=0)):
                            raise RuntimeError('保存classifierのNative top-k対照が不一致')
                    row=dict(cloud=cloud,voxel_size=v,n0=n0,n1=n1,ratio0=n0/old0,ratio1=n1/old1,
                        bits=prune['bits'],decoded_path=c['decoded_path'],quality_source='Native SR直接。最終候補はActual再検証。',
                        **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
                    save_json(folder/('row_%d_%d.json'%(n0,n1)),row);cached[n0]=row
            for n0 in targets:
                row=cached[n0];worst,matched=score(base,row)
                direct.append(dict(row,worst_matched_percent=worst,matched=matched))
                if n0 not in missing:self.reused_candidates+=1
        all_direct=direct
        direct=[r for r in direct if r['worst_matched_percent']is not None]
        direct.sort(key=lambda r:(r['worst_matched_percent'],abs(r['n0']-old0)+abs(r['n1']-old1),r['n0'],r['n1']))
        baseline=next(r for r in base if r['voxel_size']==v)
        options=[dict(baseline,method='NoEdit',worst_matched_percent=0.,selection_reference='same measured GT RD knot'),
            dict(prune,method=prune.get('reference_method','Prune100'),worst_matched_percent=score(base,prune)[0])]
        grid=read_vertices(prunepath)[0].astype(np.int64);gt=read_vertices(gtfolder/'GT.ply')[0]
        finalists=0
        for rank,row in enumerate(direct):
            if finalists>=self.rule['actual_finalists']:break
            if(row['n0'],row['n1'])==(old0,old1):continue
            f=folder/('finalist_'+str(rank));f.mkdir(exist_ok=True)
            if(f/'actual_row.json').exists():
                result=load(f/'actual_row.json');finalists+=1
                if result['worst_matched_percent']is not None:options.append(result)
                continue
            corrected=correct_counts(grid,row['n0'],row['n1'],0,fit_count_budget=True)
            if corrected is None:
                save_json(f/'infeasible.json',dict(n0=row['n0'],n1=row['n1'],reason='合法X0実現不能'));continue
            coords,ops=corrected;change=compare(grid,coords)
            if not change['X2_unchanged']:raise RuntimeError('count実現でX2が変化')
            path=f/'MINE_grid.ply'
            if not path.exists():write_geometry(path,coords)
            elif not np.array_equal(read_vertices(path)[0],coords):raise RuntimeError('再開した合法編集が不一致')
            actual=self.native().request('encode',f/'codec',source=str(path),voxel=v)
            self.entropy_encodes+=1;self.entropy_decodes+=1;finalists+=1
            if header(actual['streams'][1])['counts']!=[row['n0'],row['n1']]:raise RuntimeError('Actual保存counts不一致')
            decoded=read_vertices(actual['decoded_path'])[0]
            same=np.array_equal(np.unique(decoded,axis=0),np.unique(read_vertices(row['decoded_path'])[0],axis=0))
            q=quality(gtfolder,actual['decoded_path'],f/'metric');worst,matched=score(base,dict(q,bits=actual['bits']))
            physical=coords*v
            cd=float(np.mean(cKDTree(physical).query(gt,workers=2)[0]**2)+np.mean(cKDTree(gt).query(physical,workers=2)[0]**2))
            result=dict(voxel_size=v,bits=actual['bits'],bpp=actual['bits']/len(gt),actual=actual,method='SR_count_RDO',
                n0=row['n0'],n1=row['n1'],ratio0=row['ratio0'],ratio1=row['ratio1'],
                direct_equals_Actual=same,CD=cd,operations_from_Prune=ops,structure_from_Prune=change,
                C=100*(actual['bits']/baseline['bits']-1),worst_matched_percent=worst,matched=matched,
                **{k:q[k]for k in ('d1_psnr','d2_psnr','d1_mse','d2_mse')})
            original_grid=read_vertices(gtfolder/('v_'+str(v))/'grid.ply')[0]
            result['structure_from_GT']=compare(original_grid,coords)
            result['edit_CD']=float(np.mean(cKDTree(coords).query(original_grid,workers=2)[0]**2)+
                np.mean(cKDTree(original_grid).query(coords,workers=2)[0]**2))*v*v
            save_json(f/'actual_row.json',result)
            if worst is not None:options.append(result)
        valid=[r for r in options if r['worst_matched_percent']is not None]
        selected=min(valid,key=lambda r:(r['worst_matched_percent'],r['bits'],r['method']))
        selected=dict(selected,encoder_search_seconds=time.perf_counter()-started,
            direct_candidates=len(all_direct),direct_candidates_in_GT_support=len(direct),actual_finalists=finalists,
            selected_from='NoEdit/reference Plan/Actual-confirmed SR-count candidates')
        save_json(folder/'direct_candidates.json',all_direct);save_json(folder/'options.json',options);save_json(folder/'selected.json',selected)
        print('SELECT',cloud,v,selected['method'],'C',100*(selected['bits']/baseline['bits']-1),
            'D1/D2',selected['d1_psnr'],selected['d2_psnr'],'worst',selected['worst_matched_percent'],
            'sec',selected['encoder_search_seconds'],flush=True)
        return selected

    def run(self):
        cases=[]
        try:
            for source in self.sources:
                began=time.perf_counter();gtfolder,base=self.stage_frame(source);mine=[];prunes=[]
                for v in VOXELS:
                    f=self.root/'results'/source.stem/str(v);f.mkdir(parents=True,exist_ok=True)
                    b=next(r for r in base if r['voxel_size']==v)
                    prune,path=self.prune(source,gtfolder,b,v,f);prunes.append(prune)
                    if(f/'selected.json').exists():selected=load(f/'selected.json')
                    else:selected=self.choose(source,gtfolder,base,prune,path,v,f)
                    mine.append(selected)
                result=dict(source=str(source),baseline=base,Prune100=prunes,mine=mine,
                    BD_RDO=curves(base,mine),BD_Prune100=curves(base,prunes),seconds=time.perf_counter()-began)
                save_json(self.root/('curve_'+source.stem+'.json'),result);cases.append(result)
                print('BD',source.stem,{m:result['BD_RDO'][m]['akima']for m in ('d1','d2')},flush=True)
            if self.model is not None:
                import torch
                if not all(torch.equal(p,self.model.state_dict()[n])for n,p in self.model_before.items()):
                    raise RuntimeError('42.pth推論時に重み変化')
            save_json(self.root/'completed.json',dict(cases=cases,counts=dict(new_encodes=self.entropy_encodes,
                new_entropy_decodes=self.entropy_decodes,direct_SR_calls=self.sr_calls,reused_quality_candidates=self.reused_candidates),
                model_unchanged=True,split=self.a.split,total_wall_seconds=time.perf_counter()-self.started,
                timing_note='case時間はGT9点setup/法線/42推論/Prune実圧縮/RDOを含む。selectedのsearch時間はRDO部分のみ。'))
        finally:
            if self.worker is not None:self.worker.close()
            if self.codec is not None:self.codec.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--rule',type=Path,required=True)
    p.add_argument('--split',choices=['validation','test'],default='validation');p.add_argument('--exposure',type=Path)
    p.add_argument('--frame-index',type=int);p.add_argument('--reuse',nargs='*',default=[]);p.add_argument('--resume',action='store_true')
    Experiment(p.parse_args()).run()
