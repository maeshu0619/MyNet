"""保存済み訓練PlanのSR直接復元/合法count補正を限定検証する。Testを調整しない。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from utils.bdrate.io import read_vertices,write_geometry,save_json
from models.utils.loss.conditional_rd_metrics import measure
from models.utils.loss.exact_geometry_reference import ExactGeometryReference

OLD=Path('/data/maejima/log/20261202/route5_bundle_train01')
REUSE=[Path('/data/maejima/log/20261202/route5_x2_run0%d/frames'%i)for i in(3,2,1)]


def cached_frame(source):
    name=hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()+'.pth'
    return torch.load(next(r/name for r in REUSE if(r/name).exists()),map_location='cpu')


def reconstruct(frame,record):
    xyz=frame['universe']['xyz'];keep=np.ones(len(xyz),bool);keep[record['operations']['source_indices']]=False
    return np.unique(np.concatenate((xyz[keep],np.array(record['operations']['add_coordinates']).reshape(-1,3))),axis=0).astype(np.int64)


def counts(x):return [len(x),len(np.unique(x//2,axis=0)),len(np.unique(x//4,axis=0))]


def correct_counts(points,target0,target1,seed,fit_count_budget=False):
    """符号量の良否を順位付けせず、X2不変/目標countsだけを満たす合法整数編集。"""
    rng=np.random.RandomState(seed);occupied=set(map(tuple,points));base=set(occupied);parents={}
    if not target1<=target0<=8*target1:return None
    lower=points.min(0);upper=points.max(0)
    for p in points:parents.setdefault(tuple(p//2),set()).add(tuple(p))
    x2={}
    for p in parents:x2.setdefault(tuple(np.array(p)//2),set()).add(p)
    changes=[];need1=target1-len(parents)
    if need1>0:
        options=[]
        for c,children in x2.items():
            for slot in np.ndindex(2,2,2):
                q=tuple(np.array(c)*2+slot)
                if q not in children:options.append(q)
        rng.shuffle(options)
        for q in options[:need1]:
            choices=[tuple(np.array(q)*2+s)for s in np.ndindex(2,2,2)];rng.shuffle(choices)
            p=next((p for p in choices if np.all(np.array(p)>=lower)and np.all(np.array(p)<=upper)),None)
            if p is None:return None
            occupied.add(p);parents[q]={p};x2[tuple(np.array(q)//2)].add(q);changes.append(('Add',p))
    elif need1<0:
        options=list(parents);rng.shuffle(options);removed=0
        if fit_count_budget:
            # 診断用のcounts制約を満たすための最小必要Prune数。品質/gainの順位ではない。
            options.sort(key=lambda q:len(parents[q]))
        # 大量Pruneでcountsを捏造しない。削除X1を課金し、bboxと最後のX1を保持。
        for q in options:
            if removed==-need1:break
            group=parents[q];c=tuple(np.array(q)//2)
            if len(x2[c])<=1 or any(np.any(np.array(p)==lower)or np.any(np.array(p)==upper)for p in group):continue
            if len(occupied)-len(group)<target0 and not fit_count_budget:continue
            for p in group:occupied.remove(p);changes.append(('Prune',p))
            del parents[q];x2[c].remove(q);removed+=1
        if removed!=-need1:return None
    difference=target0-len(occupied)
    options=list(parents);rng.shuffle(options)
    for q in options:
        if not difference:break
        if difference>0:
            slots=list(np.ndindex(2,2,2));rng.shuffle(slots)
            for slot in slots:
                p=tuple(np.array(q)*2+slot)
                if p not in occupied and np.all(np.array(p)>=lower)and np.all(np.array(p)<=upper):
                    occupied.add(p);parents[q].add(p);changes.append(('Add',p));difference-=1
                    if not difference:break
        else:
            for p in list(parents[q]):
                if len(parents[q])<=1 or np.any(np.array(p)==lower)or np.any(np.array(p)==upper):continue
                occupied.remove(p);parents[q].remove(p);changes.append(('Prune',p));difference+=1
                if not difference:break
    if difference:return None
    edited=np.array(sorted(occupied),np.int64)
    if not np.array_equal(np.unique(edited//4,axis=0),np.unique(points//4,axis=0)):raise RuntimeError('SR補正でX2を変更')
    # 相殺された操作は数えず、最終集合の実差分だけ課金。
    return edited,dict(Add=len(occupied-base),Prune=len(base-occupied),target_counts=[target0,target1],X2_unchanged=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--reuse',type=Path,nargs='*',default=[]);a=p.parse_args();root=a.output;root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);cache=Path('/data/maejima/log/20261202/route5_bundle_evaluation01/normals')
    if cache.exists():shutil.copytree(cache,root/'normals')
    codec=SRDiagnosticCodec(root/'worker');rows=[];reused=[]
    def request(command,folder,**values):
        previous=next((r/folder.relative_to(root)/'result.json'for r in a.reuse if(r/folder.relative_to(root)/'result.json').exists()),None)
        if previous is not None and previous.exists():
            old=json.loads(previous.read_text());old_request=json.loads((previous.parent/'request.json').read_text())
            if 'source'in values:
                if not np.array_equal(read_vertices(values['source'])[0],read_vertices(old_request['source'])[0]):raise ValueError('SR再利用入力の不一致')
            elif any(values.get(k)!=old_request.get(k)for k in('main','side','counts','low_coordinates')if k in values):raise ValueError('SR再利用条件不一致')
            reused.append(str(previous));return old
        return codec.request(command,folder,**values)
    def quality(source,reference,decoded,folder):
        previous=next((r/folder.relative_to(root)/'rd_pc_error.stdout.txt'for r in a.reuse if(r/folder.relative_to(root)/'rd_pc_error.stdout.txt').exists()),None)
        if previous is not None and previous.exists():
            from utils.bdrate.metrics import parse_pc_error
            values=parse_pc_error(previous.read_text(),require_d2=True);reused.append(str(previous))
            return {'sparsepcgc_decoded_'+m+'_'+v:values[m+'_'+v]for m in('d1','d2')for v in('mse','psnr')}
        folder.mkdir();return measure(None,dict(conditional_gt=source,output_dir=str(folder),conditional_settings=dict(
            rd_pc_error='/data/maejima/log/mynet_tools/pc_error_v0.13.4_release',rd_cache=str(root/'normals'),resolution=1023.,rd_metric_threads=1)),reference,decoded)
    try:
        for step in(24,59):
            folder=root/('step_%d'%step);folder.mkdir();record=json.loads((OLD/('step_%06d'%step)/'update.json').read_text())['views'][0]
            source=record['source'];frame=cached_frame(source);reference=ExactGeometryReference(read_vertices(source)[0]);mine=reconstruct(frame,record)
            saved=json.loads((OLD/('step_%06d'%step)/'view_0/codec/result.json').read_text());write_geometry(folder/'MINE.ply',mine)
            actual=request('decode',folder/'independent',main=saved['streams'][0],side=saved['streams'][1])
            direct=request('sr',folder/'direct',source=str(folder/'MINE.ply'))
            native_xyz=np.unique(read_vertices(actual['decoded_path'])[0],axis=0);direct_xyz=np.unique(read_vertices(direct['decoded_path'])[0],axis=0)
            eq=np.array_equal(native_xyz,direct_xyz)
            control=dict(step=step,canonical_X2_equal=np.array_equal(np.unique(np.load(actual['low_coordinates']),axis=0),np.load(direct['low_coordinates'])),
                input_order_equal=np.array_equal(np.load(actual['low_coordinates']),np.load(direct['low_coordinates'])),decoded_set_equal=eq,
                Native_decode_seconds=actual['seconds'],direct_SR_seconds=direct['seconds'],Native_GPU=actual['CUDA_peak_MiB'],direct_GPU=direct['CUDA_peak_MiB'])
            if not eq:
                matched=request('sr',folder/'native_order_direct',low_coordinates=actual['low_coordinates'],counts=counts(mine)[:2])
                control['native_order_output_equal']=np.array_equal(native_xyz,np.unique(read_vertices(matched['decoded_path'])[0],axis=0))
            save_json(folder/'equivalence.json',control)
            original_quality=quality(source,reference,actual['decoded_path'],folder/'base_metric')
            baseline_quality=quality(source,reference,frame['actual']['decoded_path'],folder/'GT_metric')
            rows.append(dict(step=step,kind='saved_Rate_Plan',bits=saved['bits'],rate=record['rate_percent'],CD=record['CD'],quality=original_quality,GT_quality=baseline_quality,counts=counts(mine),control=control))
            if not eq:continue
            n0,n1,_=counts(mine);targets=[('N0_minus16',n0-16,n1),('N0_plus16',n0+16,n1),('N0_minus64',n0-64,n1),('N0_plus64',n0+64,n1),
                ('restore_GT_counts',len(frame['universe']['xyz']),len(frame['observation'].hierarchy.levels[1].coordinates))]
            for label,t0,t1 in targets:
                candidate=correct_counts(mine,t0,t1,step)
                if candidate is None:rows.append(dict(step=step,kind=label,status='infeasible'));continue
                points,ops=candidate;write_geometry(folder/(label+'.ply'),points)
                result=request('sr',folder/label,source=str(folder/(label+'.ply')))
                metric=quality(source,reference,result['decoded_path'],folder/(label+'_metric'))
                row=dict(step=step,kind=label,operations=ops,counts=counts(points),CD=reference.measure(points,workers=2)['chamfer'],
                    quality=metric,SR_seconds=result['seconds'],Native_GPU=result['CUDA_peak_MiB'],bits=None,
                    direct_decoded_path=result['decoded_path'],
                    note='X2不変。まだActual encode未実行のためbitsを実測値として記録しない。')
                rows.append(row);save_json(root/('progress_%d_%s.json'%(step,label)),row)
            # 品質両方が元Rate Planより良い補正だけをActualで確認する。
            eligible=[r for r in rows if r['step']==step and 'operations'in r and all(r['quality']['sparsepcgc_decoded_'+m+'_psnr']>original_quality['sparsepcgc_decoded_'+m+'_psnr']for m in('d1','d2'))]
            if eligible:
                winner=max(eligible,key=lambda r:min(r['quality']['sparsepcgc_decoded_'+m+'_psnr']-original_quality['sparsepcgc_decoded_'+m+'_psnr']for m in('d1','d2')))
                encoded=request('encode',folder/'confirmed',source=str(folder/(winner['kind']+'.ply')))
                if 'decoded_path'not in encoded:encoded=dict(encoded,decoded_path=str(Path(encoded['streams'][0]).parent/'decoded.ply'))
                expected=read_vertices(winner['direct_decoded_path'])[0];decoded=read_vertices(encoded['decoded_path'])[0]
                winner.update(bits=sum(Path(s).stat().st_size*8 for s in encoded['streams']),Actual=dict(encoded),direct_equals_Actual=np.array_equal(np.unique(expected,axis=0),np.unique(decoded,axis=0)))
                if not winner['direct_equals_Actual']:raise RuntimeError('SR補正のActualと直接復元が不一致')
                winner['rate']=100*(winner['bits']/frame['actual']['bits']-1)
            print('SR_CASE',step,control,'quality_improving_corrections',len(eligible),flush=True)
        save_json(root/'completed.json',dict(rows=rows,new_Actual_encodes=codec.actual_calls,reused=reused,
            original_split_unchanged=True,training_diagnostic_only=True,selection='訓練frameの診断。通常推論/未知Test性能と扱わない。'))
    finally:codec.close()


if __name__=='__main__':main()
