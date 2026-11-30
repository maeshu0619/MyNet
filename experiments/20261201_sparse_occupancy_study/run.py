"""36-case synthetic SparsePCGC occupancy study, isolated from all routes."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(ROOT)]
import numpy as np
from distributions import FAMILIES,RULES,POINTS,SIZE,BUDGET,generate,edit,validate,rows
from structure import hierarchy,geometry
from utils.bdrate.io import read_vertices,write_geometry,save_json,sha256,_ply_module,json_safe
from utils.bdrate.metrics import evaluate


def normals(x,path):
    import open3d as o3d
    from experiments.route4_frozen_rd.normals import orient_signs
    cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector(x.astype(float))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
    n,provenance=orient_signs(x,np.asarray(cloud.normals).astype(np.float32),16)
    if not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n,axis=1),1,atol=1e-4):raise ValueError('GT PCA normals invalid')
    if not _ply_module().write_ply(str(path),[x.astype(np.float64),n],['x','y','z','nx','ny','nz']):raise RuntimeError('Normal PLY failed')
    return dict(method='Original synthetic GT Open3D KNN16 PCA + existing MST sign orientation',
        caution='No true surface normals exist for random/isolated distributions; D2 is conditional on this estimated field',orientation=provenance)


class Codec:
    def __init__(self,folder,python,settings):
        config=folder/'worker_config.json';save_json(config,dict(settings=settings,bootstrap=str(folder/'worker_bootstrap.txt')))
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        self.stderr=(folder/'worker.stderr.txt').open('x')
        self.noise=(folder/'worker.protocol_noise.txt').open('x')
        self.process=subprocess.Popen([python,'-B',str(HERE/'worker.py'),str(config)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.stderr,text=True,bufsize=1,cwd=str(ROOT),env=env)
        self.encodes=0
        try:
            if not self.response().get('ready'):raise RuntimeError('Native initialization failed')
        except BaseException:
            self.close();raise
    def response(self):
        started=time.perf_counter()
        while True:
            if select.select([self.process.stdout],[],[],5)[0]:
                line=self.process.stdout.readline()
                if not line:raise RuntimeError('Worker exited; see stderr')
                try:
                    value=json.loads(line)
                    if isinstance(value,dict) and ('ready'in value or 'ok'in value):return value
                except ValueError:pass
                # Native JIT subprocesses may write build notices directly to
                # fd1, bypassing contextlib.redirect_stdout. Preserve them.
                self.noise.write(line);self.noise.flush()
                continue
            if self.process.poll() is not None:raise RuntimeError('Native worker failed')
            if time.perf_counter()-started>600:raise TimeoutError('Native request timed out')
    def encode(self,source,folder):
        if self.encodes>=36:raise RuntimeError('36 Actual case limit reached')
        self.process.stdin.write(json.dumps(dict(command='encode',source=str(source),folder=str(folder)))+'\n');self.process.stdin.flush()
        result=self.response()
        if not result.get('ok'):raise RuntimeError(result.get('error','No native result'))
        self.encodes+=1
        return result['result']
    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('{"command":"stop"}\n');self.process.stdin.flush();self.process.wait(timeout=60)
        self.stderr.close()
        self.noise.close()


def protect(settings):
    files=[ROOT/'train.py',ROOT/'test.py',ROOT/'test_BDrate.py']
    files+=list((ROOT/'models').rglob('*.py'))+list((ROOT/'utils').rglob('*.py'))
    files+=list((ROOT.parent/'compress/octree/SparsePCGC').rglob('*.py'))
    files+=[Path(settings[k]) for k in ('sp_checkpoint','sp_ae_checkpoint','sp_sr_checkpoint')]
    files+=[Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth')]
    for folder in [Path('/data/maejima/log/independent_experiments')/x for x in (
        '20261201_group_rd_eb36fjq9/study/technical_report','20261201_replacement_rd_72kzh5di/study/add_coverage/final_report',
        '20261130_quality_match_lhp3aqbo/final_report')]:
        files+=list(folder.glob('*'))
    return {str(p):sha256(p) for p in sorted(set(files)) if p.is_file()}


def run(args):
    # Generate/check all control contracts before spending an Actual request.
    checks=validate()
    if args.self_check:
        print('All24 edit contracts and matched hierarchy controls passed');return
    if args.resume:
        output=args.resume.resolve()
        if not (output/'protocol.json').is_file():raise ValueError('Resume requires saved protocol')
    elif args.output:
        output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    else:
        (HERE/'runs').mkdir(exist_ok=True)
        output=Path(tempfile.mkdtemp(prefix='synthetic_',dir=str(HERE/'runs')))
    print('OUTPUT',output,flush=True)
    previous=Path('/data/maejima/log/independent_experiments/20261201_group_rd_eb36fjq9/study')
    settings=json.loads((previous/'pilot_worker.json').read_text())['settings']
    metric=json.loads((previous/'metric_release_control.json').read_text())
    binary=Path(metric['binary'])
    if sha256(binary)!=metric['sha256']:raise ValueError('Verified MPEG metric binary changed')
    protected=protect(settings)
    if args.resume:
        previous_protected=json.loads((output/'protected_before.json').read_text())
        if protected!=previous_protected:raise RuntimeError('Protected files changed before resume')
        protocol=json.loads((output/'protocol.json').read_text())
        if args.families!=protocol['families'] or args.seeds!=protocol['seeds']:raise ValueError('Resume must preserve family/seed order')
        save_json(output/('continuation_'+str(time.time_ns())+'.json'),dict(argv=sys.argv,source_sha256={p.name:sha256(p) for p in HERE.glob('*.py')},
            actual_reuse='Reuse completed codec/result.json; never encode completed cases again'))
    else:save_json(output/'protected_before.json',protected)
    if not args.resume:save_json(output/'protocol.json',dict(points=POINTS,coordinate_range=[0,SIZE-1],voxel_size=1.,AE=0,SR=2,
        families=args.families,seeds=args.seeds,edit_budget=BUDGET,planned_cases=3*len(args.families)*len(args.seeds),
        max_new_actual_encodes=36,normal_method='GT KNN16 PCA, common within each GT; diagnostic D2 for nonsurfaces',
        bbox_anchors='8 common immutable corners, included in all counts and Actual bits',settings=settings,
        checkpoints_sha256={k:sha256(settings[k]) for k in ('sp_checkpoint','sp_ae_checkpoint','sp_sr_checkpoint')},
        pc_error=str(binary),pc_error_sha256=sha256(binary),resolution=127,
        matched_controls='random_sparse vs leaf_phase: identical coded grid/counts; random_sparse vs coarse_sibling: all hierarchy counts match',
        rule_table=RULES,large_bit_change='abs(total-rate percent)>=1 OR abs(total bits)>=128; all raw cases retained',
        inference_or_training='No Network inference/training; fixed native codec only',git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        source_sha256={p.name:sha256(p) for p in HERE.glob('*.py')},argv=sys.argv,validation_contracts=checks))
    codec=None;records=[];started=time.perf_counter()
    try:
        startup=output
        if args.resume:
            startup=output/('worker_restart_'+str(time.time_ns()));startup.mkdir()
        codec=Codec(startup,args.sparse_python,settings)
        with (output/'records.jsonl').open('a' if args.resume else 'x') as journal:
            for family in args.families:
                for seed in args.seeds:
                    gt=generate(family,seed);group=output/(family+'_seed'+str(seed));group.mkdir(exist_ok=bool(args.resume))
                    gtfile=group/'GT.ply'
                    if not gtfile.exists():write_geometry(gtfile,gt)
                    normalfile=group/'GT_normals.ply'
                    if not normalfile.exists():save_json(group/'normal_provenance.json',normals(gt,normalfile))
                    candidates=[('baseline',gt,dict(Add=0,Prune=0,Adjust=0,charged_operations=0))]
                    candidates += [(rule,*edit(gt,rule,seed)) for rule in RULES[family]]
                    for name,points,audit in candidates:
                        folder=group/name
                        if (folder/'measurement.json').is_file():
                            records.append(json.loads((folder/'measurement.json').read_text()));continue
                        folder.mkdir(exist_ok=bool(args.resume));source=folder/'input_grid.ply'
                        if not source.exists():write_geometry(source,points)
                        levels,chains=hierarchy(points,None if (folder/'hierarchy.npz').exists() else folder/'hierarchy.npz')
                        if not (folder/'edit.json').exists():save_json(folder/'edit.json',audit)
                        cached=folder/'codec/result.json'
                        if cached.is_file():actual=json.loads(cached.read_text())
                        else:
                            if len(list(output.glob('*/*/codec/result.json')))>=36:raise RuntimeError('36 total Actual case limit')
                            actual=codec.encode(source,folder/'codec')
                        actual=dict(actual,bits=sum(Path(p).stat().st_size*8 for p in actual['streams']),decoded_path=str(folder/'codec/decoded.ply'))
                        coded=np.load(actual['coded_input']);assert np.array_equal(rows(coded),rows(points//4))
                        assert actual['native_counts']==[len(points),len(rows(points//2))]
                        assert actual['bits']==sum(Path(p).stat().st_size*8 for p in actual['streams'])
                        metricfolder=folder/'metrics';metricfolder.mkdir()
                        quality=evaluate(gtfile,actual['decoded_path'],metricfolder,str(binary),127.,str(normalfile))
                        decoded=read_vertices(actual['decoded_path'])[0]
                        row=dict(family=family,seed=seed,variant=name,GT_points=len(gt),input_points=len(points),
                            decoded_points=len(decoded),bits=actual['bits'],bpp=actual['bits']/len(gt),
                            sopa_main_bits=actual['sopa_main_bits'],wrapper_bits=actual['wrapper_bits'],slne_bits=actual['slne_side_bits'],
                            input_geometry=geometry(gt,points),decoded_geometry=geometry(gt,decoded),
                            hierarchy=levels,chain_statistics=chains,operations=audit,codec=actual,**quality,
                            file=str(folder/'measurement.json'),source=str(source),GT=str(gtfile),normals=str(normalfile))
                        save_json(folder/'measurement.json',row);journal.write(json.dumps(json_safe(row))+'\n');journal.flush();records.append(row)
                        print('ACTUAL',len(records),family,seed,name,'bits',row['bits'],'D1/D2',row['d1_psnr'],row['d2_psnr'],
                              'N0/N1/N2',actual['native_counts']+[len(coded)],flush=True)
        save_json(output/'complete_records.json',records)
        save_json(output/'completed.json',dict(actual_cases=len(records),seconds=time.perf_counter()-started,no_training=True))
    except BaseException as error:
        failure=output/('failure_'+str(time.time_ns())+'.json' if args.resume else 'failure.json')
        save_json(failure,dict(type=type(error).__name__,error=str(error),completed_actuals=len(records)));raise
    finally:
        if codec is not None:codec.close()
        changed=[p for p,h in protected.items() if sha256(p)!=h]
        integrity=output/('integrity_'+str(time.time_ns())+'.json' if args.resume else 'integrity.json')
        save_json(integrity,dict(protected_files=len(protected),changed=changed))
        if changed:raise RuntimeError('Protected source/checkpoint/log changed')
    # Reporting is an independent saved-data pass, never more encodes.
    from report import summarize
    summarize(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path);p.add_argument('--families',nargs='+',choices=FAMILIES,default=list(FAMILIES))
    p.add_argument('--resume',type=Path,help='Continue failed runner, reusing every completed Actual codec result')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1]);p.add_argument('--self-check',action='store_true')
    p.add_argument('--sparse-python',default='/home/maejima/miniconda3/envs/sparsepcgc/bin/python')
    p.add_argument('--analyze',type=Path,help='Saved results only; no codec execution')
    p.add_argument('--report-name',default='report',help='New saved-data report directory; existing reports are never overwritten')
    args=p.parse_args()
    if len(args.seeds)>2 or len(set(args.seeds))!=len(args.seeds) or len(set(args.families))!=len(args.families):p.error('At most2 distinct seeds and distinct families')
    if args.analyze:
        from report import summarize
        summarize(args.analyze,args.report_name)
    else:run(args)
