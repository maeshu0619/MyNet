"""Frozen-checkpoint RD experiments; never changes train/test/codec sources.

Stages are exclusive, append-only artifacts: pilot -> select -> test -> report.
Only Validation selects configurations. Test filenames are committed in protocol
before the first measurement. Native models are resident in a separate process.
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.route4_frozen_rd.common import canonical, compose, grid
from utils.bdrate.io import read_vertices, write_geometry, save_json, sha256, _ply_module
from utils.bdrate.metrics import evaluate
from utils.bdrate.curves import bd_rate
from scipy.interpolate import PchipInterpolator

OLD = Path('/data/maejima/log/20261129/MyNetwork_test_BDrate/SparsePCGC/015259_fb164f1b')
PREVIOUS = Path('/data/maejima/log/independent_experiments/20261129_route4_p32_4a47/bd_route4')
CHECKPOINTS = Path('/data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC')
VALIDATION = ['/data/maejima/data/ground/8i/longdress/longdress_vox10_1151.ply',
              '/data/maejima/data/ground/8i/loot/loot_vox10_1100.ply']
TEST = ['/data/maejima/data/ground/8i/longdress/longdress_vox10_1298.ply',
        '/data/maejima/data/ground/8i/loot/loot_vox10_1198.ply',
        '/data/maejima/data/ground/8i/redandblack/redandblack_vox10_1548.ply',
        '/data/maejima/data/ground/8i/soldier/soldier_vox10_0688.ply']
VOXELS = [1., 1.25, 1.5, 2., 3., 4.]
PHASES = list(itertools.product((0, 1), repeat=3))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def rowhash(points):
    return hashlib.sha256(np.ascontiguousarray(canonical(points), dtype=np.float64).tobytes()).hexdigest()


class Study:
    def __init__(self, folder, stage):
        self.folder, self.stage = Path(folder), stage
        self.args = SimpleNamespace(**json.loads((OLD/'summary.json').read_text())['metadata']['config'])
        control=self.folder/'metric_release_control.json'
        if control.exists():
            checked=json.loads(control.read_text())
            if checked['all_identical'] and sha256(checked['binary'])==checked['sha256']:
                self.args.pc_error=checked['binary']
        self.worker = None
        self.worker_stderr = None
        self.points = {}
        self.references = {}
        self.old = []
        for archive in (OLD, PREVIOUS):
            self.old += [json.loads(s) for s in (archive/'rd_points.jsonl').read_text().splitlines()]
        self.actual_cache={}
        for p in (self.folder/'measurements').glob('*/measurement.json'):
            r=json.loads(p.read_text())
            self.actual_cache[(r['gt'],r['grid_hash'],r['voxel_size'],tuple(r['phase']))]=r['codec']
        self.record_path = self.folder / (stage+'_records.jsonl')
        if self.record_path.exists():
            self.record_path=self.folder/(stage+'_retry'+str(time.time_ns())+'_records.jsonl')
        self.journal = self.record_path.open('x', buffering=1)
        self.started = time.perf_counter()
        self.fresh = dict(inferences=0, actual_encodes=0, metric_pairs=0, cached_actual=0)
        self.protocol = json.loads((self.folder/'protocol.json').read_text())
        if any(sha256(getattr(self.args,k))!=h for k,h in self.protocol['native_weights'].items()):
            raise RuntimeError('Native weights changed; cached Actual measurements cannot be reused')

    def xyz(self, gt):
        if gt not in self.points:
            self.points[gt] = read_vertices(gt)[0]
        return self.points[gt]

    def normals(self, gt):
        consistent=(self.folder/'normal_convention_v2.json').exists()
        folder = self.folder/('normals_consistent' if consistent else 'normals')/Path(gt).stem
        output = folder/'normals.ply'
        if output.exists():
            return output
        folder.mkdir(parents=True)
        import open3d as o3d
        x = self.xyz(gt)
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(x)
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=16))
        n = np.asarray(cloud.normals).astype(np.float32)
        orientation=None
        if consistent:
            from experiments.route4_frozen_rd.normals import orient_signs
            n,orientation=orient_signs(x,n,16)
        if not np.isfinite(n).all() or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-3):
            raise ValueError('Invalid estimated Original GT normals')
        if not _ply_module().write_ply(str(output), [x, n], ['x', 'y', 'z', 'nx', 'ny', 'nz']):
            raise RuntimeError('Cannot save normals')
        save_json(folder/'provenance.json', dict(gt=gt, gt_sha256=sha256(gt), normals_sha256=sha256(output),
            method='Open3D 0.17 Original GT KNN16 float32, NOT official CTC normals',orientation=orientation))
        return output

    def metric_gt(self, gt):
        """Byte-different binary container, EXACT Original coordinates/order.

        The legacy metric wrapper re-reads GT twice. Avoid repeatedly parsing
        million-row ASCII PLYs; its actual MPEG fileA is the same binary XYZ.
        This cache is never passed to the Network (its PLY hash seeds pools).
        """
        folder=self.folder/'metric_references';folder.mkdir(exist_ok=True)
        output=folder/(Path(gt).stem+'.ply')
        if not output.exists():
            write_geometry(output,self.xyz(gt))
            if not np.array_equal(read_vertices(output)[0],self.xyz(gt)):
                raise RuntimeError('Original GT metric reference changed coordinates/order')
            save_json(folder/(Path(gt).stem+'.json'),dict(original=gt,original_sha256=sha256(gt),
                binary_sha256=sha256(output),coordinates_and_order_identical=True,used_for='metrics only; NEVER Network input'))
        return output

    def native(self, task):
        if self.worker is None:
            settings = {k: getattr(self.args, k) for k in ('codec_device', 'sp_checkpoint', 'sp_ae_checkpoint', 'sp_sr_checkpoint')}
            stem=self.stage+'_worker'
            if (self.folder/(stem+'.json')).exists():stem+='_retry'+str(time.time_ns())
            config = self.folder/(stem+'.json')
            save_json(config, dict(settings=settings, bootstrap_log=str(self.folder/(stem+'_bootstrap.txt'))))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8')
            self.worker_stderr = (self.folder/(stem+'.stderr.txt')).open('x')
            self.worker = subprocess.Popen([self.args.sparse_python, '-B', str(Path(__file__).with_name('codec_worker.py')), str(config)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.worker_stderr, text=True, env=env, cwd=ROOT)
            ready = self.response('ready')
            if not ready.get('ready'):
                raise RuntimeError(ready)
        self.worker.stdin.write(json.dumps(task)+'\n')
        self.worker.stdin.flush()
        response = self.response('ok')
        if not response['ok']:
            raise RuntimeError(response['error'])
        return response['result']

    def response(self, key):
        # Native C++ extension build messages can bypass Python redirect_stdout.
        # Retain them as diagnostics; only the explicitly tagged JSON response
        # is part of the protocol. Never parse arbitrary native prints as JSON.
        while True:
            line=self.worker.stdout.readline()
            if not line:raise RuntimeError('Independent codec worker exited')
            if line.startswith('{"'+key+'":'):
                return json.loads(line)
            with (self.folder/(self.stage+'_native_protocol_noise.txt')).open('a') as f:f.write(line)

    def plan(self, gt, voxel, phase=(0,0,0), checkpoint='42'):
        cp = CHECKPOINTS/(str(checkpoint)+'.pth')
        key = digest(dict(gt=sha256(gt), voxel=voxel, phase=phase, checkpoint=sha256(cp)))
        folder = self.folder/'inference'/key
        for candidate in sorted(folder.parent.glob(key+'*')):
            if (candidate/'plan.json').exists():
                return json.loads((candidate/'plan.json').read_text())
        if folder.exists():folder=folder.with_name(key+'_retry'+str(time.time_ns()))
        folder.parent.mkdir(exist_ok=True)
        import utils.bdrate.runner as legacy
        from utils.bdrate.grid_route import network_output
        original_command = legacy.run_command

        def capture(command, *args, **kwargs):
            command = list(command)
            if Path(command[1]).name == 'inference_worker.py':
                command[1] = str(Path(__file__).with_name('capture_worker.py'))
            return original_command(command, *args, **kwargs)

        original_grid, origin = grid(self.xyz(gt), voxel, phase)
        started = time.perf_counter()
        config = copy.copy(self.args)
        legacy.run_command = capture
        try:
            if tuple(phase) == (0,0,0):
                mine = network_output(config, Path(gt), folder, str(cp),
                    dict(voxel_size=voxel, scale_ae=0, scale_sr=2), legacy._network_output)
                final_grid = read_vertices(mine)[0]/voxel
            else:
                stage = self.folder/'phase_inputs'
                stage.mkdir(exist_ok=True)
                source = stage/(key+'.ply')
                write_geometry(source, original_grid)
                mine = network_output(config, source, folder, str(cp),
                    dict(voxel_size=1., scale_ae=0, scale_sr=2), legacy._network_output)
                final_grid = read_vertices(mine)[0]
        finally:
            legacy.run_command = original_command
        if not np.array_equal(final_grid, np.rint(final_grid)):
            raise ValueError('Nonintegral hard Network output')
        captured = list(folder.glob('network/captured_plan_*.json'))
        if len(captured) != 1:
            raise RuntimeError('Expected one captured executed plan')
        plan = json.loads(captured[0].read_text())
        replay, audit = compose(original_grid, plan['candidates'])
        if rowhash(replay) != rowhash(final_grid):
            raise RuntimeError('Atomic plan replay does not reproduce unchanged Route4 output')
        plan.update(gt=gt, voxel_size=voxel, phase=list(phase), checkpoint=str(cp), checkpoint_sha256=sha256(cp),
            full_grid_hash=rowhash(final_grid), replay_audit=audit, inference_seconds=time.perf_counter()-started,
            full_replay_equals_Route4=True, file=str(folder/'plan.json'))
        save_json(folder/'plan.json', plan)
        self.fresh['inferences'] += 1
        return plan

    def geometry(self, gt, points):
        if gt not in self.references:
            spec = importlib.util.spec_from_file_location('frozen_exact_geometry', ROOT/'models/utils/loss/exact_geometry_reference.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.references[gt] = module.ExactGeometryReference(self.xyz(gt))
        return self.references[gt].measure(points, workers=2)

    def measure(self, gt, voxel, phase=(0,0,0), strength=1., families=('Add','Prune','Adjust'), checkpoint='42',
                baseline=False, omit=(), label='', case=None):
        base, origin = grid(self.xyz(gt), voxel, phase)
        plan = None if baseline else self.plan(gt, voxel, phase, checkpoint)
        edited, audit = (base, dict(counts=dict(Add=0, Prune=0, Adjust=0), dependency_rejections=[])) if baseline else compose(base, plan['candidates'], strength, families, omit)
        key = digest(dict(gt=sha256(gt), grid=rowhash(edited), voxel=voxel, origin=list(origin), normals=sha256(self.normals(gt)),
            native_weights=self.protocol['native_weights'], wrapper='serialized voxel and origin MYSP0001', metric=sha256(self.args.pc_error)))
        folder = self.folder/'measurements'/key
        complete=next((p for p in sorted(folder.parent.glob(key+'*')) if (p/'measurement.json').exists()),None)
        if complete is not None:
            measured = json.loads((complete/'measurement.json').read_text())
            self.fresh['cached_actual'] += 1
        else:
            if folder.exists():folder=folder.with_name(key+'_retry'+str(time.time_ns()))
            folder.mkdir(parents=True)
            started = time.perf_counter()
            reuse = None
            previous_actual=self.actual_cache.get((gt,rowhash(edited),voxel,tuple(phase)))
            # Reuse only exactly identical source grids and matching codec parameters.
            if tuple(phase) == (0,0,0) and previous_actual is None:
                for r in self.old:
                    if r['cloud'] != gt or r['parameters'].get('voxel_size') != voxel:
                        continue
                    meta=r.get('codec_metadata',{})
                    hashes={'sp_checkpoint':'checkpoint_sha256','sp_sr_checkpoint':'sr_checkpoint_sha256','sp_ae_checkpoint':'ae_checkpoint_sha256'}
                    if r['parameters'].get('scale_ae')!=0 or r['parameters'].get('scale_sr')!=2 or any(
                            meta.get(field)!=self.protocol['native_weights'][name] for name,field in hashes.items()):
                        continue
                    candidate = Path(r['decoded_path']).parent/'route4_codec_grid.ply'
                    if candidate.exists() and rowhash(read_vertices(candidate)[0]) == rowhash(edited):
                        reuse = r
                        break
            if previous_actual:
                codec=dict(previous_actual,seconds=0.,encode_seconds=0.,decode_seconds=0.,encode_count=0,decode_count=0,
                    cache_source='same grid/origin/native weights, independent earlier Actual measurement')
                self.fresh['cached_actual']+=1
            elif reuse:
                decoded = Path(reuse['decoded_path'])
                codec = dict(bits=reuse['bits'], decoded_path=str(decoded), streams=[s['path'] for s in reuse['streams']],
                    sopa_main_bits=reuse['sopa_main_bits'], slne_side_bits=reuse['slne_side_bits'], wrapper_bits=reuse['wrapper_bits'],
                    seconds=0., encode_seconds=0., decode_seconds=0., encode_count=0, decode_count=0,
                    additional_origin_bits=0, origin_bits_already_in_wrapper=192, cache_source='existing immutable Actual streams')
                self.fresh['cached_actual'] += 1
            else:
                source = folder/'input_grid.ply'
                write_geometry(source, edited)
                codec = self.native(dict(command='encode', source=str(source), folder=str(folder/'codec'), voxel_size=voxel, origin=origin.tolist()))
                self.fresh['actual_encodes'] += 1
            mf = folder/'metrics'
            mf.mkdir()
            t = time.perf_counter()
            cached_normals=Path(reuse['decoded_path']).parent/'metric_normals.ply' if reuse else None
            same_normals=False
            if cached_normals is not None and cached_normals.exists() and 'd2_psnr' in reuse:
                _,aa=read_vertices(cached_normals);_,bb=read_vertices(self.normals(gt))
                same_normals=all(np.array_equal(aa[k],bb[k]) for k in ['nx','ny','nz'])
            if same_normals:
                metrics={k:reuse[k] for k in ['d1_psnr','d2_psnr','d1_mse','d2_mse','resolution','metric_binary_sha256','normals_sha256','peak_definition','duplicate_policy']}
                metrics['metric_reuse']='Existing actual decoded cloud and exactly identical Original GT normals'
            else:
                metrics = evaluate(self.metric_gt(gt), codec['decoded_path'], mf, self.args.pc_error, 1023., str(self.normals(gt)), timeout=3600)
                self.fresh['metric_pairs'] += 1
            measured = dict(gt=gt, gt_sha256=sha256(gt), voxel_size=voxel, phase=list(phase), bits=codec['bits'],
                bpp=codec['bits']/len(self.xyz(gt)), original_points=len(self.xyz(gt)), **metrics,
                edit_geometry=self.geometry(gt, edited*voxel+origin), codec=codec,
                metric_seconds=time.perf_counter()-t, measurement_seconds=time.perf_counter()-started,
                grid_hash=rowhash(edited), file=str(folder/'measurement.json'))
            save_json(folder/'measurement.json', measured)
            self.actual_cache[(gt,rowhash(edited),voxel,tuple(phase))]=codec
        row = dict(stage=self.stage, label=label, case=case, baseline=baseline, checkpoint=str(checkpoint),
            strength=strength, families=list(families), omit=list(omit), operation_audit=audit,
            inference_seconds=0. if plan is None else plan['inference_seconds'], **measured)
        self.journal.write(json.dumps(row)+'\n')
        self.journal.flush()
        print('MEASURED',self.stage,Path(gt).stem,voxel,phase,label,audit['counts'],
            'bits',row['bits'],'D1',row['d1_psnr'],'D2',row['d2_psnr'],flush=True)
        return row

    def close(self):
        if self.worker is not None:
            self.worker.stdin.write(json.dumps(dict(command='stop'))+'\n')
            self.worker.stdin.flush()
            self.worker.wait(timeout=60)
            self.worker_stderr.close()
        self.journal.close()
        timing=self.folder/(self.stage+'_timings.json')
        if timing.exists():timing=timing.with_name(self.stage+'_timings_retry'+str(time.time_ns())+'.json')
        save_json(timing,dict(**self.fresh,seconds=time.perf_counter()-self.started))


def initial(folder,comparison='25'):
    folder.mkdir(parents=True, exist_ok=False)
    meta = json.loads((OLD/'summary.json').read_text())['metadata']
    config = meta['config']
    protect = {p: sha256(p) for p in meta['protected_source_hashes'] if Path(p).is_file()}
    from utils.bdrate.grid_route import checkpoint_stem
    comparison=checkpoint_stem(comparison)
    protect.update({str(CHECKPOINTS/(s+'.pth')):sha256(CHECKPOINTS/(s+'.pth')) for s in [comparison,'42']})
    protect.update({str(OLD/f):sha256(OLD/f) for f in ['results.xlsx','summary.json','rd_points.jsonl','run_status.json']})
    protect.update({str(p):sha256(p) for p in [ROOT/'test_BDrate.py']+list((ROOT/'utils/bdrate').glob('*.py'))})
    save_json(folder/'protected_before.json', protect)
    save_json(folder/'protocol.json',dict(validation=VALIDATION,test=TEST,primary_checkpoint='42',comparison_checkpoint=comparison,
        original_RD_voxels=VOXELS,extra_voxels=[1.75,2.25,2.5],phases=PHASES,strengths=[0.,.25,.5,.75,1.],
        test_role='held-out frames; no tuning after their first measurement',
        normal_convention='Original GT Open3D KNN16 float32, not official CTC normals',
        selection='Validation only, mean D1/D2 log-rate at matched quality; full-curve check before test',
        native_weights={k:sha256(config[k]) for k in ['sp_checkpoint','sp_sr_checkpoint','sp_ae_checkpoint']},
        origin_serialization='Existing 3 float64 fields (192 bits), charged in 584-bit wrapper; zero extra fields',
        predefined_panels=[VOXELS,[1.,1.25,1.75,2.25,3.,4.]],
        oracle_role='finite candidate best-of-N, NOT a learned single inference and NOT a global optimum'))


def pilot(study):
    for gt in VALIDATION:
        for v in VOXELS:
            study.measure(gt,v,baseline=True,label='baseline_curve')
            study.measure(gt,v,label='route4_curve')
        for v in [1.75,2.25,2.5]:
            study.measure(gt,v,baseline=True,label='A_extra')
            study.measure(gt,v,label='A_extra')
        for phase in PHASES:
            study.measure(gt,2.,phase,baseline=True,label='B_phase')
            study.measure(gt,2.,phase,label='B_phase')
        for strength in [0.,.25,.5,.75,1.]:
            study.measure(gt,2.,strength=strength,label='C_strength')
        for family in [('Add',),('Prune',),('Adjust',),('Add','Prune'),('Add','Adjust'),('Prune','Adjust')]:
            study.measure(gt,2.,families=family,label='C_family')
        study.measure(gt,2.,checkpoint=study.protocol['comparison_checkpoint'],label='checkpoint_comparison')
    # A bounded leave-one-atomic-edit-out diagnostic, stratified by Network priority.
    gt=VALIDATION[0]
    p=study.plan(gt,2.)
    ids=[]
    for op in ['Add','Prune','Adjust']:
        found=[i for i,c in enumerate(p['candidates']) if c['operation']==op]
        if found:ids += [found[i] for i in sorted(set([0,len(found)//2,len(found)-1]))]
    for index in ids:
        study.measure(gt,2.,omit=(index,),label='oracle_leave_one',case=dict(omitted_candidate=index))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--stage',choices=['pilot','select','test','report'],default='pilot')
    parser.add_argument('--resume',action='store_true',help='Append a new attempt journal; retain existing measurements and failures')
    parser.add_argument('--comparison-checkpoint',default='25',help='Saved filename stem in the 20261104/174041 checkpoint directory')
    args=parser.parse_args()
    if args.stage=='pilot' and not args.resume:initial(args.output,args.comparison_checkpoint)
    study=Study(args.output,args.stage)
    try:
        if args.stage=='pilot':pilot(study)
        else:
            from experiments.route4_frozen_rd.stages import execute
            execute(study,args.stage)
        save_json(args.output/(args.stage+'_completed.json'),dict(completed=True))
    finally:study.close()


if __name__=='__main__':main()
