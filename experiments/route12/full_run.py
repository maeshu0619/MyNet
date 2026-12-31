"""On-policy physical nine-point BD learning with independent development gates."""
import argparse
import copy
import hashlib
import json
import random
import resource
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from .bd_objective import WIDTHS, measured
from .full_objective import scorer_losses
from .full_observer import FullObserver
from .bd_features import PruneFeatures
from .bd_inputs import GeometryReuse
from .full_control import ResearchGate as StageGate
from .bd_control import admissible
from .full_point import _update
from . import planning_input, first_planner, joint_trace
from .shared_policy import Models
from .joint_run import ORIGINAL, AnchorPreview
from .adaptive_actor import ContextActor
from .validation_guard import preserve_rng
from experiments.route9_online.run import lock
from experiments.route9.run import atomic_json
from experiments.route10.monitor import save_csv
from utils.bdrate.io import json_safe, sha256


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--cpu-diagnostic', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--horizon-curves', type=int, default=1000, help='Fixed planned horizon, preserved on resume')
    p.add_argument('--curves', type=int, default=8, help='Cumulative target; one curve=9 Training Steps=one optimizer update')
    p.add_argument('--series', default='loot', help='Comma-separated declared training IDs; evaluation also accepts registered development IDs')
    p.add_argument('--observer-stage', choices=['fixed', 'heads', 'full', 'auto'], default='auto')
    p.add_argument('--seed', type=int, default=247)
    p.add_argument('--budget', type=int, default=1000)
    p.add_argument('--reuse-run', type=Path, action='append', default=[])
    p.add_argument('--epsilon', type=float, default=.26)
    p.add_argument('--epsilon-floor', type=float, default=.08)
    p.add_argument('--learn', choices=['joint', 'first', 'second', 'none'], default='joint')
    p.add_argument('--objective', choices=['bd', 'point-j'], default='bd', help='BD remains the main objective; point-j is a labelled diagnostic')
    p.add_argument('--mode', choices=['train', 'initialize', 'evaluate', 'infer', 'plot', 'plot-csv'], default='train')
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--validation-every', type=int, default=2, help='Completed curves; 0 disables validation only for diagnostics')
    p.add_argument('--checkpoint-every',type=int,default=8,help='Keep completed-curve checkpoints; 0 keeps latest/best/stage only')
    p.add_argument('--validation-series', default='', help='Empty means every declared development frame; never independent Test')
    p.add_argument('--minimum-stage-curves', type=int, default=2, help='Lower bound on each research stage; combined with --research-warmup by max')
    p.add_argument('--first-lr', type=float, default=1e-5)
    p.add_argument('--second-lr', type=float, default=1e-4)
    p.add_argument('--observer-lr', type=float, default=1e-5)
    p.add_argument('--adapter-lr', type=float, default=1e-6)
    p.add_argument('--encoder-lr',type=float,default=1e-6)
    p.add_argument('--credit',choices=['curve','replace','rb'],default='rb')
    p.add_argument('--research-warmup',type=int,default=2)
    p.add_argument('--where-band',type=int,default=32)
    p.add_argument('--temperature',type=float,default=1.0)
    p.add_argument('--cache-only-hybrid',action='store_true')
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--observer-kl', type=float, default=.01)
    p.add_argument('--fresh-fixed-inputs', action='store_true', help='Disable immutable input-state reuse for paired regression')
    p.add_argument('--geometry-cache-size', type=int, default=24, help='Original-input KDTree/axis-order LRU; 0 uses inherited four-entry cache only')
    p.add_argument('--invalid-curve', choices=['stop', 'penalty'], default='stop')
    p.add_argument('--invalid-cost', type=float, default=100., help='Explicit feasibility cost, never reported as BD')
    p.add_argument('--input-ply', type=Path)
    p.add_argument('--voxel-size', type=float, default=1.75)
    p.add_argument('--peak', type=float, default=1023.)
    return p


def parameter_groups(model, observer):
    result = {f'{stage}.{name}': list(module.parameters()) for stage in ('first', 'second')
              for name, module in getattr(model, stage).items()}
    if observer is not None:result.update(observer.groups())
    return result


def audit_grad(groups, pg=None):
    out = {}
    flat = [p for ps in groups.values() for p in ps if p.requires_grad]
    if pg is not None and pg.requires_grad and flat:
        values = torch.autograd.grad(pg, flat, retain_graph=True, allow_unused=True)
        gradients = {id(p): g for p, g in zip(flat, values)}
    else:
        gradients = {}
    for name, all_params in groups.items():
        ps = [p for p in all_params if p.requires_grad]
        if pg is None:
            gs = [p.grad for p in ps]
        elif pg.requires_grad and ps:
            gs = [gradients[id(p)] for p in ps]
        else:
            gs = [None] * len(ps)
        out[name] = dict(total=sum(p.numel() for p in all_params), trainable=sum(p.numel() for p in ps),
                         present=sum(p.numel() for p, g in zip(ps, gs) if g is not None),
                         nonzero=sum(int(torch.count_nonzero(g)) for g in gs if g is not None),
                         norm=sum(float(g.detach().double().square().sum()) for g in gs if g is not None)**.5,
                         sha256=hashlib.sha256(b''.join(g.detach().cpu().contiguous().numpy().tobytes() if g is not None else b'None' for g in gs)).hexdigest())
    return out


def source_manifest():
    repo = Path(__file__).resolve().parents[2]
    # Dependency files, not only the entry point: a changed teacher/controller/Codec must block resume.
    paths = set((repo/'models').rglob('*.py')) | set((repo/'experiments').rglob('*.py'))
    paths |= set((repo/'utils').rglob('*.py')) | {repo/'train.py'}
    paths |= set((repo/'models/route6').glob('*.json'))
    return {str(p.relative_to(repo)): sha256(p) for p in sorted(paths) if p.is_file() and not p.name.endswith('_tests.py')}


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def observer_pool_hash(debug, profile):
    """A cache hit has no new Forward trace; never report the previous input's trace."""
    if profile.get('fixed_observation_cache_hit') or profile.get('frozen_input_cache_hit') or debug is None:
        return None
    pool=debug.get('_joint_candidate_ids')
    return hashlib.sha256(json.dumps(json_safe(pool),sort_keys=True).encode()).hexdigest() if pool is not None else None


def main(argv=None):
    p = parser(); a = p.parse_args(argv)
    if a.epsilon == 0: a.epsilon_floor = 0.
    if a.mode in ('plot','plot-csv'):
        if a.mode=='plot-csv':
            from .full_monitor import csv_history
            records,validations=csv_history(a.run_root)
        else:records,validations=json.loads((a.run_root/'history.json').read_text()),json.loads((a.run_root/'validation_history.json').read_text())
        destination=a.output or a.run_root
        if a.output:destination.mkdir(parents=True,exist_ok=False)
        render(destination,records,validations)
        return
    if not (0 <= a.epsilon < 1 and 0 <= a.epsilon_floor <= a.epsilon) or a.curves < 1 or a.minimum_stage_curves < 1:
        p.error('Invalid exploration/count configuration')
    if min(a.first_lr, a.second_lr, a.observer_lr, a.adapter_lr, a.encoder_lr, a.clip) <= 0:
        p.error('Learning rates and clipping must be positive')
    if a.horizon_curves<1 or a.curves>a.horizon_curves or a.validation_every<0 or a.observer_kl<0:
        p.error('Invalid planned horizon, cumulative curve target, validation interval or KL')
    if a.cache_only_hybrid and a.cpu_diagnostic:p.error('Cache-only hybrid and CPU are distinct backends')
    if a.research_warmup<1 or a.where_band<1 or a.temperature<=0 or a.checkpoint_every<0:p.error('Invalid research schedule')
    if a.geometry_cache_size<0:p.error('Geometry cache size must be nonnegative')
    if a.checkpoint and a.mode == 'train': p.error('--checkpoint is evaluation/inference only; use --resume for training')
    source_root = a.run_root.resolve()
    if a.mode in ('evaluate', 'infer'):
        if a.output is None or a.output.exists(): p.error('Use a separate NEW --output directory')
        root = a.output.resolve()
        saved_config = json.loads((source_root/'config.json').read_text())
        if saved_config['cpu_diagnostic'] != a.cpu_diagnostic: p.error('Backend must match training')
        if saved_config.get('cache_only_hybrid',False):a.cache_only_hybrid=True
        # Architecture is inherited from the source run, never guessed from evaluation defaults.
        a.observer_stage = saved_config['observer_stage']
        a.seed = saved_config['seed']
    else: root = source_root
    from .full_codec_guard import check as check_fixed_codec
    codec_guard=check_fixed_codec()
    root.mkdir(parents=True, exist_ok=True)
    with lock(root):
        config = {k:v for k,v in vars(a).items() if k not in ('run_root','output','checkpoint','resume','curves','budget','mode','reuse_run')}
        sources = source_manifest(); sources['initial_checkpoint'] = sha256(ORIGINAL)
        if (root/'config.json').exists():
            if not a.resume: p.error('Existing run: use a new directory or --resume')
            if json.loads((root/'config.json').read_text()) != config: p.error('Configuration mismatch on resume')
            if json.loads((root/'sources.json').read_text()) != sources: p.error('Source mismatch on resume')
        else:
            atomic_json(root/'config.json',config); atomic_json(root/'sources.json',sources)
            repo = Path(__file__).resolve().parents[2]
            for relative in sources:
                if relative == 'initial_checkpoint': continue
                target = root/'source_snapshot'/relative; target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(repo/relative,target)
        torch.set_num_threads(2)
        torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
        rng = torch.Generator().manual_seed(a.seed)
        if a.cpu_diagnostic:
            from .cpu_diagnostic import Corpus, Preview, factory
            from experiments.route10.data import Corpus as Base
            Base.__init__.__kwdefaults__['worker_factory'] = factory
        else:
            from .shared_input import Corpus
            Preview = AnchorPreview
        if a.cache_only_hybrid:
            from .full_replay import replay_factory
            from experiments.route10.data import Corpus as Base
            Base.__init__.__kwdefaults__['worker_factory']=replay_factory
        if a.observer_stage=='fixed':
            from .joint_fixed_cache import cached_corpus
            Corpus=cached_corpus(Corpus)
        class LiveCorpus(GeometryReuse,Corpus):
            geometry_capacity=a.geometry_cache_size
            def observation(self,env,q):
                if hasattr(self,'where'):self.where.trace=[]
                original=planning_input.forward
                def traced(*args,**kwargs):
                    if hasattr(self,'where'):
                        with self.where.active(),torch.set_grad_enabled(self.where.network._full_need_grad):value=original(*args,**kwargs)
                    else:value=original(*args,**kwargs)
                    if hasattr(self,'where'):
                        with torch.enable_grad(): self.where_logp=self.where.score(value[1])
                    self.observer_debug = value[1]
                    return value
                with patch.object(planning_input,'forward',traced): return super().observation(env,q)
        corpus=LiveCorpus(root,a.budget,a.reuse_run)
        try:
            import platform,scipy
            runtime_guard=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,
                native_contract=corpus.worker.contract,codec=codec_guard)
            if a.resume or a.mode in ('evaluate','infer'):
                expected=json.loads((source_root/'runtime_guard.json').read_text())
                if runtime_guard!=expected:raise ValueError('Runtime/Codec dependency mismatch; use the audited environment and saved revision')
            atomic_json(root/'runtime_guard.json',runtime_guard)
            corpus.load_observer()
            atomic_json(root/'provenance.json',dict(initial_edit_checkpoint=str(ORIGINAL),initial_edit_sha256=sha256(ORIGINAL),
                observer_sha256=sha256(root/'protected/observations_42.pth'),native_contract=corpus.worker.contract,
                source_policy='actual-input/Plan/Codec cache contracts retained; no learned-output cache',execution_backend='cpu-diagnostic' if a.cpu_diagnostic else 'hybrid-cache-only' if a.cache_only_hybrid else 'hybrid',
                python=__import__('sys').version,torch=torch.__version__,cuda=torch.version.cuda))
            observer=None
            maximum={'fixed':1,'heads':2,'full':3,'auto':3}[a.observer_stage]
            if maximum>1:
                observer=corpus.where=FullObserver(corpus.observer)
                observer.rng=torch.Generator().manual_seed(a.seed+104729)
                observer.band=a.where_band
            preview=Preview(root,corpus) if a.cpu_diagnostic else Preview(root)
            if not a.cpu_diagnostic:
                from .bd_preview import ContractPreview
                if a.cache_only_hybrid:
                    from .full_replay import CacheOnlyPreview
                    preview=CacheOnlyPreview(root,corpus,a.reuse_run)
                else:preview=ContractPreview(root,corpus,a.reuse_run)
            model=Models(corpus,torch.load(ORIGINAL,map_location='cpu'))
            model.second['actor']=ContextActor.inherit(model.second['actor'],True)
            first_planner.group_pool=joint_trace.group_pool;first_planner.top_decision=joint_trace.top_decision;first_planner.select_first=joint_trace.select_first
            joint_trace.install(model)
            model.second['actor']._joint_reference=(copy.deepcopy(model.second['actor']).requires_grad_(False),)
            model.requires_grad_(True)
            model.first['root'].decision.requires_grad_(False);model.first['root'].count.dual.requires_grad_(False)
            opts={k:torch.optim.AdamW([p for p in getattr(model,k).parameters() if p.requires_grad],lr=getattr(a,k+'_lr'),weight_decay=0.) for k in ('first','second')}
            if observer is not None:
                g=observer.groups();opts['observer']=torch.optim.AdamW([dict(params=g['observer.heads'],lr=a.observer_lr),dict(params=g['observer.adapter'],lr=a.adapter_lr),dict(params=g['observer.encoder'],lr=a.encoder_lr)],weight_decay=0.)
            gate=StageGate(stage=1 if a.observer_stage=='auto' else maximum,maximum=maximum,minimum=max(a.research_warmup,a.minimum_stage_curves))
            records=[]; validations=[]; baselines={}; initial_validation=None; best_validation=None; update_count=0
            def set_stage(stage):
                if observer is not None:observer.set_stage(stage)
            set_stage(gate.stage)
            if a.resume or a.mode in ('evaluate','infer'):
                path=a.checkpoint or source_root/'latest.pth'
                if a.resume and not path.exists():
                    # Initialization is itself restartable before the first curve.
                    path=source_root/'initial.pth'
                d=torch.load(path,map_location='cpu')
                if d.get('schema')!='route12-full-bd-v1':raise ValueError('Use the saved Report41 revision for v1 checkpoints; incompatible state must not be silently migrated')
                if json.loads((source_root/'sources.json').read_text())!=sources:raise ValueError('Source manifest mismatch; evaluate the saved revision')
                model.load_state_dict(d['model'])
                if observer is not None:
                    observer.load_state_dict(d['observer']);observer.refs=d['observer_reference']
                    # A crash during initial measurement has no learned weights.
                    # Capture its initial distributions again, never after updates.
                    observer.capture=not d['records'] and not d['baselines']
                for k,opt in opts.items():opt.load_state_dict(d['optimizer'][k])
                gate=StageGate(**d['stage']);set_stage(gate.stage)
                records=d['records'];validations=d['validations'];baselines=d['baselines'];initial_validation=d['initial_validation'];best_validation=d['best_validation'];update_count=d['optimizer_updates']
                rng.set_state(d['rng']);torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
                if observer is not None:observer.rng.set_state(d['observer_rng'])
                if d['cuda_rng'] is not None:torch.cuda.set_rng_state_all(d['cuda_rng'])
                atomic_json(root/'loaded_checkpoint.json',dict(path=str(path),sha256=sha256(path)))
            groups=parameter_groups(model,observer)
            train_names=a.series.split(',')
            if a.mode=='train' and any(n not in corpus.groups['train'] for n in train_names):p.error('Training IDs must belong to the declared training split')
            if a.mode!='infer' and any(n not in corpus.records for n in train_names):p.error('Unknown registered frame ID')
            val_names=a.validation_series.split(',') if a.validation_series else corpus.formal['development']
            if any(n not in corpus.formal['development'] for n in val_names):p.error('Validation must use declared development IDs, never training/fixed/Test')
            cfg=dict(bd_sample_proposals=True,horizon=max(1,a.horizon_curves*9),exploration=a.epsilon,exploration_mode='stage',
                     observer_every=0,root_anchor=.1,first_lr=a.first_lr,second_lr=a.second_lr,basic_weight=0.,
                     second_baseline='anchor',credit_estimator='sampled',replay=0.,joint_second_kl=.02,clip_mode='module',clip=a.clip)

            def payload():
                return dict(schema='route12-full-bd-v1',model=model.state_dict(),observer=observer.state_dict() if observer is not None else None,
                            optimizer={k:v.state_dict() for k,v in opts.items()},stage=asdict(gate),baselines=baselines,records=records,
                            validations=validations,initial_validation=initial_validation,best_validation=best_validation,optimizer_updates=update_count,
                            observer_reference=observer.refs if observer is not None else None,rng=rng.get_state(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                            observer_rng=observer.rng.get_state() if observer is not None else None,
                            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)

            def collect(name,training,cycle=0):
                tick=time.perf_counter();used=corpus.budget.used
                # Horizon-independent initial-to-midpoint annealing; the planned horizon is locked in config below.
                fraction=min(1.,cycle/max(1,a.horizon_curves//2))
                epsilon=a.epsilon_floor+(a.epsilon-a.epsilon_floor)*(.5+.5*np.cos(np.pi*fraction)) if training else 0.
                if a.epsilon==0:epsilon=0.
                temperature=max(.6,a.temperature*(.6+.4*(epsilon/a.epsilon if a.epsilon else 0.))) if training else 1.
                this_cfg=dict(cfg,exploration=float(epsilon),bd_sample_proposals=False,explicit_temperature=temperature)
                point_opts={k:v for k,v in opts.items() if k in ('first','second')} if training else {}
                if observer is not None:
                    observer.stochastic=False;observer.network._full_need_grad=bool(training and a.learn!='none')
                curve_used=set()
                rows=[];logps=[];first_logps=[];second_logps=[];auxs=[];details=[];teachers=[]
                versions=tuple(p._version for ps in groups.values() for p in ps)
                for q in WIDTHS:
                    if observer is not None:
                        observer.temperature=temperature;observer.sigma=.015+.025*(epsilon/a.epsilon if a.epsilon else 0.)
                        seed_material=f'{a.seed}/{name}/{cycle}/{q}'.encode();observer.rng.manual_seed(int.from_bytes(hashlib.sha256(seed_material).digest()[:8],'little')%(2**63-1))
                        observer.stochastic=bool(training and gate.stage>=2 and epsilon>0 and float(torch.rand((),generator=observer.rng))<epsilon)
                        observer.network._full_need_grad=bool(observer.stochastic and a.learn!='none')
                    env=corpus.environment(name)
                    immutable=(observer is None or gate.stage==1) and not a.fresh_fixed_inputs
                    input_hit=immutable and q in env.inputs_ready and q in getattr(env,'observation_plans',{})
                    if not input_hit:env.inputs_ready.pop(q,None)
                    else:
                        env.observation_plan=env.observation_plans[q]
                        if observer is not None:
                            observer.trace=[];observer.last_trace=dict(stochastic=False,pool_size=None,attempted=None)
                            observer.last_amount_audit=None
                            observer.kl=next(model.parameters()).new_zeros(());corpus.where_logp=observer.kl
                    point_rng=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'{a.seed}/{name}/{cycle}/{q}/edit'.encode()).digest()[:8],'little')%(2**63-1))
                    value=_update(model,point_opts,corpus,preview,name,q,a.seed,this_cfg,point_rng,{},0)
                    value['frozen_input_cache_hit']=bool(input_hit)
                    value['original_geometry_cache_hit']=getattr(corpus,'last_original_geometry_hit',None) if q>=1.75 else None
                    if input_hit:
                        value['observation_forward_seconds']=0.;value['observation_total_seconds']=0.
                    lp1=value.pop('_full_first_logp');lp2=value.pop('_full_second_logp')
                    lp=value.pop('_bd_logp');aux=value.pop('_bd_aux');row=value.pop('_bd_row')
                    teachers.append((value.pop('_bd_anchor'),value.pop('_bd_options')))
                    if observer is not None:
                        lp=lp+corpus.where_logp;lp1=lp1+corpus.where_logp;aux=aux+a.observer_kl*observer.kl
                        value['observer_trace']=getattr(observer,'last_trace',{})
                        value['observer_kl']=float(observer.kl.detach())
                        value['observer_sampled']=observer.stochastic
                        value['observer_amount']=getattr(observer,'last_amount_audit',None)
                        value['observer_log_probability']=float(corpus.where_logp.detach())
                    if versions!=tuple(p._version for ps in groups.values() for p in ps):raise RuntimeError('Policy weights changed inside nine-point transaction')
                    rows.append(dict(row,voxel_size=q));logps.append(lp);first_logps.append(lp1);second_logps.append(lp2);auxs.append(aux)
                    # Persist exact plans/stream/reconstruction fingerprints without serializing autograd.
                    plan=env.completed_plan
                    observation_row=env.initial['prune']
                    value['observation_physical']=dict(grid=observation_row.get('grid'),bits=observation_row['bits'],
                        streams=observation_row['actual']['streams'],decoded=observation_row['actual']['decoded_path'])
                    value['prune_hash']=hashlib.sha256(env.observation_plans[q].remove.tobytes()).hexdigest()
                    value['first_plan_hash']=hashlib.sha256(plan.remove.tobytes()+plan.add.tobytes()).hexdigest()
                    value['streams_sha256']=[sha256(x) for x in row['actual']['streams']]
                    value['decoded_sha256']=sha256(row['actual']['decoded_path'])
                    value['row']=row
                    value['original_gt_points']=int(corpus.records[name]['entry']['points'])
                    value['bpp_original_gt']=row['bits']/value['original_gt_points']
                    value['observer_candidate_order_sha256']=observer_pool_hash(getattr(corpus,'observer_debug',None),dict(getattr(env,'last_observation_profile',{}),frozen_input_cache_hit=input_hit))
                    if observer is not None and not input_hit:curve_used.update(observer.used)
                    details.append(json_safe(dict(q=q,**value)))
                    atomic_json(root/'partial_curve.json',dict(series=name,curve=cycle+1,training=training,complete=False,points=details))
                    print('BD_POINT',name,q,'train' if training else 'deterministic',flush=True)
                try:metric=measured(corpus.native_curve(name),rows);valid=True;reason=None
                except ValueError as error:
                    valid=False;reason=str(error);metric=dict(d1=None,d2=None,j_bd=None,pchip=None)
                cost=metric['j_bd'] if valid else a.invalid_cost
                summary=dict(series=name,**{k:v for k,v in metric.items() if k!='curves'},valid=valid,invalid_reason=reason,
                             feasibility_cost=cost if not valid else None,epsilon=float(epsilon),temperature=temperature,seconds=time.perf_counter()-tick,
                             forward_visited_parameter_names=sorted(curve_used),mean_single_j=float(np.mean([d['measured_rd'] for d in details])),
                             point_j=[d['measured_rd'] for d in details],
                             prune_hashes=[d['prune_hash'] for d in details],
                             new_actual=corpus.budget.used-used,plan_hashes=[d['final_plan_sha256'] for d in details],
                             stream_hashes=[d['streams_sha256'] for d in details],decoded_hashes=[d['decoded_sha256'] for d in details])
                return dict(summary=summary,rows=rows,first_logps=first_logps,second_logps=second_logps,point_logps=logps,logp=torch.stack(logps).sum(),aux=torch.stack(auxs).mean(),details=details,teachers=teachers,cost=cost)

            @preserve_rng
            def deterministic(names,tag):
                state=rng.get_state();modes={m:m.training for m in model.modules()};was=observer.stochastic if observer else None
                observer_rng=observer.rng.get_state() if observer is not None else None
                omodes={m:m.training for m in observer.modules()} if observer is not None else {}
                oweights={k:v.detach().clone() for k,v in observer.state_dict().items()} if observer is not None else {}
                weights={k:v.detach().clone() for k,v in model.state_dict().items()}
                try:
                    model.eval()
                    if observer is not None:observer.eval()
                    results=[]
                    with torch.no_grad():
                        for name in names:
                            data=collect(name,False);results.append(data['summary'])
                            atomic_json(root/f'{tag}_{hashlib.sha256(name.encode()).hexdigest()[:12]}.json',dict(summary=data['summary'],points=data['details']))
                    valid=all(v['valid'] for v in results)
                    value=dict(d1=float(np.mean([v['d1'] for v in results])) if valid else None,
                               d2=float(np.mean([v['d2'] for v in results])) if valid else None,
                               j_bd=float(np.mean([v['j_bd'] for v in results])) if valid else None,
                               valid=valid,series=results,training_step=9*len(records),curve=len(records))
                    if any(not torch.equal(v,model.state_dict()[k]) for k,v in weights.items()):raise RuntimeError('Validation mutated model state')
                    if observer is not None and any(not torch.equal(v,observer.state_dict()[k]) for k,v in oweights.items()):raise RuntimeError('Validation mutated observer state')
                    return value
                finally:
                    rng.set_state(state)
                    for module,mode in modes.items():module.training=mode
                    for module,mode in omodes.items():module.training=mode
                    if observer is not None:observer.stochastic=was
                    if observer is not None:observer.rng.set_state(observer_rng)

            if a.mode=='infer':
                if a.input_ply is None or not a.input_ply.is_file():p.error('--input-ply is required')
                if observer is not None:
                    observer.stochastic=False;observer.network._full_need_grad=False
                from .joint_ply import infer
                infer(corpus,preview,model,a.input_ply,a.voxel_size,a.peak,root/'inference')
                return
            if a.mode=='evaluate':
                value=deterministic(train_names,'evaluation');atomic_json(root/'evaluation.json',value)
                print('DETERMINISTIC_BD',value,flush=True);return
            if not records and not baselines:
                # Initial model and baseline are saved before any stochastic trajectory.
                save_checkpoint(root/'initial.pth',payload())
                for name in train_names:
                    v=deterministic([name],'initial_training')
                    if not v['valid']:raise ValueError('Initial training baseline RD curve invalid')
                    reference_file=root/f'initial_training_{hashlib.sha256(name.encode()).hexdigest()[:12]}.json'
                    ref_data=json.loads(reference_file.read_text())
                    baselines[name]=dict(bd=v['j_bd'],point_j=v['series'][0]['point_j'],reference_rows=[p['row'] for p in ref_data['points']])
                if a.validation_every:
                    initial_validation=deterministic(val_names,'initial_development')
                    if not initial_validation['valid']:raise ValueError('Initial development curve invalid')
                    best_validation=initial_validation;validations.append(initial_validation)
                    gate.observer_entry=[v['prune_hashes'] for v in initial_validation['series']]
                save_checkpoint(root/'initial.pth',payload());save_checkpoint(root/'best.pth',payload())
                save_checkpoint(root/f'stage{gate.stage}_best.pth',payload())
                save_checkpoint(root/'latest.pth',payload())
            if observer is not None:observer.capture=False
            if a.mode=='initialize':
                atomic_json(root/'initial_evaluation.json',dict(training_baselines=baselines,development=initial_validation))
                return
            for cycle in range(len(records),a.curves):
                tick=time.perf_counter();name=train_names[cycle%len(train_names)];stage=gate.stage;set_stage(stage)
                data=collect(name,True,cycle)
                if not data['summary']['valid'] and a.invalid_curve=='stop':
                    atomic_json(root/f'invalid_curve_{cycle+1:06d}.json',dict(summary=data['summary'],points=data['details']))
                    raise ValueError('Invalid strict curve; no optimizer update. Details retained; no points removed')
                if a.objective=='bd':
                    advantage=data['cost']-baselines[name]['bd']
                    if a.credit in ('replace','rb') and data['summary']['valid']:
                        from .full_credit import replacement_credit,policy_loss
                        av1,av2,credit_audit=replacement_credit(corpus.native_curve(name),data['rows'],baselines[name]['reference_rows'],[v[0] for v in data['teachers']],baselines[name]['bd'])
                        if a.credit=='rb':
                            from .full_credit import conditional_actor_credit
                            av2,rb_audit=conditional_actor_credit(corpus.native_curve(name),data['rows'],data['teachers'],data['details'],av2)
                            data['summary']['conditional_selection_credit']=rb_audit
                        pg=policy_loss(data['first_logps'],data['second_logps'],av1,av2)
                        data['summary']['credit_assignment']=credit_audit
                        data['summary']['first_advantages']=av1;data['summary']['second_advantages']=av2
                    else:pg=advantage*data['logp']
                else:
                    advantages=[d['measured_rd']-b for d,b in zip(data['details'],baselines[name]['point_j'])]
                    advantage=float(np.mean(advantages))
                    pg=torch.stack([v*lp for v,lp in zip(advantages,data['point_logps'])]).mean()
                value_loss,ranking_loss,teacher_audit=scorer_losses(model.second['scorer'],corpus.native_curve(name),data['rows'],data['teachers']) if data['summary']['valid'] else (next(model.parameters()).sum()*0,next(model.parameters()).sum()*0,[])
                data['summary']['bd_teachers']=teacher_audit
                data['summary']['counterfactual_both_improving_candidates']=sum(int(c.get('both_improve',False)) for q in teacher_audit for c in q.get('candidates',[]))
                data['summary']['selected_additional_keep_points']=sum(int(d['keep']) for d in data['details'])
                data['summary']['selected_bd_both_improving_points']=sum(int(c.get('both_improve',False) and c.get('id')==d['chosen']) for t,d in zip(teacher_audit,data['details']) for c in t.get('candidates',[]))
                loss=pg+data['aux']+.15*value_loss+.04*ranking_loss
                for opt in opts.values():opt.zero_grad(set_to_none=True)
                before={k:[p.detach().clone() for p in ps] for k,ps in groups.items()}
                pg_audit=audit_grad(groups,pg);gradients={};post_clip={};updates={};relative={}
                if a.learn!='none':
                    loss.backward();gradients=audit_grad(groups)
                    allowed=lambda k:a.learn=='joint' or (a.learn=='first' and k.startswith(('first.','observer.'))) or (a.learn=='second' and k.startswith('second.'))
                    for key,ps in groups.items():
                        if not allowed(key):
                            for parameter in ps:parameter.grad=None
                        torch.nn.utils.clip_grad_norm_([p for p in ps if p.requires_grad],a.clip,error_if_nonfinite=True)
                    post_clip=audit_grad(groups)
                    for opt in opts.values():opt.step()
                    update_count+=1
                for key,ps in groups.items():
                    updates[key]=sum(int(torch.count_nonzero(p.detach()-b)) for p,b in zip(ps,before[key]))
                    delta=sum(float((p.detach()-b).double().square().sum()) for p,b in zip(ps,before[key]))**.5
                    norm=sum(float(b.double().square().sum()) for b in before[key])**.5
                    relative[key]=delta/norm if norm else None
                if data['summary']['valid']:baselines[name]['bd']=.9*baselines[name]['bd']+.1*data['cost']
                baselines[name]['point_j']=[.9*b+.1*d['measured_rd'] for b,d in zip(baselines[name]['point_j'],data['details'])]
                record=dict(**data['summary'],curve=cycle+1,training_step=9*(cycle+1),optimizer_updates=update_count,stage=stage,
                            objective=a.objective,pg_loss=float(pg.detach()),aux_loss=float(data['aux'].detach()),scorer_loss=float(value_loss.detach()),ranking_loss=float(ranking_loss.detach()),
                            optimization_loss=float(loss.detach()),advantage=advantage,gradient_audit=gradients,primary_pg_audit=pg_audit,
                            post_clip_audit=post_clip,observer_sampled_points=sum(int(d.get('observer_sampled',False)) for d in data['details']),
                            bd_pg_audit=pg_audit if a.objective=='bd' else None,
                            updates=updates,relative_updates=relative,trainable=sum(p.numel() for ps in groups.values() for p in ps if p.requires_grad),
                            updated=sum(updates.values()),update_seconds=time.perf_counter()-tick,
                            main_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
                record['forward_used_parameter_names']=record['forward_visited_parameter_names']
                record['learning_rates']={k:[g['lr'] for g in opt.param_groups] for k,opt in opts.items()}
                records.append(record)
                gate.observe(pg_audit,gradients,updates)
                atomic_json(root/f'curve_{cycle+1:06d}.json',dict(summary=record,points=data['details']))
                # Release all nine likelihood graphs before validation/checkpoint plotting.
                del data,pg,loss,value_loss,ranking_loss,before
                import gc;gc.collect()
                save_checkpoint(root/'latest.pth',payload())
                research_decision=gate.research(cycle+1,data_valid=record['valid'])
                if research_decision:
                    set_stage(gate.stage)
                    save_checkpoint(root/f'stage{gate.stage}_entry.pth',payload())
                    save_checkpoint(root/'latest.pth',payload())
                if a.validation_every and ((cycle+1)%a.validation_every==0 or cycle+1==a.curves):
                    value=deterministic(val_names,f'validation_{cycle+1:06d}');validations.append(value)
                    if value['valid']:
                        plan_changed=(any(v['plan_hashes']!=b['plan_hashes'] for v,b in zip(value['series'],initial_validation['series'])) if stage==1 else
                                      [v['prune_hashes'] for v in value['series']]!=gate.observer_entry)
                        effective=gate.effective()
                        previous=validations[-2] if len(validations)>=2 else None
                        plateau=(stage==1 and previous is not None and previous['valid'] and
                                 admissible(initial_validation,previous) and
                                 abs(previous['j_bd']-value['j_bd'])<=1e-8 and
                                 all(a['plan_hashes']==b['plan_hashes'] for a,b in zip(previous['series'],value['series'])))
                        decision=gate.consider(initial_validation,value,cycle+1,effective,plan_changed,plateau=plateau)
                        value['gate']=decision
                        if decision['advance']:gate.observer_entry=[v['prune_hashes'] for v in value['series']]
                        if decision['improved']:save_checkpoint(root/f'stage{stage}_best.pth',payload())
                        if admissible(initial_validation,value) and value['j_bd']<best_validation['j_bd']-1e-8:
                            best_validation=value;save_checkpoint(root/'best.pth',payload())
                        set_stage(gate.stage)
                        if decision['advance']:
                            # The newly entered stage starts with the accepted weights;
                            # do not leave its checkpoint absent until another improvement.
                            save_checkpoint(root/f'stage{gate.stage}_best.pth',payload())
                    else:
                        gate.confirmation_count=0;gate.confirmation_cycle=cycle+1
                        value['gate']=dict(improved=False,advance=False,reason='invalid_development_curve_resets_confirmations')
                    save_checkpoint(root/'latest.pth',payload())
                atomic_json(root/'history.json',records);atomic_json(root/'validation_history.json',validations)
                if a.checkpoint_every and (cycle+1)%a.checkpoint_every==0:
                    save_checkpoint(root/f'curve_{cycle+1:06d}.pth',payload())
                save_csv(root/'curves.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in records])
                save_csv(root/'validation.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in validations])
                render(root,records,validations)
                print('CURVE_DONE',cycle+1,record['d1'],record['d2'],'stage',stage,'updated',record['updated'],flush=True)
            atomic_json(root/'qualification.json',dict(formal_go=False,reason='Report43 requires independent greedy development improvement and formal backend qualification; completion alone is insufficient',stage=asdict(gate)))
        finally:
            try:
                if 'preview' in locals() and hasattr(preview,'close'):preview.close()
            finally:corpus.close()


@preserve_rng
def render(root,records,validations):
    from .full_monitor import render as plot
    try:plot(root,records,validations)
    except Exception:
        import traceback
        with (Path(root)/'plot_errors.log').open('a') as stream:stream.write(traceback.format_exc()+'\n')
        print('PLOT_ERROR: details retained in plot_errors.log; previous verified PNGs kept',flush=True)


if __name__=='__main__':main()
