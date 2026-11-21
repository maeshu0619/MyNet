"""Matched production training with timing only; independent output/checkpoints.

The optional child entry instruments the existing persistent worker in this
experiment only. No extra backward or replacement of the objective is used.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import importlib.abc
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def install_sources(source,child=False):
    source=Path(source)
    class Snapshot(importlib.abc.MetaPathFinder,importlib.abc.Loader):
        def relative(self,name):
            if child and name in ('conditional_codec','autonomous_codec_context'):
                return Path('models/utils/loss')/(name+'.py'),False
            if child and not name.startswith('utils.bdrate'):
                return None,False
            p=Path(*name.split('.'))
            if (source/p/'__init__.py').is_file():return p/'__init__.py',True
            if (source/p.with_suffix('.py')).is_file():return p.with_suffix('.py'),False
            return None,False
        def find_spec(self,fullname,path=None,target=None):
            relative,package=self.relative(fullname)
            if relative is None:return None
            return importlib.util.spec_from_loader(fullname,self,is_package=package)
        def create_module(self,spec):return None
        def exec_module(self,module):
            relative,package=self.relative(module.__name__)
            module.__file__=str(ROOT/relative)
            if package:module.__path__=[str((ROOT/relative).parent)]
            exec(compile((source/relative).read_text(),str(ROOT/relative),'exec'),module.__dict__)
    sys.meta_path.insert(0,Snapshot())


def native_worker():
    if len(sys.argv)>3 and sys.argv[2]=='--source-root':
        install_sources(sys.argv[3],child=True)
        del sys.argv[2:4]
    import importlib.util
    lossdir=ROOT/'models/utils/loss'
    sys.path.insert(0,str(lossdir))
    import conditional_codec
    import utils.bdrate.learned_worker as learned
    original=conditional_codec.encode_condition
    codec=learned.sparsepcgc
    timings={}
    def timed_codec(*a,**kw):
        start=time.perf_counter()
        try:return codec(*a,**kw)
        finally:timings['codec_wrapper']=time.perf_counter()-start
    learned.sparsepcgc=timed_codec
    def observe(encoder,request):
        if not getattr(encoder,'_speed_probe_installed',False):
            for module,names in ((encoder.coder.basic_coder,('load_data','encode','decode','pack_bitstream','unpack_bitstream')),
                                 (encoder.coder,('downscale','upscale'))):
                for name in names:
                    method=getattr(module,name)
                    def measured(*a,_method=method,_name=name,**kw):
                        start=time.perf_counter()
                        try:return _method(*a,**kw)
                        finally:timings[_name]=timings.get(_name,0.)+time.perf_counter()-start
                    setattr(module,name,measured)
            encoder._speed_probe_installed=True
        timings.clear();start=time.perf_counter()
        result=original(encoder,request)
        record=dict(condition=request['conditional_point'],gt=bool(request.get('native_context_output')),
                    total=time.perf_counter()-start,parts=dict(timings))
        print('NATIVE_SPEED_PROFILE '+json.dumps(record),file=sys.stderr,flush=True)
        return result
    conditional_codec.encode_condition=observe
    spec=importlib.util.spec_from_file_location('speed_probe_native_worker',lossdir/'sparsepcgc_teacher_worker.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.argv=[str(lossdir/'sparsepcgc_teacher_worker.py')]+sys.argv[2:]
    raise SystemExit(module.main())


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=6)
    parser.add_argument('--seed-cache',type=Path)
    parser.add_argument('--main-route',action='store_true')
    parser.add_argument('--source-root',type=Path)
    parser.add_argument('--deterministic',action='store_true')
    parser.add_argument('--disable-validation',action='store_true',help='Isolated timing only; no change to production validation defaults')
    parser.add_argument('--detailed-timing',action='store_true')
    parser.add_argument('--head-chunk',type=int)
    parser.add_argument('--value-fit',choices=['components','head_total'])
    parser.add_argument('--metric-threads',type=int)
    parser.add_argument('--teacher-device',choices=['cuda','cpu','auto'])
    parser.add_argument('--memory-children',action='store_true')
    parser.add_argument('--pruned-capture',action='store_true',help='Experiment: omit discarded upstream gradients during policy capture')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    if args.source_root:install_sources(args.source_root)
    if args.seed_cache:
        import shutil
        shutil.copytree(args.seed_cache,args.out/'cache')
    import torch
    import train as training
    if args.pruned_capture:
        from models.utils.training.train_runtime import joint_policy_parameters,retained_joint_decision_tensors
        capture=training.capture_joint_policy_gradients
        def restricted_capture(objective,model):
            requested=list(dict((id(p),p) for p in joint_policy_parameters(model)+retained_joint_decision_tensors(model)).values())
            backward=torch.Tensor.backward
            def only_requested(tensor,*a,**kw):
                if tensor is objective:kw['inputs']=requested
                return backward(tensor,*a,**kw)
            torch.Tensor.backward=only_requested
            try:return capture(objective,model)
            finally:torch.Tensor.backward=backward
        training.capture_joint_policy_gradients=restricted_capture
    from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
    worker_args=_SparsePCGCActualEncoder._worker_args
    def command(self):
        result,root=worker_args(self)
        index=next(i for i,s in enumerate(result) if s.endswith('sparsepcgc_teacher_worker.py'))
        result[index:index+1]=[str(Path(__file__).resolve()),'--native-worker']
        if args.source_root:
            result[index+2:index+2]=['--source-root',str(args.source_root)]
        return result,root
    _SparsePCGCActualEncoder._worker_args=command
    original=training.train
    def run(model,config,loss,writer,plot,notifier=None):
        timings={}
        memory=[]
        if args.memory_children:
            def probe(name):
                def hook(*unused):
                    memory.append(dict(step=int(getattr(config,'_global_train_step',-1)),component=name,
                        allocated=torch.cuda.memory_allocated()/2**20,peak=torch.cuda.max_memory_allocated()/2**20))
                return hook
            for name,module in model.named_children():
                module.register_forward_pre_hook(probe(name+':before'))
                module.register_forward_hook(probe(name+':after'))
            for name in ('_build_node_voxel_input','_point_transformer_features_for_nodes'):
                original_method=getattr(model,name)
                def measured_method(*a,_method=original_method,_name=name,**kw):
                    probe(_name+':before')()
                    try:return _method(*a,**kw)
                    finally:probe(_name+':after')()
                setattr(model,name,measured_method)
        def wrap(owner,name,synchronize=False):
            method=getattr(owner,name)
            def measured(*a,**kw):
                if synchronize:torch.cuda.synchronize()
                start=time.perf_counter()
                try:return method(*a,**kw)
                finally:
                    if synchronize:torch.cuda.synchronize()
                    step=int(getattr(config,'_global_train_step',-1))
                    record=timings.setdefault(step,{})
                    record[name]=record.get(name,0.)+time.perf_counter()-start
                    record[name+'_cuda_allocated_mib']=torch.cuda.memory_allocated()/2**20
                    record[name+'_cuda_peak_mib']=torch.cuda.max_memory_allocated()/2**20
            setattr(owner,name,measured)
        wrap(model,'forward',True)
        if model.compression_condition_adapter is not None:
            wrap(model.compression_condition_adapter,'forward',True)
        # The adapter's inclusive time is part of Network.forward, recorded
        # separately below with a distinct key to avoid double counting.
        if model.compression_condition_adapter is not None:
            adapter=model.compression_condition_adapter.forward
            def adapted(*a,**kw):
                start=time.perf_counter()
                try:return adapter(*a,**kw)
                finally:
                    step=int(getattr(config,'_global_train_step',-1))
                    record=timings.setdefault(step,{})
                    record['condition_adapter']=record.get('condition_adapter',0.)+time.perf_counter()-start
                    record['correspondence_cache_hit']=getattr(model.compression_condition_adapter,'last_correspondence_cache_hit',None)
            model.compression_condition_adapter.forward=adapted
        for name in ('_encode_actual_batch','get_geometry_loss','get_compression_loss'):
            wrap(loss,name)
        if args.detailed_timing:
            for name in ('_build_soft_compression_features','_sparsepcgc_aux_feature_terms'):
                wrap(loss,name,True)
        adam=torch.optim.Adam.step
        ids={id(p) for p in model.parameters()}
        def step(optimizer,*a,**kw):
            is_model=any(id(p) in ids for group in optimizer.param_groups for p in group['params'])
            result=adam(optimizer,*a,**kw)
            if is_model:
                index=int(config._global_train_step)
                state=dict(model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                           optimizer=optimizer.state_dict(),
                           surrogate={k:v.detach().cpu().clone() for k,v in loss.compression_surrogate.state_dict().items()})
                torch.save(state,args.out/('step_%02d.pth'%index))
            return result
        torch.optim.Adam.step=step
        try:return original(model,config,loss,writer,plot,notifier=notifier)
        finally:
            torch.optim.Adam.step=adam
            (args.out/'timings.json').write_text(json.dumps(timings,indent=2))
            if args.memory_children:(args.out/'memory_children.json').write_text(json.dumps(memory,indent=2))
    training.train=run
    argv=['train.py','--test_route',str(not args.main_route),'--dataname','8i','--max_train_steps',str(args.steps),
          '--log_root',str(args.out/'log'),'--out_path',str(args.out/'checkpoints'),
          '--surrogate_pretrained_root',str(args.out/'surrogate_registry'),'--mail_notify','false']
    if args.deterministic:argv+=['--deterministic','true','--use_tf32','false']
    if args.disable_validation:argv+=['--train_full_cloud_val_frames','0']
    if args.detailed_timing:argv+=['--debug_timing','true','--profile_interval','1']
    if args.head_chunk is not None:argv+=['--full_cloud_head_chunk_size',str(args.head_chunk)]
    if args.value_fit is not None:argv+=['--conditional_value_rate_fit',args.value_fit]
    if args.metric_threads is not None:argv+=['--conditional_rd_metric_threads',str(args.metric_threads)]
    if args.teacher_device is not None:argv+=['--sparsepcgc_device',args.teacher_device]
    for flag,folder in [('point_transformer_feature_disk_cache_dir','features'),
        ('sparsepcgc_actual_gt_disk_cache_dir','actual_gt'),('exact_teacher_cache_root','exact'),
        ('heuristic_guidance_online_cache_dir','online'),('heuristic_guidance_tensor_disk_cache_dir','tensors'),
        ('structure_fixed_disk_cache_dir','structure'),('surrogate_pretrain_cache_dir','surrogate'),('sparsepcgc_tmp_dir','tmp')]:
        argv+=['--'+flag,str(args.out/'cache'/folder)]
    (args.out/'command.json').write_text(json.dumps(argv,indent=2));sys.argv=argv
    os.chdir(ROOT);training.main()


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--native-worker':native_worker()
    else:main()
