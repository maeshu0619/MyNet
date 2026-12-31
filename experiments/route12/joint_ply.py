"""Unregistered PLY inference adapter. No target normals, PSNR or RD teachers."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import torch
from experiments.route8.adapter import entry
from experiments.route8.frame import Frame
from experiments.route9_integrated.run import Environment
from experiments.route9.fast_environment import digest
from experiments.route9.run import atomic_json
from utils.bdrate.io import write_geometry
from .joint_trace import JointDraw
from .shared_policy import completed_plan


def native_output(env,points,width):
    env.v=width
    if hasattr(env,'deferred_quality'):env.deferred_quality=True
    return env.encode(points)


def infer(corpus,preview,model,source,width,peak,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    e=entry(Path(source).resolve(),'custom',Path(source).stem,'inference',peak)
    e['voxels']=[width]
    folder=output/'observations';frame=Frame(folder,e,evaluate_quality=False)
    try:frame.prepare();base=frame.base
    finally:frame.close()
    record=dict(entry=e,folder=str(folder),reuse=None);name=e['id']
    # FrozenFrame reads only the newly created unedited baseline. No historical Plan.
    with patch('experiments.route9_precision.study.CachedMetric',return_value=SimpleNamespace(signature={})): 
        env=Environment(corpus.root,record,corpus.worker,corpus.budget)
    env.quality=False;env.metric=None;env.metric_key=hashlib.sha256(b'{}').hexdigest();env.caches=()
    env.observer_context={r['voxel_size']:r['actual']['native_context'] for r in base}
    env.ready=True;env.frame.inputs=lambda q:corpus.observation(env,q)
    corpus.records[name]=record;corpus.curves[name]=base;corpus.envs.items[name]=env
    with torch.no_grad():
        root,anchor,info=model.first_forward(env,width,JointDraw(None,0.,1.,False))
        state=corpus.state_from(name,width,42,root,anchor)
        options,choice=model.second_forward(corpus,preview,state)
        plan=completed_plan(state,choice);points=plan.apply(state.original)
        write_geometry(output/'edited_integer.ply',points)
        row=native_output(env,points,width)
    atomic_json(output/'result.json',dict(input=str(source),width=width,peak=peak,teacher_used=False,
        geometry_reference='input geometry only; no quality measurement',first=info,chosen=choice['id'] if choice else 'Keep',
        remove=plan.remove.tolist(),add=plan.add.tolist(),bits=row['bits'],actual=row['actual']))
    return row
