"""Inherited Actual joint loss, with guarded Native-only reuse and one output Plan."""
import hashlib
from pathlib import Path
import numpy as np
from experiments.route11.inherited_training import update as legacy_update
from experiments.route11.runtime import install_deferred_measurements
from experiments.route9.fast_environment import digest
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_joint.common import read_json
from experiments.route9_count_joint.collect import signature
from experiments.route9.array_ops import unique_rows


def install_reuse(env):
    if getattr(env,'route12_native_only_reuse',False):return
    install_deferred_measurements(env)
    previous=env.encode
    env.native_only_cache_hits=0
    def encode(points):
        if env.deferred_quality:
            key=digest(points)
            relative=Path('actual_cache')/env.worker.contract/env.entry['source_sha256']/str(env.v)/key/'native_only/row.json'
            for root in getattr(env,'caches',()):
                path=Path(root)/relative
                if not path.is_file():continue
                row=read_json(path)
                if row['native_contract']!=env.worker.contract or row['voxel_size']!=env.v or digest(get_grid(row))!=key:
                    raise ValueError('Native-only cache identity mismatch')
                sig=signature(row)
                if sig['counts']!=[len(points),len(unique_rows(points//2))]:
                    raise ValueError('Native-only cache counts mismatch')
                env.native_only_cache_hits+=1;env.reused_calls+=1
                return row
        return previous(points)
    env.encode=encode;env.route12_native_only_reuse=True


def update(model,opts,corpus,preview,name,q,seed,cfg,rng,bank,step):
    env=corpus.environment(name)
    install_reuse(env)
    env.last_observation_profile=dict(observation_forward_seconds=0.,observation_compile_seconds=0.,
                                      observation_native_seconds=0.,observation_total_seconds=0.)
    before=env.native_only_cache_hits
    result=legacy_update(model,opts,corpus,preview,name,q,seed,cfg,rng,bank,step)
    state=corpus.last_state
    plan=state.first_plan
    if result['second_selected']:
        if len(state.space.compiled)!=1:raise RuntimeError('Sampled Plan identity is ambiguous')
        plan=next(iter(state.space.compiled.values()))
    output=plan.apply(state.original)
    if [len(output),len(unique_rows(output//2))]!=state.sig['counts']:
        raise RuntimeError('Output Plan and measured counts disagree')
    result.update(output_plan_applications=1,final_plan_remove=len(plan.remove),final_plan_add=len(plan.add),
                  final_plan_sha256=hashlib.sha256(plan.remove.tobytes()+plan.add.tobytes()).hexdigest(),
                  native_only_cache_hits=env.native_only_cache_hits-before)
    result.update(getattr(env,'last_observation_profile',{}))
    return result
