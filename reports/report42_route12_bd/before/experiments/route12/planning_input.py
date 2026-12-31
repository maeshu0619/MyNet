"""Live 42.pth atomic decisions emit a Plan; cached edit coordinates are rejected."""
import hashlib
from collections import OrderedDict
import time
import numpy as np
import torch
from experiments.route11.inherited_input import Corpus as LegacyCorpus,write_grid
from experiments.route11.realization import compose
from experiments.route8.adapter import Reference
from experiments.route9.fast_environment import digest
from experiments.route9.array_ops import unique_rows
from models.route6.model import forward
from models.route7.features import context_features
from utils.bdrate.io import read_vertices,sha256
from .plan import Plan,compile_atomic
from .projected import Space,OriginalGeometry
from experiments.route10.data import State as LegacyState
from experiments.route9_count_joint.collect import signature


def complete_count_metadata(row,points):
    """Normalize legacy baseline rows without altering streams or coordinates."""
    counts=(len(points),len(unique_rows(points//2)),len(unique_rows(points//4)))
    result=dict(row)
    for key,value in zip(('n0','n1','n2'),counts):
        if key in result and result[key]!=value:
            raise ValueError('Actual '+key+' disagrees with the selected integer Plan')
        result[key]=value
    # Validate against the actual side header and total physical bytes, rather
    # than silently trusting reconstructed metadata.
    signature(result)
    return result


class State(LegacyState):
    def actions(self):
        if self.space is None:
            with np.load(self.anchor['actual']['native_context']) as ctx:
                self.space=Space(self.original,self.first_plan,self.root_plan,
                                 (ctx['coords'],ctx['probability']),np.asarray(self.sig['origin']),
                                 self.q,self.anchor['bits'],self.rng_seed,base=self.geometry)
        return self.space

class Corpus(LegacyCorpus):
    def state_from(self,name,q,seed,root,anchor):
        env=self.envs.get(self.records[name])
        def normalize(row,plan):
            missing=any(k not in row.get('actual',{}) for k in ('low','native_context'))
            if missing:
                # Legacy reference rows are not complete Native records. Obtain
                # the canonical record through the existing exact-input cache.
                full=env.encode(plan.apply(env.grid))
                if full['bits']!=row['bits'] or any(sha256(a)!=sha256(b) for a,b in zip(row['actual']['streams'],full['actual']['streams'])):
                    raise ValueError('Legacy baseline and Native physical streams differ')
                return full
            if any(k not in row for k in ('n0','n1','n2')):
                return complete_count_metadata(row,plan.apply(env.grid))
            return row
        same=root is anchor
        anchor=normalize(anchor,env.completed_plan)
        if same:root=anchor
        else:root=normalize(root,env.root_plan)
        state=State(name,self.records[name],q,dict(anchor=anchor,root=root),self.native_curve(name),seed)
        state.original=env.grid
        state.first_plan,state.root_plan=env.completed_plan,env.root_plan
        self.last_state=state
        state.geometry=None
        if q<1.75:return state
        if not hasattr(self,'original_geometry'):self.original_geometry=OrderedDict()
        # Includes ordering, not just occupancy counts; contains no learned features.
        key=(self.records[name]['entry']['source_sha256'],q,tuple(state.sig['origin']),
             hashlib.sha256(np.ascontiguousarray(env.grid).tobytes()).hexdigest())
        cached=self.original_geometry.pop(key,None)
        state.geometry=cached or OriginalGeometry(env.grid)
        self.original_geometry[key]=state.geometry
        if len(self.original_geometry)>4:self.original_geometry.popitem(last=False)
        return state

    def observation(self, env, q):
        observation_started=time.perf_counter()
        base = next(row for row in env.frame.base if row["voxel_size"] == q)
        folder = self.root / "live_inputs" / env.entry["source_sha256"] / str(q)
        folder.mkdir(parents=True, exist_ok=True)
        grid_path = folder / "grid.ply"
        # The old proposal reservoir is seeded by the input PLY's byte hash.
        # At identity quantization it used a link to the original PLY, whose
        # bytes can differ from a freshly written binary PLY of the same rows.
        legacy_input = env.frame.ref.folder / f"v_{q}" / "grid.ply"
        if not grid_path.exists():
            grid = Reference(env.entry, folder).grid(read_vertices(env.entry["source"])[0], q)
            write_grid(grid_path, grid)
        else:
            grid = read_vertices(grid_path)[0]
        forward_input = grid_path
        if legacy_input.is_file() and sha256(legacy_input) != sha256(grid_path):
            if not np.array_equal(read_vertices(legacy_input)[0], grid):
                raise ValueError("Live quantization and the inherited unedited grid differ")
            forward_input = legacy_input
        prune_path = folder / ("prune42.ply" if forward_input == grid_path
                               else f"prune42_{sha256(forward_input)[:16]}.ply")
        sampled = self.observer_draw is not None
        seed, step = self.observer_draw if sampled else (42, 0)
        if sampled or self.observer_version:
            label = f"sample_{step}_{seed}" if sampled else "weights_" + self.observer_version
            prune_path = prune_path.with_name(f"{prune_path.stem}_{label}.ply")
        # State caching is scoped by current observer weights in inputs_ready.
        # Whenever this method is entered, run the Network, never an edit file.
        if True:
            self.load_observer()
            threads, random_state = torch.get_num_threads(), np.random.get_state()
            try:
                torch.set_num_threads(8)
                np.random.seed(seed)
                self.observer.args._global_train_step = step
                with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(sampled):
                    torch.manual_seed(seed)
                    forward_started=time.perf_counter()
                    full, debug, _ = forward(self.observer, grid, forward_input,
                                              env.observer_context[q], q, sampled)
                    forward_seconds=time.perf_counter()-forward_started
                if sampled:
                    lp = debug.get("_joint_policy_log_prob")
                    if lp is None or not lp.requires_grad or not torch.isfinite(lp).all():
                        raise RuntimeError("The old observation policy did not expose a valid sampled log probability")
                    env.observer_logp = lp
                    env.observer_credit = debug["joint_credit_family"]
                actions = [
                    dict(operation=str(a["operation"]),
                         remove_coords=np.asarray(a["remove_coords"], np.int64).reshape(-1, 3).tolist(),
                         add_coords=np.asarray(a["add_coords"], np.int64).reshape(-1, 3).tolist())
                    for a in debug["single_plan_shadow_teacher"]["candidates"]
                ]
                compile_started=time.perf_counter()
                replay, _ = compose(grid, actions)
                if digest(replay) != digest(full):
                    raise RuntimeError("The inherited 42.pth observation does not replay")
                pending=compile_atomic(grid,actions,('Prune',))
                env.observation_plan=pending
                if not hasattr(env,'observation_plans'):env.observation_plans={}
                env.observation_plans[q]=pending
                pruned=pending.apply(grid)
                if getattr(self,'verify_atomic_replay',False):
                    check,_=compose(grid,actions,1.,('Prune',))
                    if not np.array_equal(pruned,check):raise RuntimeError('Observation Plan changed the old atomic algorithm')
                compile_seconds=time.perf_counter()-compile_started
                write_grid(prune_path, pruned)
            finally:
                torch.set_num_threads(threads)
                np.random.set_state(random_state)
        else:
            raise RuntimeError("Live observation Forward is required; cached edit output is not used")
        env.v = q
        # FastEnvironment.prepare reads this same result again by canonical input hash.
        native_started=time.perf_counter()
        row = env.encode(pruned)
        native_seconds=time.perf_counter()-native_started
        low, logits = row["actual"]["low"], row["actual"]["logits"]
        n0, n1 = len(pruned), len(unique_rows(pruned.astype(np.int64) // 2))
        x2 = np.load(low)
        x = context_features(x2, n0, n1, q, grid, np.load(logits)["logits"])
        x[0] = np.log(q / env.entry["nearest_median"])
        env.last_observation_profile=dict(observation_forward_seconds=forward_seconds,
            observation_compile_seconds=compile_seconds,observation_native_seconds=native_seconds,
            observation_total_seconds=time.perf_counter()-observation_started)
        return dict(context=x, grid=str(grid_path), prune_path=str(prune_path),
                    baseline=base, prune=row, low=low, logits=logits,
                    n0=n0, n1=n1, n2=len(x2))
