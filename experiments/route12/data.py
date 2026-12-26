"""Unedited input and the Route10 second-stage policy, without first-stage models."""
from collections import OrderedDict
from pathlib import Path
import time

from experiments.route10.data import Corpus as Original, State as OriginalState, SOURCE
from .proposal import Space
from experiments.route10.unified_replay import formal_records, grid
from experiments.route9_allseries.baseline import ROLE
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.run import Budget
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_rd_explore.run import CACHE
from experiments.route9_count_joint.collect import signature
from utils.bdrate.io import write_geometry
import numpy as np


class State(OriginalState):
    def actions(self):
        if self.space is None:
            with np.load(self.anchor["actual"]["native_context"]) as f:
                self.space = Space(grid(self.anchor), grid(self.anchor),
                    (f["coords"], f["probability"]), np.asarray(self.sig["origin"]),
                    self.q, self.anchor["bits"], self.rng_seed, expanded=self.expanded, amounts=self.amounts, restore_radius=self.restore_radius)
        return self.space


class Corpus(Original):
    def __init__(self, root, budget, expanded=False, reuse=(), inspection=False, amounts=(1,2,4), restore_radius=3.):
        self.root, self.states, self.hits = root, OrderedDict(), 0
        self.expanded = expanded
        self.amounts, self.restore_radius = tuple(amounts), restore_radius
        records = read_json(SOURCE/"cohort.json")["records"]
        self.groups = {g:{n:r for n,r in records.items() if ROLE[n]==g}
                       for g in ("train","internal","calibration")}
        self.records = dict(records)
        self.formal = {}
        for group, items in formal_records().items():
            self.formal[group] = [f"{group}/{n}" for n in items]
            self.records.update({f"{group}/{n}":r for n,r in items.items()})
        self.budget = Budget(root/"actual_budget.json", budget)
        if inspection:
            from types import SimpleNamespace
            self.worker=SimpleNamespace(contract="inspection_only",close=lambda:None)
        else:
            self.worker = worker_for(root/f"native_{time.time_ns()}")
        self.envs = Environments(root, self.worker, self.budget, (*reuse,*CACHE,SOURCE))
        self.envs.keep = 3

    def curve(self, name):
        folder=SOURCE/"baselines"/name
        if folder.is_dir():
            return [read_json(folder/str(q)/"baseline.json")["native"]
                    for q in self.records[name]["entry"]["voxels"]]
        return baseline_rows(self.records[name])

    def state(self, name, q, seed):
        key=(name,q,seed)
        if key not in self.states:
            native=next(r for r in self.curve(name) if r["voxel_size"]==q)
            if not native.get("grid"):
                native=dict(native)
                target=self.root/"inputs"/self.records[name]["entry"]["source_sha256"]/str(q)/"grid.ply"
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():
                    write_geometry(target,grid(native,self.records[name]))
                native["grid"]=str(target)
            state=State(name,self.records[name],q,dict(anchor=native,root=native),
                        self.curve(name),seed)
            state.expanded=self.expanded
            state.amounts, state.restore_radius=self.amounts, self.restore_radius
            self.states[key]=state
            if len(self.states)>4:self.states.popitem(last=False)
        return self.states[key]
