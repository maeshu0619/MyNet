"""Warm-start from a bounded Actual search on training inputs."""

import ast
import csv
import hashlib
import math

import numpy as np
import torch

from .policy import Draw
from .run import axis_loss, rd_axes


def fit(path, model, corpus, rng, cfg):
    # The bank records parameter choices and Actual scores. The Editor regenerates
    # every plan, including the no-edit comparator, from the quantized input.
    groups = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            series = row["name"]
            if series not in corpus.groups["train"] or cfg["series"] and series not in cfg["series"]:
                continue
            q = float(row["q"])
            if q not in cfg["widths"]:
                continue
            decisions = ast.literal_eval(row["trace"])
            cost = float(row["rd"])
            if not decisions or not math.isfinite(cost) or any(not a["applied"] for a in decisions):
                continue
            if any(a["family"] not in ("Prune", "Spread", "Count", "Joint") for a in decisions):
                continue
            score = (decisions, cost, int(row["bits"]))
            groups.setdefault((series, q), []).append(score)
    if not groups:
        raise ValueError("No eligible Actual candidates in the bootstrap bank")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    history = []
    archive = {}
    axis_targets = {}
    for epoch in range(8):
        for (series,q), records in groups.items():
            state = corpus.state("train", series, q)
            editor = state.actions
            features = [editor.feature()]
            costs = [0.]
            axes = [[0., 0.]]
            actor = torch.tensor(0.)
            memory = archive.setdefault(f"{series}/{q}", dict(ema=0., seen={}))
            for index, (trace, rd, bits) in enumerate(records):
                if len(trace) > cfg["stages"]:
                    continue
                required = trace + ([{"family":"Stop"}] if len(trace)<cfg["stages"] else [])
                plan = editor.build(Draw(model, rng, greedy=True), cfg["stages"], forced=required,
                                    joint=cfg.get("joint",False))
                if plan.trace != trace:
                    raise ValueError("Search plan could not be reproduced by the current editor")
                if epoch == 0:
                    measured = corpus.measure(state, plan.points)
                    if measured["bits"] != bits:
                        raise ValueError("Bootstrap Actual stream length does not match")
                    from experiments.route10.unified_run import rd_terms
                    if not np.isclose(rd_terms(state.anchor, measured, cfg["objective"])["rd"], rd, atol=1e-8):
                        raise ValueError("Bootstrap Actual RD does not match the current contract")
                    if model.pareto:
                        axis_targets[series,q,index] = rd_axes(state.anchor, measured,
                                                            math.log(bits/state.anchor["bits"]), cfg["objective"])
                    identity = hashlib.sha256(plan.points.tobytes()).hexdigest()
                    if rd < min(memory["seen"].values(), default=0.) and rd < 0:
                        memory["best"] = (required, rd)
                        memory["focus"] = plan.choices
                    memory["seen"][identity] = rd
                features.append(plan.features)
                costs.append(rd)
                if model.pareto:
                    axes.append(axis_targets[series,q,index])
                if rd < 0:
                    actor = actor - min(-100*rd, 3.) * plan.logp/(len(trace)+1)
            pred = model.score(features)
            targets = (-100*pred.new_tensor(costs)).clamp(-5,5)
            scorer = (axis_loss(model, features, list(range(len(axes))), axes) if model.pareto
                      else torch.nn.functional.smooth_l1_loss(pred-pred[0], targets))
            loss = actor/max(1,len(records)) + scorer
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            history.append(dict(epoch=epoch+1, series=series, q=q, loss=float(loss.detach()), samples=len(features)-1))
    return history, archive
