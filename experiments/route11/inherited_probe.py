"""Compare proposal quality with identical sampling and Actual budgets."""

import numpy as np
import torch

from experiments.route9.run import atomic_json
from experiments.route10.proposal import Decision

from .inherited_policy import Decisions
from .inherited_training import outcome


@torch.no_grad()
def compare(model, initial_weights, corpus, preview, names, widths, seeds, path):
    trained = {k: v.clone() for k, v in model.state_dict().items()}
    details = []
    for label, weights in (("initial", initial_weights), ("updated", trained)):
        model.load_state_dict(weights, strict=True)
        if "observation" in model.first:
            corpus.refresh_observer()
        for name in names:
            for q in sorted(set(widths) & set(corpus.records[name]["entry"]["voxels"])):
                for seed in seeds:
                    with torch.random.fork_rng(devices=[]):
                        torch.manual_seed(seed)
                        rng = torch.Generator().manual_seed(seed)
                        e = corpus.environment(name)
                        root, anchor, first = model.first_forward(e, q, Decisions(rng, .18, 1.25, True))
                        state = corpus.state_from(name, q, 247, root, anchor)
                        a = outcome(state, anchor)
                        d = Decision(model.second["actor"], rng, .18, 1.25)
                        plan = state.actions().propose(d, allow_keep=False)
                        if plan is None:
                            continue
                        points, edit, x = plan
                        key = corpus.space_digest(state, points)
                        feature = preview.features(state, points, key)
                        row, _, _ = corpus.measure(state, points, feature)
                        val = outcome(state, row)
                        axes = [val[k] - a[k] for k in ("d1_cost", "d2_cost")]
                        details.append(dict(model=label, series=name, q=q, seed=seed, id=key,
                                            first=first["selected"]["family"], plan=edit,
                                            first_rd=a["measured_rd"], final_rd=val["measured_rd"],
                                            axes=axes, both_improve=max(axes) < 0,
                                            probability=float(torch.stack(d.logp).sum().exp()),
                                            predicted=model.second["scorer"](feature, x).tolist()))
    summary = {}
    for label in ("initial", "updated"):
        rows = [r for r in details if r["model"] == label]
        summary[label] = dict(count=len(rows), positive=sum(r["both_improve"] for r in rows),
                              first_mean=float(np.mean([r["first_rd"] for r in rows])) if rows else None,
                              final_mean=float(np.mean([r["final_rd"] for r in rows])) if rows else None)
    atomic_json(path, dict(summary=summary, points=details))
