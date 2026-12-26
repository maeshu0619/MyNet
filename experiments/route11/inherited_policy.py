"""The Route10 policies and their original edit operators, with sampled decisions."""


import copy

import torch
from torch import nn

from experiments.route9.sampling import choose as root_choice, root_distribution
from experiments.route9_joint.common import SETTINGS
from experiments.route9_precision.edits import Edits, identity
from experiments.route9_precision.learner import select
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_selector.candidates import SUPPORTED, ViewFeatures
from experiments.route9_selector.train import MARGIN as SELECTOR_MARGIN
from experiments.route9_toprefine.actual import order_rows
from experiments.route9_toprefine.candidates import CandidateSet, MARGIN as FINE_MARGIN
from experiments.route9_toprefine.model import GATE, choose as choose_top
from experiments.route10.evaluation import candidates, choose
from experiments.route10.preview import Scorer
from experiments.route10.proposal import Actor, Decision


class Decisions:
    """Samples from the distribution whose log probability is used for learning."""

    def __init__(self, rng, epsilon, temperature, learn):
        self.rng, self.epsilon, self.temperature = rng, epsilon, temperature
        self.learn = learn
        self.logp, self.audit = [], []

    def pick(self, name, logits):
        if self.learn:
            p = (1 - self.epsilon) * (logits / self.temperature).softmax(0)
            p = p + self.epsilon / len(p)
            index = int(torch.multinomial(p.detach(), 1, generator=self.rng))
            term = p[index].log()
            if term.requires_grad and len(p) > 1:
                self.logp.append(term)
            self.audit.append(dict(head=name, count=len(p), index=index,
                                   probability=float(p[index].detach())))
            return index
        best = int(logits.argmax())
        self.audit.append(dict(head=name, count=len(logits), index=best))
        return best


class Dispersed:
    """Sample the existing dispersed-prune value table at its original call site."""

    def __init__(self, model, decisions):
        self.model, self.decisions = model, decisions

    def scores(self, x):
        with torch.set_grad_enabled(self.decisions.learn):
            logits = self.model.scores(x)
            index = self.decisions.pick("dispersed_prune", logits)
        # Edits consumes an argmax and gets exactly the sampled index.
        return torch.nn.functional.one_hot(torch.tensor(index), len(logits))


def refinement(pool, model, draw):
    edits = pool.edits
    if not draw.learn:
        return select(model, edits, "fine_plus", FINE_MARGIN)[0]
    rows = list(edits.generate("fine_plus"))
    if len(rows) == 1:
        return edits.anchor
    logits = model.utility(torch.from_numpy(edits.encode(rows)))
    margins = logits.new_full(logits.shape, FINE_MARGIN)
    margins[0] = 0.
    j = draw.pick("fine", logits - margins)
    focused = rows[j]
    if not j or not focused.get("scope") or focused.get("variant") in ("add", "count"):
        return focused
    visited = {identity(r) for r in rows}
    extra = [r for r in edits.generate("fine_plus", around=focused) if identity(r) not in visited]
    if not extra:
        return focused
    logits = torch.cat((logits[j:j+1], model.utility(torch.from_numpy(edits.encode(extra)))))
    return [focused, *extra][draw.pick("fine_neighborhood", logits)]


def group_pool(env, models, draw):
    ref = models.foundation
    if not draw.learn:
        return CandidateSet(env, ref.config["structural_budget"], ref.prune, ref.fine)
    pool = CandidateSet.__new__(CandidateSet)
    pool.edits = Edits(env, ref.config["structural_budget"], Dispersed(ref.prune, draw))
    pool.protected = ref.fine
    selected = refinement(pool, ref.fine, draw)
    pool.anchor = dict(selected, variant=selected.get("variant", "anchor"))
    pool.rows, pool.geometry, pool._backup = [], {}, None
    return pool


def top_decision(pool, model, trial, draw):
    if not draw.learn:
        return choose_top(pool, model, *trial)[0]
    rich, parent_moves = (*trial, False)[:2]
    rows = pool.generate(rich, parent_moves)
    if not rich and len(rows) > 1:
        pool.backup_geometry()
    x = pool.encode(rows)
    ids = [i for i in order_rows(rows, x) if rich or rows[i]["proposer"] == "existing"]
    ids = ids[:9] if rich else ids[:3]
    if not ids:
        return pool.anchor
    score = -model(torch.from_numpy(x[ids])).amax(1)
    logits = torch.cat((score.new_tensor([getattr(model, "gate", GATE)]), score))
    return [pool.anchor, *(rows[i] for i in ids)][draw.pick("top", logits)]


class LocalProposals:
    """Run the original Where/Amount/Layout policy inside the original shortlist."""

    def __init__(self, actor, draw):
        self.actor, self.draw = actor, draw

    def propose(self, view, start, settings, rank):
        if not self.draw.learn or rank > 0:
            return self.actor.propose(view, start, settings, rank)
        settings = dict(settings, epsilon=self.draw.epsilon, temperature=self.draw.temperature)
        row, parts, audit = self.actor.propose(view, start, settings)
        if parts:
            self.draw.logp.append(torch.stack(tuple(parts.values())).sum())
        self.draw.audit.append(dict(head="local_proposal", **audit))
        return row, parts, audit


def select_first(pool, start, selector, draw):
    view = ViewFeatures(pool, start)
    try:
        rows = view.shortlist(LocalProposals(selector.actor, draw))
        if not rows:
            return start, []
        values, _ = selector.model(view.vectors(rows))
        gains = -(values + values.new_tensor(selector.offset)).amax(1)
        if not torch.isfinite(gains).all():
            return start, rows
        logits = torch.cat((gains.new_tensor([SELECTOR_MARGIN]), gains))
        return [start, *rows][draw.pick("first_selector", logits)], rows
    finally:
        view.close()


class Models(nn.Module):
    def __init__(self, corpus, weights, learn_observer=False):
        super().__init__()
        self.foundation = corpus.foundation
        self.selector = corpus.selector
        self.first = nn.ModuleDict({
            "root": self.foundation.root.root,
            "prune": self.foundation.prune,
            "fine": self.foundation.fine,
            "top": self.foundation.top,
            "local_actor": self.selector.actor,
            "selector": self.selector.model,
        })
        if learn_observer:
            from models.route6.model import configure_finetuning

            self.first["observation"] = corpus.load_observer()
            configure_finetuning(self.first["observation"])
        # The tuple keeps the immutable reference outside trainable/checkpoint
        # modules. It is reconstructed from the protected initial Root weights.
        self.reference_root = (copy.deepcopy(self.first["root"]).eval().requires_grad_(False),)
        self.second = nn.ModuleDict({"actor": Actor(), "scorer": Scorer()})
        for name, model in self.second.items():
            model.load_state_dict(weights[name], strict=True)
        self.eval()

    def first_forward(self, env, q, draw):
        r = self.foundation
        env.prepare(q)
        settings = dict(SETTINGS, temperature=SETTINGS["temperature"] * draw.temperature,
                        epsilon=draw.epsilon) if draw.learn else SETTINGS
        # Root is already a Family × conditional categorical in the old code.
        action, info, audit = root_choice(r.root, env, 0, r.config, settings,
                                          r.config["structural_budget"], not draw.learn)
        self.root_kl = None
        if draw.learn:
            draw.logp.append(info["logp"])
            if getattr(draw, "anchor", False):
                current = root_distribution(r.root, env.inp, env.entry, settings)[5]
                with torch.no_grad():
                    reference = root_distribution(self.reference_root[0], env.inp, env.entry, settings)[5]
                self.root_kl = (reference * (reference.clamp_min(1e-30).log()
                                           - current.clamp_min(1e-30).log())).sum()
        root, done = env.transition(action, root=True)
        root_action = audit["action"]
        root_info = dict(root=root_action, root_family_probability=audit["family_probability"],
                         root_probability=float(info["logp"].detach().exp()))
        if done or q < 1.25:
            return root, root, dict(**root_info, shortlist=[], selected={"family": "Stop"})
        pool = group_pool(env, self, draw)
        selected = top_decision(pool, r.top, r.trial[3:], draw) if q <= 1.75 else pool.anchor
        shortlist = []
        if q in SUPPORTED:
            selected, shortlist = select_first(pool, selected, self.selector, draw)
        anchor = execute(env, snapshot(env), selected)
        return root, anchor, dict(**root_info, shortlist=shortlist, selected=selected)

    def second_forward(self, corpus, preview, state):
        rows = candidates(corpus, preview, state, self.second["actor"])
        return rows, choose(rows, self.second["scorer"])
