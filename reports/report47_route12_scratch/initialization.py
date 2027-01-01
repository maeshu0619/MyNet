"""Fresh constructors for the existing Route12 architecture, before any action.

Historical Corpus assets still supply dataset/Codec/search metadata. Their
learned weights and calibrations are discarded, not used as targets or teachers.
"""
import copy
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from models.route6.model import configuration
from models.network import Network
from experiments.route9_refine.policy import SplitPolicy
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker
from experiments.route9_toprefine.model import DeltaHead, GATE
from experiments.route9_stability.proposal import Proposer
from experiments.route9_selector.train import Head
from experiments.route10.preview import Scorer
from experiments.route12.adaptive_actor import ContextActor
from experiments.route12.shared_policy import Models


def state_hash(module):
    md = hashlib.sha256()
    for name, value in module.state_dict().items():
        md.update(name.encode())
        md.update(str((value.dtype, tuple(value.shape))).encode())
        md.update(value.detach().cpu().contiguous().numpy().tobytes())
    return md.hexdigest()


def same_state_tensor(a, b):
    """Exact state preservation, including a constructor's unused NaN sentinel.

    No tolerance for finite weights; a new NaN or changed NaN position fails.
    """
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    if a.is_floating_point() or a.is_complex():
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    return torch.equal(a, b)


def fresh_observer(corpus, seed):
    if corpus.observer is None:
        args = configuration(corpus.root / 'observation_model', 'cpu')
        args.route6_allow_adjust = True
        args._global_train_step = 0
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 104729)
            corpus.observer = Network(args, None).eval().requires_grad_(False)
    return corpus.observer


class FreshModels(Models):
    def __init__(self, corpus, seed):
        # Do not call the inherited constructor that loads second-stage weights.
        nn.Module.__init__(self)
        self.foundation, self.selector = corpus.foundation, corpus.selector
        spec = self.selector.model.spec  # Architecture string only, never scale/offset.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 130363)
            self.foundation.root = SplitPolicy(None)
            self.foundation.prune = ValuePolicy()
            self.foundation.fine = Ranker()
            self.foundation.top = DeltaHead()
            self.foundation.top.gate = GATE  # Published algorithm default, not fitted gate.
            self.selector.actor = Proposer()
            self.selector.model = Head(spec)
            self.selector.offset = [0., 0.]  # Discard learned calibration.
            self.selector.actor_meta = dict(initialization='fresh constructor', seed=seed + 130363)
            self.first = nn.ModuleDict(dict(root=self.foundation.root.root,
                prune=self.foundation.prune, fine=self.foundation.fine, top=self.foundation.top,
                local_actor=self.selector.actor, selector=self.selector.model))
            self.second = nn.ModuleDict(dict(actor=ContextActor(), scorer=Scorer()))
        self.reference_root = (copy.deepcopy(self.first['root']).eval().requires_grad_(False),)
        # The existing read-only diagnostic must compare against OUR random
        # initial Scorer, rather than loading the historical Route10 Scorer.
        self._report44_scorer_reference = (copy.deepcopy(self.second['scorer']).eval().requires_grad_(False),)
        self.eval()


def receipt(model, observer, seed):
    return dict(initialization='fresh constructors; no pretrained preprocessing weights', seed=seed,
        editing_parameters=sum(p.numel() for p in model.parameters()),
        observer_parameters=sum(p.numel() for p in observer.parameters()),
        model_sha256=state_hash(model), observer_sha256=state_hash(observer),
        module_sha256={stage + '.' + name: state_hash(module)
                       for stage in ('first', 'second') for name, module in getattr(model, stage).items()},
        selector_offset=list(model.selector.offset), top_gate=model.foundation.top.gate,
        historical_dependencies='Corpus metadata, architecture, fixed rules and frozen Codec remain inherited; '
        'legacy Corpus construction loads temporary models that are replaced before any Forward.',
        teacher='none; reference KL/diagnostics use the fresh initial policy, never a historical best')


def save_receipt(path, value):
    from experiments.route9.run import atomic_json
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError('Fresh initialization receipt mismatch on resume')
    else:
        atomic_json(path, value)
