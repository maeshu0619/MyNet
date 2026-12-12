"""Rootと後続Actorのパラメータを独立化し、初期Forwardを維持する。"""
import copy
import torch
from torch import nn
from models.route9.policy import EditingPolicy


class SplitPolicy(nn.Module):
    def __init__(self, checkpoint, freeze_root=False, coverage=False):
        super().__init__()
        original = EditingPolicy()
        self.root = copy.deepcopy(original)
        self.follow = copy.deepcopy(original)
        self.coverage = nn.Linear(12, 1, bias=False) if coverage else None
        if self.coverage is not None:
            nn.init.zeros_(self.coverage.weight)
        if checkpoint is not None:
            payload = torch.load(checkpoint, map_location='cpu')
            if payload.get('schema') == 'route9_refine_split_v1':
                weights = self.load_state_dict(payload['model'], strict=False)
                allowed = {'coverage.weight'} if coverage and 'coverage.weight' not in payload['model'] else set()
                if set(weights.missing_keys) != allowed or weights.unexpected_keys:
                    raise ValueError('初期checkpointの構造が不一致')
            else:
                original.initialize(checkpoint)
                self.root.load_state_dict(original.state_dict())
                self.follow.load_state_dict(original.state_dict())
        if freeze_root:
            self.root.requires_grad_(False)

    def forward(self, context, actions, extra, structure, decision=None, coverage=None):
        # Rootは4入力、後続は判断役割を含む5入力という既存規約を利用する。
        actor = self.root if decision is None else self.follow
        scores = actor(context, actions, extra, structure, decision)
        if decision is not None and coverage is not None and self.coverage is not None:
            scores = scores + self.coverage(coverage).squeeze(-1)
        return scores
