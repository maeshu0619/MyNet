"""凍結Actor64のcount候補を比較する軽量MSEヘッド。"""

import copy

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .data import arrays, group_indices, labels

MODES = {
    "symmetric": dict(directed=False, geometry=False, rank=False),
    "directed": dict(directed=True, geometry=False, rank=False),
    "holes": dict(directed=True, geometry=True, rank=False),
    "holes_rank": dict(directed=True, geometry=True, rank=True),
    "gap": dict(directed=True, geometry=False, rank=False, gap=True),
    "gap_holes": dict(directed=True, geometry=True, rank=False, gap=True),
}


def normalize(x):
    center = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-7)
    return center, scale


def standard(x, center, scale):
    return ((x - center) / scale).clamp(-5.0, 5.0)


def project_targets(y, directed):
    before, after = y.chunk(2, 1)
    if not directed:
        before = torch.cat((before[:, :2].amax(1, keepdim=True), before[:, 2:]), dim=1)
        after = torch.cat((after[:, :2].amax(1, keepdim=True), after[:, 2:]), dim=1)
    return before, after - before


def mean_and_gap(mse):
    return torch.stack((mse[:, :2].mean(1), mse[:, 0] - mse[:, 1], mse[:, 2]), dim=1)


def two_directions(basis):
    return torch.stack(
        (basis[:, 0] + basis[:, 1] / 2.0, basis[:, 0] - basis[:, 1] / 2.0, basis[:, 2]),
        dim=1,
    )


def initialize_layer(layer, inputs, target, alpha=16):
    # 訓練系列だけのridgeを初期値にし、全方式を同じ更新数で比較する。
    with torch.no_grad():
        x = inputs.double()
        y = target.double()
        xc = x - x.mean(0)
        cov = xc.T @ xc + alpha * torch.eye(x.shape[1], dtype=x.dtype)
        w = torch.linalg.solve(cov, xc.T @ (y - y.mean(0)))
        layer.weight.copy_(w.T)
        layer.bias.copy_(y.mean(0) - x.mean(0) @ w)


class Head(nn.Module):
    def __init__(self, mode, context_size, action_size):
        super().__init__()
        self.mode = mode
        cfg = MODES[mode]
        self.directed = cfg["directed"]
        self.geometry = cfg["geometry"]
        self.gap = cfg.get("gap", False)
        output = 3 if self.directed else 2
        self.base = nn.Linear(context_size, output)
        self.delta = nn.Linear(context_size + action_size, output)
        self.residual = (
            nn.Sequential(
                nn.Linear(context_size + action_size, 12),
                nn.SiLU(),
                nn.Linear(12, output),
            )
            if cfg["rank"]
            else None
        )
        if self.residual is not None:
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)
        for name, size in (
            ("cx", context_size),
            ("ax", action_size),
            ("base", output),
            ("delta", output),
        ):
            self.register_buffer(name + "_mean", torch.zeros(size))
            self.register_buffer(name + "_scale", torch.ones(size))

    def inputs(self, shape, action):
        cx = standard(shape, self.cx_mean, self.cx_scale)
        ax = standard(action, self.ax_mean, self.ax_scale)
        return cx, torch.cat((cx, ax), dim=1)

    def forward(self, shape, action):
        cx, combined = self.inputs(shape, action)
        y0 = self.base(cx)
        dy = self.delta(combined)
        if self.residual is not None:
            dy = dy + self.residual(combined)
        return y0, dy

    def physical(self, y0, dy):
        start = y0 * self.base_scale + self.base_mean
        if self.gap:
            start = two_directions(start)
        start = start.clamp_min(1e-7)
        final = (start + dy * self.delta_scale + self.delta_mean).clamp_min(1e-7)
        return start, final

    def rates(self, start, final):
        # 固定bitsでは、MSE比の符号がPSNRと等品質率の改善方向を与える。
        # GTのRD曲線は推論入力に使用しない。
        if self.directed:
            start = torch.cat((start[:, :2].amax(1, keepdim=True), start[:, 2:]), dim=1)
            final = torch.cat((final[:, :2].amax(1, keepdim=True), final[:, 2:]), dim=1)
        return (final.log() - start.log()) * 100

    def setup(self, shape, action, raw):
        base, delta = project_targets(raw, self.directed)
        if self.gap:
            base = mean_and_gap(base)
        for tag, x in (("cx", shape), ("ax", action), ("base", base), ("delta", delta)):
            center, scale = normalize(x)
            getattr(self, tag + "_mean").copy_(center)
            getattr(self, tag + "_scale").copy_(scale)
        cx, combined = self.inputs(shape, action)
        z0 = standard(base, self.base_mean, self.base_scale)
        dz = standard(delta, self.delta_mean, self.delta_scale)
        initialize_layer(self.base, cx, z0)
        initialize_layer(self.delta, combined, dz)


def fit(rows, mode, seed, updates=12, checkpoint=None, learned=True):
    if not 1 <= updates <= 16:
        raise ValueError("この短期対照は16更新以内")
    random = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        shape, action = map(torch.from_numpy, arrays(rows, MODES[mode]["geometry"]))
        raw = torch.from_numpy(labels(rows))
        model = Head(mode, shape.shape[1], action.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    if checkpoint is None:
        model.setup(shape, action, raw)
        first = 0
        history = []
    else:
        if checkpoint["mode"] != mode:
            raise ValueError("保存ヘッド構造が不一致")
        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        random.set_state(checkpoint["rng"])
        first = checkpoint["step"]
        history = list(checkpoint["history"])
    base, delta = project_targets(raw, model.directed)
    basis = mean_and_gap(base) if model.gap else base
    target = (
        (basis - model.base_mean) / model.base_scale,
        (delta - model.delta_mean) / model.delta_scale,
    )
    true_gain = model.rates(base, base + delta)
    groups = group_indices(rows)
    for step in range(first, updates if learned else 0):
        permutation = torch.randperm(len(groups), generator=random)
        used = [groups[int(i)] for i in permutation[: min(8, len(groups))]]
        idx = [i for group in used for i in group]
        b, d = model(shape[idx], action[idx])
        lbase = F.smooth_l1_loss(b, target[0][idx])
        ldelta = F.smooth_l1_loss(d, target[1][idx])
        rank_loss = ldelta.new_zeros(())
        if MODES[mode]["rank"]:
            pred = model.rates(*model.physical(b, d))
            start = 0
            item_losses = []
            for group in used:
                n = len(group)
                actual = true_gain[group]
                observed = actual[:, None] - actual[None, :]
                pair_pred = (
                    pred[start : start + n, None] - pred[None, start : start + n]
                )
                mask = observed.abs() > 1e-5
                if mask.any():
                    item_losses.append(
                        F.softplus(-observed[mask].sign() * pair_pred[mask]).mean()
                    )
                start += n
            if item_losses:
                rank_loss = torch.stack(item_losses).mean()
        loss = lbase + ldelta + 0.20 * rank_loss
        joint_loss = ldelta.new_zeros(())
        if model.gap:
            predicted_rate = model.rates(*model.physical(b, d))
            scale = true_gain.std(dim=0, unbiased=False).clamp_min(0.05)
            joint_loss = F.smooth_l1_loss(
                predicted_rate / scale, true_gain[idx] / scale
            )
            loss = loss + 0.20 * joint_loss
        if not torch.isfinite(loss):
            raise ValueError("非有限なLoss")
        optimizer.zero_grad()
        loss.backward()
        grad = torch.linalg.vector_norm(
            torch.cat([p.grad.flatten() for p in model.parameters()])
        )
        if not torch.isfinite(grad):
            raise ValueError("非有限な勾配")
        optimizer.step()
        history.append(
            dict(
                step=step + 1,
                loss=float(loss),
                base_loss=float(lbase),
                delta_loss=float(ldelta),
                rank_loss=float(rank_loss),
                joint_loss=float(joint_loss),
                gradient=float(grad),
            )
        )
    return (
        model.eval(),
        dict(
            mode=mode,
            weights=copy.deepcopy(model.state_dict()),
            optimizer=copy.deepcopy(optimizer.state_dict()),
            rng=random.get_state(),
            step=updates if learned else 0,
            history=history,
        ),
    )


@torch.no_grad()
def forecast(model, rows):
    shape, action = map(torch.from_numpy, arrays(rows, model.geometry))
    start, after = model.physical(*model(shape, action))
    return dict(
        before=start.numpy(),
        after=after.numpy(),
        rate=model.rates(start, after).numpy(),
        directed=model.directed,
    )
