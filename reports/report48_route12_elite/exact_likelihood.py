"""CEM uses the SAME recorded behavior distribution, not a softened surrogate."""
import torch
from . import observer_replay
from models.utils.training.joint_voxel_policy import where_prefix_log_prob

ORIGINAL=observer_replay.loss


def loss(owner,record,temperature_floor=.001):
    # The original path validates raw inputs, complete edited output, pools,
    # attempted prefixes (including rejections), RNG and frozen BN statistics.
    unused,probe=ORIGINAL(owner,record,temperature_floor)
    terms=list(owner.amount_trace[0]['log_probs'].values());decisions=3
    for trace in owner.trace:
        saved=record['traces'][trace['op']];n=saved['attempted'];decisions+=n
        terms.append(where_prefix_log_prob(trace['z'],trace['order'],n,1.,True,temperature_override=saved['tau']))
    joint=torch.stack(terms).sum();value=-joint/max(1,decisions)
    probe.update(imitation_log_probability=float(joint.detach()),imitation_nll=float(value.detach()),
        normalization=max(1,decisions),loss_type='exact recorded behavior joint NLL / fixed teacher decision count',
        softened_diagnostics_only=True)
    del unused
    return value,probe
