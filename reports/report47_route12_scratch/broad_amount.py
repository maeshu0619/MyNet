"""Fresh-policy Amount exploration without a quadratic prior around random NoOp.

Same network/parameter count, legal bins, Gumbel likelihood and physical BD
objective. The initial deterministic policy is unchanged; old Runs are sealed.
"""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.route12.full_observer import FullObserver, clone_method


def install_amount(owner):
    # For a pretrained policy this is a transfer-learning locality prior. Around
    # an untrained bin0 optimum it practically eliminates all larger legal bins.
    # Zeroing it in BOTH current/reference logits retains an exact neural
    # categorical, rather than using an uncredited uniform exploration branch.
    clone_method(owner, 'amount', [('prior[i]=-2.*distance.float().square()',
                                   'prior[i]=torch.zeros_like(distance,dtype=selector.dtype)')])


class FreshAmountObserver(FullObserver):
    def __init__(self, network):
        super().__init__(network)
        install_amount(self)


def main(argv=None):
    from experiments.route12 import full_run
    from reports.report47_route12_scratch import train as base
    from reports.report46_route12_final import entry
    original_receipt = base.receipt
    def receipt(*args):
        value = original_receipt(*args)
        value['amount_mode'] = 'all existing legal bins; no initial-policy quadratic locality prior; same exact likelihood/KL'
        return value
    base.receipt = receipt
    original_install = base.install
    def install():
        full_run.FullObserver = FreshAmountObserver
        original_install()
        previous = entry.manifest
        def manifest():
            value = previous()
            p = Path(__file__).resolve()
            value[str(p.relative_to(p.parents[2]))] = hashlib.sha256(p.read_bytes()).hexdigest()
            return value
        entry.manifest = manifest
    base.install = install
    return base.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
