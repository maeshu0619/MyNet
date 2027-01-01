"""Opt-in BD-gain Scorer; same 626 parameters, no proxy-cost output offset.

Actor features and all edit rules are untouched. Structure slot 18 is zero in
the non-preferred proposal mode; only the Scorer copy uses it for Native rate.
"""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from experiments.route10.preview import Scorer


class DirectBDScorer(Scorer):
    def forward(self, preview, structure):
        x = torch.as_tensor(structure, dtype=torch.float32).clone()
        if x.shape != (19,) or float(x[18]) != 0.:
            raise ValueError('Direct BD Scorer requires the unused, zero preferred-source slot')
        x[18] = float(preview['rate'])
        geo = torch.as_tensor(preview['geometry'], dtype=torch.float32)
        # Regression target: [BD_keep_D1-BD_candidate_D1, analogous D2], in pp.
        # The old -rate-.5*max(geometry) is a different, single-point proxy cost.
        return self.net(torch.cat((x, geo)))


def main(argv=None):
    from reports.report47_route12_scratch import train as base, initialization
    from reports.report46_route12_final import entry
    initialization.Scorer = DirectBDScorer
    original_receipt = base.receipt
    def receipt(*args):
        value = original_receipt(*args)
        value['scorer_mode'] = 'direct measured BD gains; Native rate in Scorer-only slot18; no fixed proxy offset'
        return value
    base.receipt = receipt
    original_install = base.install
    def install():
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
