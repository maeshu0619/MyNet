"""Bounded one-training-frame sanity check, explicitly NOT full training.

Six repeated visits make each AE/SR condition observable under a small Actual
budget. The production frame sampler is patched only in this child process.
Before/after validation uses a disjoint frame and cannot update the Actor.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--steps',type=int,default=60)
    p.add_argument('--correlation',type=float,default=.9)
    p.add_argument('--score-unit',type=float,default=0.)
    p.add_argument('--amount-std',type=float)
    p.add_argument('--policy',choices=['gaussian','categorical'],default='gaussian')
    p.add_argument('--where-mode',choices=['coefficients','local'],default='coefficients')
    p.add_argument('--amount-conditioned-where',action='store_true')
    p.add_argument('--quality-features',choices=['none','decoded'],default='none')
    p.add_argument('--objective',choices=['rate_aux','matched_rd'],default='rate_aux')
    p.add_argument('--rd-bank',default='')
    opt=p.parse_args();opt.out.mkdir(parents=True,exist_ok=False)
    import torch
    import train
    import models.network as network
    from models.utils.training import simple_training as training
    from models.utils.training.simple_validation import validate
    from models.utils.training.simple_codec_context import SimpleCodecContext
    original_manifest=training.training_manifest
    original_factory=network.build_network
    def diagnostic_manifest(args):
        frames,held,manifest=original_manifest(args)
        frame=frames[0][2]
        repeats=[(1,i+1,frame) for i in range(6)]
        manifest=dict(manifest, diagnostic_repeated_training_frame=True,
            executed_training_files=[frame]*6, actual_steps_per_episode=6,
            warning='Overfit sanity check, not production data diversity or final benchmark')
        return repeats,held,manifest
    training.training_manifest=diagnostic_manifest
    def validated_factory(args,writer):
        model=original_factory(args,writer)
        if torch.cuda.is_available() and not args.cpu:model=model.cuda()
        before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        manifest=json.loads((Path(args.out_path)/'simple_route_v1/manifest.json').read_text())
        codec=SimpleCodecContext(args,writer)
        try:
            validate(model,args,codec,manifest['validation'],Path(args.out_path)/'simple_route_v1',0,writer)
        finally:codec.close()
        assert all(torch.equal(value,model.state_dict()[key].cpu()) for key,value in before.items())
        torch.save(before,opt.out/'initial_model.pth')
        return model
    network.build_network=validated_factory
    sys.argv=['train.py','--test_route','3','--max_train_steps',str(opt.steps),
        '--simple_amount_mode',opt.policy,'--simple_quality_features',opt.quality_features,
        '--simple_where_mode',opt.where_mode,
        '--simple_amount_conditioned_where',str(opt.amount_conditioned_where),
        '--simple_objective',opt.objective,'--simple_training_rd_bank',opt.rd_bank,
        '--simple_amount_correlation',str(opt.correlation),
        '--simple_score_unit',str(opt.score_unit),
        '--episodes',str((opt.steps+5)//6),'--train_full_cloud_val_frames','1',
        '--conditional_validation_interval',str((opt.steps+5)//6),
        '--mail_notify','false','--deterministic','true',
        '--simple_cache_dir',str(opt.cache),'--heuristic_guidance_online_cache_dir',str(opt.native),
        '--out_path',str(opt.out/'checkpoints'),'--log_root',str(opt.out/'logs'),
        '--sparsepcgc_tmp_dir',str(opt.out/'tmp')]
    if opt.amount_std is not None:
        sys.argv+=['--simple_initial_amount_std',str(opt.amount_std)]
    with (opt.out/'command.json').open('x') as handle:
        json.dump(sys.argv,handle,indent=2)
    train.main()


if __name__=='__main__':main()
