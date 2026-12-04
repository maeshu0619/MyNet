"""未知点群から35候補Teacherを呼ばずに推論する、独立Encoder入口。"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.pilot import load,score
from experiments.route7_distill.evaluate import Evaluator,proposals
from experiments.route7_distill.data import point_input
from experiments.route7_distill.train import restore
from utils.bdrate.io import save_json,sha256


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);model,metadata=restore(a.checkpoint)
    a.fine=bool(a.fine or metadata.get('inference',{}).get('fine',False))
    exposure=a.output/'inputs.json'
    save_json(exposure,dict(frames=[dict(source=str(p.resolve()),source_sha256=sha256(p)) for p in a.input]))
    spec=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
    spec.update(test_exposure_sha256=sha256(exposure),validation_evidence_sha256={},curve_rdo=False,
        route7_inference_mode=a.mode,route7_checkpoint_sha256=sha256(a.checkpoint),
        note='GT/Pruneの品質は評価用。Networkの決定に使わない。35候補Teacherなし。')
    rule=a.output/'inference_rule.json';save_json(rule,spec)
    evaluator=Evaluator(a.output/'actual_policy')
    class Inference(Experiment):
        def stage_frame(self,source):
            result=super().stage_frame(source)
            if self.codec is not None:self.codec.close();self.codec=None
            return result

        def choose(self,source,gtfolder,base,prune,prunepath,v,folder):
            inp=point_input(self.root,dict(source=str(source),Prune100=[prune],baseline=base),v,engine=self)
            ranked=proposals(model,inp,spec['n0_ratios'],spec['n1_ratios'],a.fine)
            save_json(folder/'policy_decision.json',dict(top=ranked[:2],mode=a.mode,quality_used_by_policy=False))
            if a.mode=='network':
                action=ranked[0]
                row=evaluator.realize(inp,action,base,evaluator.output/source.stem/str(v)/'top1')
                return dict(row if row is not None else prune,method='Route7_Network',Teacher_calls=0)
            options=[next(b for b in base if b['voxel_size']==v),prune]
            for i,action in enumerate(ranked[:2]):
                row=evaluator.realize(inp,action,base,evaluator.output/source.stem/str(v)/str(i))
                if row is not None:options.append(row)
            supported=[(score(base,r)[0],r) for r in options];supported=[(s,r) for s,r in supported if s is not None]
            save_json(folder/'options.json',options)
            return dict(min(supported,key=lambda pair:(pair[0],pair[1]['bits']))[1],method='Route7_Hybrid',Teacher_calls=0)
    try:
        args=SimpleNamespace(output=a.output/'run',rule=rule,split='test',exposure=exposure,frame_index=None,reuse=[],resume=False)
        Inference(args).run()
        if a.mode=='hybrid':
            from experiments.native_rd_search.curve_choice import finalize
            finalize(a.output/'run')
    finally:evaluator.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--input',nargs='+',type=Path,required=True)
    p.add_argument('--mode',choices=['network','hybrid'],default='network');p.add_argument('--fine',action='store_true')
    p.add_argument('--output',type=Path,required=True);main(p.parse_args())
