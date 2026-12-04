"""既存Teacherを新Train専用frameでそのまま実行する。旧Testを再利用しない。"""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.rdo import Experiment
from experiments.native_rd_search.curve_choice import finalize
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import sha256


class TeacherExperiment(Experiment):
    def stage_frame(self,source):
        result=super().stage_frame(source)
        # 1 process=1 frame。GT9点が完了したresident modelは以後使わないため解放する。
        if self.codec is not None:self.codec.close();self.codec=None
        return result


def generate(root, index, resume=False):
    split=load(root/'split.json')['splits']; row=split['train'][index]
    if sha256(row['source']) != row['sha256']: raise ValueError('Train入力hash不一致')
    out=root/'teachers'/('train_%02d'%index)
    # 既存runnerの一般入力経路を使う。testはrunner内の分岐名であり、Route7の役割はTrain教師生成。
    # 独立したmanifest/hashだけを渡し、過去Testの候補・品質は一切読み込まない。
    from utils.bdrate.io import save_json
    exposure=root/'teacher_inputs.json'; rule=root/'teacher_rule.json'
    if not exposure.exists():
        save_json(exposure,dict(frames=[dict(source=r['source'],source_sha256=r['sha256']) for r in split['train']],
            role='Route7 Train teacher generation only'))
        specification=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
        specification.update(test_exposure_sha256=sha256(exposure),route7_role='Train teacher only',
                             validation_evidence_sha256={})
        save_json(rule,specification)
    if not (out/'completed.json').exists():
        a=SimpleNamespace(output=out,rule=rule,split='test',exposure=exposure,frame_index=index,reuse=[],resume=resume)
        experiment=TeacherExperiment(a)
        experiment.run()
    if not(out/'final_completed.json').exists(): finalize(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--index',type=int,required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();generate(a.root,a.index,a.resume)
