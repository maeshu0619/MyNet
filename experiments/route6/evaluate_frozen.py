"""完了した微調整/Validationを保持し、事前露出監査後のTestを一回評価する。"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,sha256
from models.route6.runtime import Experiment,TEST,VOXELS


def main():
    p=argparse.ArgumentParser();p.add_argument('--training-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reuse-actual',type=Path,nargs='*',default=[])
    a=p.parse_args();old=a.training_run.resolve();audit=ROOT/'experiments/route6/revised_test_exposure_audit.json'
    if (old/'test_started.json').exists():raise RuntimeError('旧Testは既に開始済み。独立Testとして選び直さない')
    inspected=json.loads(audit.read_text())
    if inspected['hits']or inspected['frames']!=list(map(str,TEST)):raise RuntimeError('固定Testと露出監査が不一致')
    initial=json.loads((old/'validation_initial.json').read_text());final=json.loads((old/'validation_final.json').read_text())
    def score(r):return max(r['average'].values())if all(v is not None for v in r['average'].values())else float('inf')
    best=final if score(final)<score(initial)else initial
    checkpoint=Path(best['checkpoint']);config=json.loads((old/'effective_config.json').read_text())
    cli=argparse.Namespace(**config)
    cli.output=a.output;cli.checkpoint=checkpoint;cli.resume=checkpoint;cli.reuse_actual=[old]+a.reuse_actual
    run=Experiment(cli)
    try:
        for name in ['validation_initial.json','validation_final.json','steps.jsonl']:
            # 新規先だけへ複製。journalは評価では追記しない。
            if name=='steps.jsonl':run.journal.close()
            shutil.copy2(old/name,run.root/name)
        save_json(run.root/'training_provenance.json',dict(training_run=str(old),
            original_protocol_sha256=sha256(old/'protocol.json'),checkpoint_sha256=sha256(checkpoint),
            copied_validation_sha256={n:sha256(old/(n+'.json'))for n in ['validation_initial','validation_final']},
            training_not_repeated=True,old_Test_never_started=True,correction_basis=str(audit)))
        shutil.copy2(audit,run.root/'test_exposure_audit.json')
        save_json(run.root/'selection.json',dict(checkpoint=str(checkpoint),initial=initial['average'],final=final['average'],
            selection='Validation only; lower worst D1/D2 mean BD; no Test measurements used',
            performance_target_met_on_Validation=all(v is not None and v<=-5. for v in best['average'].values())))
        save_json(run.root/'low_rate_protocol.json',dict(registered_before_Test=True,
            range_rule='Per metric/frame: fixed GT quality interval [GT(v=4),GT(v=3)]',
            interpolation='all 9 points; no extrapolation; primary acceptance is full9 BD'))
        # 全操作の対照は元の重み・初期step条件。新旧学習結果は既存測定を再利用。
        prior_step=run.learner.step;run.learner.step=0;run.args.route6_allow_adjust=True
        run.validate(old/'initial.pth','validation_reference_all')
        run.learner.step=prior_step;run.args.route6_allow_adjust=False
        save_json(run.root/'test_started.json',dict(selected_checkpoint=str(checkpoint),selection_sha256=sha256(run.root/'selection.json'),
            fixed_voxels=VOXELS,fixed_frames=list(map(str,TEST)),settings_changed_after_start=False))
        result=run.validate(checkpoint,'test_final',TEST)
        save_json(run.root/'acceptance.json',dict(D1_D2_BD_minus5=all(v is not None and v<=-5. for v in result['average'].values()),
            BD=result['average'],checkpoint=str(checkpoint),all_nine_points_required=True))
        run.export()
    except BaseException as error:
        save_json(run.root/'FAILED.json',dict(type=type(error).__name__,message=str(error),success=False));raise
    finally:run.close()


if __name__=='__main__':main()
