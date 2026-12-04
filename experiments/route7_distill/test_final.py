"""Validationで凍結した方式を、新しい4frameへ一度だけ適用する。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import save_json,sha256


def freeze(root):
    path=root/'test_rule.json'
    if path.exists():return load(path)
    selections=load(root/'selected.json');selection=selections['selected'];hybrid=selections['hybrid_selected'];split=load(root/'split.json')['splits']
    exposure=root/'test_inputs.json'
    save_json(exposure,dict(frames=[dict(source=r['source'],source_sha256=r['sha256']) for r in split['test']],
        role='Route7未使用Test。今回の学習・Validationに混入しない。同系列のframe holdout。'))
    spec=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
    files=list((ROOT/'models/route7').glob('*.py'))+list((ROOT/'experiments/route7_distill').glob('*.py'))
    frozen={str(p.relative_to(ROOT)):sha256(p) for p in files}
    spec.update(test_exposure_sha256=sha256(exposure),route7_selected=selection,
        route7_hybrid_selected=hybrid,route7_hybrid_checkpoint_sha256=sha256(hybrid['checkpoint']),
        route7_checkpoint_sha256=sha256(selection['checkpoint']),route7_code_sha256=frozen,
        validation_evidence_sha256={p:sha256(p) for p in (selection['evaluation'],hybrid['evaluation'])},
        route7_selection_sha256=sha256(root/'selected.json'),route7_split_sha256=sha256(root/'split.json'))
    save_json(path,spec);return spec


def run_one(root,index):
    from experiments.native_rd_search.rdo import Experiment
    from experiments.native_rd_search.curve_choice import finalize
    from experiments.route7_distill.train import restore
    from experiments.route7_distill.evaluate import proposals,evaluate,merge_modes
    from experiments.route7_distill.data import point_input
    rule=load(root/'test_rule.json');selected=rule['route7_selected'];model,_=restore(selected['checkpoint'])
    hybrid_selected=rule['route7_hybrid_selected'];hybrid_model,_=restore(hybrid_selected['checkpoint'])
    if sha256(selected['checkpoint'])!=rule['route7_checkpoint_sha256']:raise ValueError('checkpoint凍結違反')
    if sha256(hybrid_selected['checkpoint'])!=rule['route7_hybrid_checkpoint_sha256']:raise ValueError('Hybrid checkpoint凍結違反')
    for path,digest in rule['route7_code_sha256'].items():
        if sha256(ROOT/path)!=digest:raise ValueError('Test前に凍結したRoute7コードが変更された: '+path)
    if sha256(root/'split.json')!=rule['route7_split_sha256']:raise ValueError('split変更')
    if sha256(root/'selected.json')!=rule['route7_selection_sha256']:raise ValueError('Test前の選定規則が変更された')
    out=root/'test_teachers'/('test_%02d'%index)
    class TestExperiment(Experiment):
        def stage_frame(self,source):
            result=super().stage_frame(source)
            if self.codec is not None:self.codec.close();self.codec=None
            return result

        def choose(self,source,gtfolder,base,prune,prunepath,v,folder):
            # Teacherの35候補品質を得る前に、Networkの全候補順位を永続固定する。
            inp=point_input(self.root,dict(source=str(source),Prune100=[prune],baseline=base),v,engine=self)
            ranked=proposals(model,inp,rule['n0_ratios'],rule['n1_ratios'],selected['fine'])
            decision=folder/'route7_pre_teacher_decision.json'
            if not decision.exists():save_json(decision,dict(ranked=ranked,quality_available=False,
                checkpoint_sha256=rule['route7_checkpoint_sha256']))
            b_decision=folder/'route7_hybrid_pre_teacher_decision.json'
            if not b_decision.exists():save_json(b_decision,dict(ranked=proposals(hybrid_model,inp,rule['n0_ratios'],rule['n1_ratios'],hybrid_selected['fine']),
                quality_available=False,checkpoint_sha256=rule['route7_hybrid_checkpoint_sha256']))
            return super().choose(source,gtfolder,base,prune,prunepath,v,folder)
    if not(out/'completed.json').exists():
        a=SimpleNamespace(output=out,rule=root/'test_rule.json',split='test',exposure=root/'test_inputs.json',
                          frame_index=index,reuse=[],resume=out.exists())
        TestExperiment(a).run()
    if not(out/'final_completed.json').exists():finalize(out)
    network=evaluate(root,selected['checkpoint'],[out],root/'test_evaluation'/('test_%02d_A'%index),selected['fine'])
    same=(selected['source_candidate_checkpoint']==hybrid_selected['source_candidate_checkpoint'] and selected['fine']==hybrid_selected['fine'])
    hybrid=network if same else evaluate(root,hybrid_selected['checkpoint'],[out],root/'test_evaluation'/('test_%02d_B'%index),hybrid_selected['fine'])
    result=merge_modes(network,hybrid)
    destination=root/'test_evaluation'/('test_%02d'%index);destination.mkdir(exist_ok=True)
    if not(destination/'completed.json').exists():save_json(destination/'completed.json',result)
    # 保存済み教師ラベルが後のNetwork決定へ混入していないことを厳密照合する。
    for row in result['decisions']:
        frozen=load(out/'results'/row['cloud']/str(row['voxel'])/'route7_pre_teacher_decision.json')['ranked']
        if row['top']!=frozen[0]:raise RuntimeError('Teacher品質測定後にNetwork選択が変化した')
    for row in hybrid['decisions']:
        frozen=load(out/'results'/row['cloud']/str(row['voxel'])/'route7_hybrid_pre_teacher_decision.json')['ranked']
        if row['top']!=frozen[0]:raise RuntimeError('Teacher品質測定後にHybridの提案が変化した')


def run_all(root,jobs):
    freeze(root)
    def execute(index):
        log=root/('test_%02d_%d.stdout.txt'%(index,os.getpid()))
        with log.open('x') as f:
            result=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--root',str(root),'--index',str(index)],
                cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8'))
        print('TEST_FINISHED',index,result.returncode,flush=True);return result.returncode
    with ThreadPoolExecutor(max_workers=jobs) as pool:results=list(pool.map(execute,range(4)))
    if any(results):raise RuntimeError('Test実行エラー。設定変更せず原因と保存済み結果を確認する。')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--index',type=int,required=True)
    a=p.parse_args();run_one(a.root,a.index)
