"""Route7の教師生成、蒸留、Actual Validation、格子外改善、固定Testの明示入口。"""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import save_json,sha256


def aggregate(result,method):
    import numpy as np
    values={}
    for m in ('d1','d2'):
        for interpolation in ('akima','pchip'):
            rows=[c['BD_'+method][m][interpolation] for c in result['cases']]
            if any(r['status']!='ok' for r in rows):raise ValueError('未成立BDを平均しない')
            values[m+'_'+interpolation]=float(np.mean([r['bd_rate_percent'] for r in rows]))
    return values


def pipeline(root,stage,jobs):
    from experiments.route7_distill.setup import setup
    from experiments.route7_distill.launch_teachers import main as teachers
    from experiments.route7_distill.data import build_dataset,VAL_ROOTS
    from experiments.route7_distill.train import fit
    from experiments.route7_distill.evaluate import evaluate
    if not(root/'split.json').exists():setup(root)
    if stage=='status':
        for i,row in enumerate(load(root/'split.json')['splits']['train']):
            p=root/'teachers'/('train_%02d'%i)
            print('Teacher',i,row['frame'],'GT',len(list(p.glob('frames/*/v_*/baseline.json'))),
                'direct_SR',len(list(p.glob('results/*/*/row_*.json'))),
                'Actual_RD',len(list(p.glob('results/*/*/selected.json'))),
                'complete',(p/'final_completed.json').exists())
        for p in sorted(root.glob('stage*/*/summary.json')):print(p,load(p))
        return
    if stage in ('all','teachers'):
        if not(root/'teacher_batch.json').exists():teachers(root,jobs)
        if not load(root/'teacher_batch.json')['success']:raise ValueError('Teacher未完了')
        if stage=='teachers':return
    if stage in ('all','train'):
        build_dataset(root)
        for kind in ('kl','ce'):
            if not(root/'stage1'/kind/'candidate.pth').exists():fit(root,kind)
        if stage=='train':return
    if stage in ('all','validate'):
        evaluations=[]
        for kind in ('kl','ce'):
            cp=root/'stage1'/kind/'candidate.pth'
            result=evaluate(root,cp,VAL_ROOTS,root/'validation_stage1'/kind)
            metrics=aggregate(result,'Network');evaluations.append(dict(checkpoint=str(cp),loss=kind,metrics=metrics,
                hybrid=aggregate(result,'Hybrid'),evaluation=str(root/'validation_stage1'/kind/'completed.json')))
        best=min(evaluations,key=lambda r:max(r['metrics']['d1_akima'],r['metrics']['d2_akima']))
        if not(root/'stage1_selected.json').exists():save_json(root/'stage1_selected.json',dict(selected=best,comparisons=evaluations,
            selection='固定Validation全9点のD1/D2 BDの悪い方を最小化。教師ラベル精度だけでは選ばない。'))
        if stage=='validate':return
    if stage in ('all','improve'):
        from experiments.route7_distill.improve import improve
        first=load(root/'stage1_selected.json')['selected'];cp=Path(first['checkpoint'])
        result=improve(root,cp);candidates=[dict(first,fine=False)]
        if result['strictly_better_than_best_teacher_candidates']>0:
            cp2=root/'stage2'/first['loss']/'candidate.pth'
            if not cp2.exists():fit(root,first['loss'],'stage2',root/'stage2_data/index.json',120,cp)
            evaluated=evaluate(root,cp2,VAL_ROOTS,root/'validation_stage2',True)
            candidates.append(dict(checkpoint=str(cp2),loss=first['loss'],metrics=aggregate(evaluated,'Network'),
                                   hybrid=aggregate(evaluated,'Hybrid'),evaluation=str(root/'validation_stage2/completed.json'),fine=True))
        # 教師格子外の改善が無い場合も、拡張候補を元Policyが選ぶ実装の有効性をValidationで確認する。
        else:
            evaluated=evaluate(root,cp,VAL_ROOTS,root/'validation_fine_stage1',True)
            candidates.append(dict(first,metrics=aggregate(evaluated,'Network'),hybrid=aggregate(evaluated,'Hybrid'),
                evaluation=str(root/'validation_fine_stage1/completed.json'),fine=True))
        selected=min(candidates,key=lambda r:max(r['metrics']['d1_akima'],r['metrics']['d2_akima']))
        if not(root/'selected.json').exists():
            import torch
            native_rule=load(ROOT/'experiments/native_rd_search/frozen_rule_iofixed.json')
            def export(record,name):
                data=torch.load(record['checkpoint'],map_location='cpu')
                data['inference']=dict(fine=record['fine'],n0_ratios=native_rule['n0_ratios'],n1_ratios=native_rule['n1_ratios'],
                    source42=native_rule['source_checkpoint'],source42_sha256=native_rule['checkpoint_sha256'][native_rule['source_checkpoint']],AE=0,SR=2)
                path=root/name
                if not path.exists():torch.save(data,path)
                return dict(record,source_candidate_checkpoint=record['checkpoint'],checkpoint=str(path))
            hybrid_candidates=[dict(r,fine=False) for r in load(root/'stage1_selected.json')['comparisons']]+candidates
            best_hybrid=min(hybrid_candidates,key=lambda r:max(r['hybrid']['d1_akima'],r['hybrid']['d2_akima']))
            selected=export(selected,'best_policy.pth');best_hybrid=export(best_hybrid,'best_hybrid_policy.pth')
            save_json(root/'selected.json',dict(selected=selected,hybrid_selected=best_hybrid,comparisons=candidates,
                hybrid_comparisons=hybrid_candidates,
                stage2_new_teacher_improvements=result['strictly_better_than_best_teacher_candidates']))
        if stage=='improve':return
    if stage in ('all','test'):
        from experiments.route7_distill.test_final import run_all
        run_all(root,jobs)
        if stage=='test':return
    if stage in ('all','report'):
        from experiments.route7_distill.report import report
        if not(root/'final_report/summary.json').exists():report(root)
        from experiments.route7_distill.verify import verify
        verify(root)


def main():
    p=argparse.ArgumentParser(description='独立Route7: 凍結42.pth + 学習Count Policy。旧Routeの設定を読み替えない。')
    p.add_argument('--test_route','--test-route',default='7',choices=['7'])
    p.add_argument('--run-root',type=Path,default=None)
    p.add_argument('--stage',choices=['all','teachers','train','validate','improve','test','report','status'],default='all')
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    root=a.run_root or Path('/data/maejima/log/independent_experiments')/('route7_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if not 1<=a.jobs<=4:raise ValueError('jobsは1〜4。共有計算機のCPU/RAMを占有しすぎない。')
    print('Route7 output:',root,flush=True);pipeline(root,a.stage,a.jobs)


if __name__=='__main__':main()
