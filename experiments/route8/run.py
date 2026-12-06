"""Route8専用の再開可能な実験入口。Test前に方式と全重みを固定する。"""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
from utils.bdrate.io import save_json,sha256

def run_jobs(root,tasks,jobs=2):
    pending=list(tasks);running={};env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',PYTHONDONTWRITEBYTECODE='1')
    while pending or running:
        while pending and len(running)<jobs:
            name,arguments=pending.pop(0);folder=root/'jobs';folder.mkdir(exist_ok=True);handle=(folder/(name+'.txt')).open('a')
            child=subprocess.Popen([sys.executable,'-B','-m']+arguments,stdout=handle,stderr=subprocess.STDOUT,env=env)
            running[child]=(name,handle);print('JOB8',name,'started',flush=True)
        for process,(name,handle) in list(running.items()):
            code=process.poll()
            if code is not None:
                handle.close();del running[process];print('JOB8',name,'exit',code,flush=True)
                if code:raise RuntimeError('Route8 job失敗。既存結果は保護: '+name)
        if running:time.sleep(3)

def evaluate_group(root,checkpoint,name,roles,jobs=2,controls=False,k=2):
    from experiments.route8.data import registry
    from experiments.route8.evaluate import aggregate
    records=registry(root);selected=[(i,r) for i,r in enumerate(records) if r['entry']['role'] in roles];tasks=[]
    for i,r in selected:
        output=root/'evaluations'/name/r['entry']['id']
        if not(output/'completed.json').exists():
            args=['experiments.route8.evaluate','--root',str(root),'--index',str(i),'--checkpoint',str(checkpoint),'--output',str(output),'--hybrid-k',str(k)]
            if not controls:args+=['--no-controls']
            tasks.append(('eval_'+name+'_'+r['entry']['id'],args))
    run_jobs(root,tasks,jobs)
    results=[json.loads((root/'evaluations'/name/r['entry']['id']/'completed.json').read_text()) for _,r in selected]
    summary=aggregate(results);p=root/'evaluations'/name/'summary.json'
    if not p.exists():save_json(p,summary)
    return summary

def value(summary,method='Route8_Network',datasets=None):
    rows=[r for r in summary if r['method']==method and r['interpolator']=='akima' and (datasets is None or r['dataset'] in datasets)]
    if not rows:raise ValueError('選定用Actual指標なし')
    if any(r['BD_percent'] is None for r in rows):return float('inf')
    ds={}
    for r in rows:ds.setdefault(r['dataset'],[]).append(r['BD_percent'])
    return sum(max(v) for v in ds.values())/len(ds)

def train_all(root):
    from experiments.route8.train import fit
    if(root/'frozen.json').exists():raise ValueError('Test凍結後の再学習は禁止。新しいsplit/runを指定する')
    warm=root/'initial_policy.pth'
    if not warm.exists():
        import torch
        from models.route8.policy import CountPolicy
        from models.route8.features import VERSION
        from experiments.route8.data import R7
        model=CountPolicy();model.initialize(R7/'best_policy.pth')
        torch.save(dict(schema=VERSION,config=model.config(),model=model.state_dict(),candidate_mode='coarse',
            kind='frozen Route7 initial control',domain='8i',source7=str(R7/'best_policy.pth'),
            source7_sha256=sha256(R7/'best_policy.pth'),manifest_sha256=sha256(root/'manifest.json')),warm)
    evaluate_group(root,warm,'validation_initial7',{'validation_8i','validation_mixed'},2,True,2)
    for name,kind,domain in [('8i_kl','kl','8i'),('mixed_kl','kl','mixed'),('mixed_huber','huber','mixed')]:
        fit(root,name,'coarse',kind,domain,120)
    from experiments.route8.improve import check
    check(root)
    # 格子外候補の良い例と悪い例を同じ集合で学習し、推論時も固定生成器を用いる。
    fit(root,'mixed_unified','unified','kl','mixed',120)
    # 成分平均でD1が悪化したため、元の共同worst教師を独立した対照として検証する。
    fit(root,'mixed_joint','coarse','joint_kl','mixed',120)
    fit(root,'mixed_joint_unified','unified','joint_kl','mixed',120)
    fit(root,'mixed_joint_normalized','unified','joint_kl','mixed',120,normalize_extra=True)

def validate(root,jobs):
    if(root/'selection.json').exists():return json.loads((root/'selection.json').read_text())
    roles={'validation_8i','validation_mixed'};summaries={}
    for name in ('8i_kl','mixed_kl','mixed_huber','mixed_unified','mixed_joint','mixed_joint_unified','mixed_joint_normalized'):
        cp=root/'training'/name/'candidate.pth'
        summaries[name]=evaluate_group(root,cp,'validation_'+name,roles,jobs,False,2)
    summaries['initial7']=evaluate_group(root,root/'initial_policy.pth','validation_initial7',roles,jobs,True,2)
    mixed=min(('mixed_kl','mixed_huber','mixed_unified','mixed_joint','mixed_joint_unified','mixed_joint_normalized','initial7'),key=lambda n:value(summaries[n]))
    best=root/'initial_policy.pth' if mixed=='initial7' else root/'training'/mixed/'candidate.pth';copied=root/'best_policy.pth'
    if not copied.exists():shutil.copy2(best,copied)
    # Hybrid候補数をValidationだけで比較する。Network単独は常にtop1固定。
    four=evaluate_group(root,copied,'validation_top4',roles,jobs,True,4)
    k=4 if value(four,'Route8_Hybrid')<value(summaries[mixed],'Route8_Hybrid') else 2
    selection=dict(network=str(copied),name=mixed,candidate_checkpoint_sha256=sha256(copied),
        hybrid_k=k,criterion='datasets equally weighted worst(D1,D2) Akima Actual; nonmonotone external curves explicitly raw-diagnostic',
        summaries=summaries,top4=four,network_selection_uses_validation_only=True,
        stage2_adopted=mixed in ('mixed_unified','mixed_joint_unified','mixed_joint_normalized'),learned_change_adopted=mixed!='initial7',
        selected_training_domain='8i+MVUB' if mixed!='initial7' else '8i only; unchanged Route7 weights',
        within8i_checkpoint=str(root/'training/8i_kl/candidate.pth'))
    save_json(root/'selection.json',selection);return selection

def adapt(root,jobs):
    from experiments.route8.queue import queue
    from experiments.route8.train import fit,restore
    selected=validate(root,jobs);base=Path(selected['network']);_,meta=restore(base)
    # データ混合の効果と目的関数変更を混同しない、同一構成/損失の8i-only対照。
    within=root/'within8i_selection.json'
    if not within.exists():
        kind=meta['kind'] if meta['kind'] in ('kl','huber','joint_kl') else 'joint_kl'
        aligned=fit(root,'8i_aligned',meta['candidate_mode'],kind,'8i',120,
            normalize_extra=meta.get('extra_normalization')=='training-only mean/std')
        actual=evaluate_group(root,aligned,'validation_8i_aligned',{'validation_8i'},jobs,False,selected['hybrid_k'])
        save_json(within,dict(checkpoint=str(aligned),checkpoint_sha256=sha256(aligned),
            mode=meta['candidate_mode'],kind=kind,validation=actual,
            comparison='same architecture/objective/candidates; only 8i labels and training-only normalization statistics'))
    if(root/'adapt_selection.json').exists():return json.loads((root/'adapt_selection.json').read_text())
    queue(root,'adapt',jobs)
    kind=meta['kind'] if meta['kind'] in ('kl','huber','joint_kl') else 'joint_kl'
    cp=fit(root,'uvg_adapt',meta['candidate_mode'],kind,'adapt',40,base)
    before=evaluate_group(root,base,'adapt_before',{'adapt_validation'},jobs,True,selected['hybrid_k'])
    after=evaluate_group(root,cp,'adapt_after',{'adapt_validation'},jobs,False,selected['hybrid_k'])
    accepted=value(after)<value(before);chosen=cp if accepted else base
    result=dict(checkpoint=str(chosen),fine_tuned_checkpoint=str(cp),adopted=accepted,before=before,after=after,
        rule='UVG adaptation uses UVG train/validation, hence not zero-shot. B core excludes both.',checkpoint_sha256=sha256(chosen))
    save_json(root/'adapt_selection.json',result);return result

def freeze(root):
    if(root/'frozen.json').exists():return json.loads((root/'frozen.json').read_text())
    selected=json.loads((root/'selection.json').read_text());adapted=json.loads((root/'adapt_selection.json').read_text())
    within=json.loads((root/'within8i_selection.json').read_text())
    files=[Path(selected['network']),Path(adapted['checkpoint']),Path(within['checkpoint']),root/'within8i_selection.json',root/'manifest.json',root/'selection.json',root/'adapt_selection.json']
    files+=sorted(Path('models/route8').glob('*.py'))+sorted(Path('experiments/route8').glob('*.py'))
    d=dict(time_JST=datetime.now(timezone(timedelta(hours=9))).isoformat(),sha256={str(p):sha256(p) for p in files},
        selection=selected,adaptation=adapted,within8i_checkpoint=within['checkpoint'],test_roles=['test_8i','test_mixed_object','test_zeroshot_and_adapt'],
        test_rule='一度のみ、全9点。Testから候補/重み/選択基準を変更しない。小記録の露出監査に限定。')
    save_json(root/'frozen.json',d);return d

def test(root,jobs):
    d=freeze(root)
    for p,h in d['sha256'].items():
        if sha256(p)!=h:raise ValueError('凍結した方式が変更された: '+p)
    selected=d['selection'];cp=Path(selected['network']);k=selected['hybrid_k']
    evaluate_group(root,cp,'test_core',{'test_8i','test_mixed_object','test_zeroshot_and_adapt'},jobs,True,k)
    evaluate_group(root,Path(d['within8i_checkpoint']),'test_8i_only',{'test_8i','test_mixed_object','test_zeroshot_and_adapt'},jobs,False,k)
    evaluate_group(root,Path(d['adaptation']['checkpoint']),'test_adapt',{'test_zeroshot_and_adapt'},jobs,False,k)
    # 方式と全Test判断を固定した後だけ、順位診断の教師を補完する。再学習はしない。
    from experiments.route8.queue import queue
    queue(root,'test',jobs)

def main():
    p=argparse.ArgumentParser(description='Route8: 凍結42 + データセット共通Count Policy')
    p.add_argument('--test_route','--test-route',default='8');p.add_argument('--run-root',type=Path,
        default=Path('/data/maejima/log/independent_experiments')/('route8_'+datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--stage',choices=['all','setup','status','teachers','train','validate','adapt','test','report'],default='all');p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args();root=a.run_root.resolve()
    if a.stage=='status':
        print(json.dumps(dict(root=str(root),prepared=len(list((root/'prepared').glob('*.json'))),training=list(p.parent.name for p in (root/'training').glob('*/candidate.pth')),frozen=(root/'frozen.json').exists(),report=(root/'final_report/REPORT.txt').exists()),ensure_ascii=False));return
    if not(root/'manifest.json').exists():
        from experiments.route8.setup import setup
        setup(root)
    if a.stage=='all' and (root/'frozen.json').exists():
        test(root,a.jobs)
        from experiments.route8.report import report
        report(root);return
    if a.stage in ('all','teachers'):
        from experiments.route8.queue import queue
        queue(root,'core',a.jobs)
    if a.stage in ('all','train'):train_all(root)
    if a.stage in ('all','validate'):validate(root,a.jobs)
    if a.stage in ('all','adapt'):adapt(root,a.jobs)
    if a.stage in ('all','test'):test(root,a.jobs)
    if a.stage in ('all','report'):
        from experiments.route8.report import report
        report(root)

if __name__=='__main__':main()
