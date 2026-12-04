"""固定教師cacheだけによるミニバッチ蒸留。過去行動をon-policy勾配として使わない。"""
import argparse
import copy
import csv
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.stats import spearmanr
from models.route7.policy import CountPolicy
from utils.bdrate.io import save_json,sha256
from experiments.native_rd_search.pilot import load
from experiments.route7_distill.data import build_dataset


def tensors(entries):
    rows=[]
    for e in entries:
        d=np.load(e['npz']);row={k:torch.from_numpy(d[k]) for k in ('context','actions','cost','mask')}
        target=int(row['cost'].masked_fill(~row['mask'],torch.inf).argmin())
        metadata=Path(e['npz']).with_suffix('.json')
        if metadata.exists():
            from experiments.native_rd_search.pilot import header
            record=load(metadata);teacher=record['teacher_curve']
            baseline=next(r for r in load(Path(record['root'])/'completed.json')['cases'][0]['baseline'] if r['voxel_size']==record['voxel'])
            if teacher['actual']['streams']==baseline['actual']['streams']:target=0
            else:
                counts=header(teacher['actual']['streams'][1])['counts']
                target=next(i for i,a in enumerate(record['choices']) if [a['n0'],a['n1']]==counts)
            if not row['mask'][target]:raise ValueError('Teacher最終選択が教師の有効支持範囲外')
            row['quality_labels_only']=record['quality_labels_only'];row['cloud']=record['cloud'];row['voxel']=record['voxel']
            row['baseline_curve_labels_only']=load(Path(record['root'])/'completed.json')['cases'][0]['baseline']
        row['teacher_target']=torch.tensor(target);rows.append(row)
    return rows


def validation(model,rows):
    chosen=[];regrets=[];ranks=[];exact=[];curve_exact=[];mae=[];unsupported=0;screen={}
    with torch.no_grad():
        for r in rows:
            s=model(r['context'],r['actions'])[0]
            i=int(s.argmax());valid=r['mask'];c=r['cost']
            if 'quality_labels_only' in r and r['quality_labels_only'][i] is not None:
                measured=r['quality_labels_only'][i];base=r['baseline_curve_labels_only']
                denominator=round(base[0]['bits']/base[0]['bpp'])
                screen.setdefault(r['cloud'],dict(base=base,mine=[]))['mine'].append(dict(measured,
                    voxel_size=r['voxel'],bpp=measured['bits']/denominator))
            if valid[i]:
                chosen.append(float(c[i]));regrets.append(float(c[i]-c[valid].min()))
            else:unsupported+=1
            exact.append(i==int(c.masked_fill(~valid,torch.inf).argmin()))
            curve_exact.append(i==int(r['teacher_target']))
            # KL温度とNoEdit=0を基準に相対スコアをRD百分率へ戻す。CEには校正値という保証はない。
            estimated=-.75*(s-s[0])
            mae.append(float((estimated[valid]-c[valid]).abs().mean()))
            corr=spearmanr(s[valid].numpy(),-c[valid].numpy()).correlation
            if np.isfinite(corr):ranks.append(float(corr))
    bd_values=[]
    from experiments.route6_diagnosis.run import curves
    for group in screen.values():
        if len(group['mine'])!=9:continue
        # これは実測SR品質＋参照main bitsのscreen。Actual再符号化BDではない。
        values=curves(group['base'],group['mine'])
        if any(r['status']!='ok' for v in values.values() for r in v.values()):continue
        bd_values.append({m+'_'+method:v['bd_rate_percent'] for m,methods in values.items() for method,v in methods.items()})
    screen_bd=max(np.mean([r[key] for r in bd_values]) for key in bd_values[0]) if bd_values else None
    return dict(mean_selected_teacher_RD_percent=float(np.mean(chosen)) if chosen else None,
                regret_percent=float(np.mean(regrets)) if regrets else None,unsupported_teacher_fraction=unsupported/len(rows),
                exact_argmin_accuracy=float(np.mean(exact)),spearman=float(np.mean(ranks)) if ranks else None,
                relative_score_RD_MAE_percent=float(np.mean(mae)),curve_teacher_accuracy=float(np.mean(curve_exact)),
                screen_BD_reference_bits_worst=screen_bd,screen_BD_frames=len(bd_values))


def distillation_loss(logits,costs,support,teacher_target,kind):
    # supportは教師RD補間の定義域であり、推論時の合法性maskではない。
    # 外挿値を作らず、支持範囲外をTeacher不採択(目標確率0)として全合法候補の正規化に残す。
    if kind=='kl':
        target=torch.softmax(-(costs[support]-costs[support].min())/.75,dim=0)
        return torch.sum(target*(target.clamp_min(1e-12).log()-torch.log_softmax(logits,dim=0)[support]))
    return torch.nn.functional.cross_entropy(logits[None],teacher_target.reshape(1))


def fit(root, loss_kind='kl', stage='stage1', extra=None, epochs=240, initial=None):
    torch.set_num_threads(2);torch.manual_seed(173);np.random.seed(173);random.seed(173)
    index=build_dataset(root);entries=index['entries']
    train=tensors([e for e in entries if e['split']=='train'])
    val=tensors([e for e in entries if e['split']=='validation'])
    if extra:
        # 新しい教師も教師あり回帰/KLとして使う。現在Policyのlog_probへ流用しない。
        for e in load(extra)['entries']:train+=tensors([e])
    out=Path(root)/stage/loss_kind;out.mkdir(parents=True,exist_ok=False)
    model=CountPolicy(train[0]['context'].numel());xs=torch.stack([r['context'] for r in train])
    if initial:model.load_state_dict(torch.load(initial,map_location='cpu')['model'],strict=True)
    else:model.mean.copy_(xs.mean(0));model.scale.copy_(xs.std(0).clamp_min(.05))
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    before=[p.detach().clone() for p in model.parameters()];history=[];best=(float('inf'),float('inf'),float('inf'));best_state=None;best_epoch=0
    best_optimizer=None;best_rng=None;batch_history=[];started=time.perf_counter()
    for epoch in range(1,epochs+1):
        order=torch.randperm(len(train));losses=[];norms=[];updates_epoch=[];clips=0
        for start in range(0,len(train),12):
            batch=[train[i] for i in order[start:start+12]];batchloss=[]
            for r in batch:
                logits=model(r['context'],r['actions'])[0]
                loss=distillation_loss(logits,r['cost'],r['mask'],r['teacher_target'],loss_kind)
                batchloss.append(loss)
            loss=torch.stack(batchloss).mean();opt.zero_grad(set_to_none=True);loss.backward()
            if epoch==1 and start==0:
                audit={n:dict(l2=float(p.grad.norm()),rms=float(p.grad.square().mean().sqrt()),
                    finite=bool(torch.isfinite(p.grad).all())) for n,p in model.named_parameters()}
                if any(not v['finite'] or v['l2']==0 for v in audit.values()):raise RuntimeError('実学習で勾配が非有限またはゼロ')
                save_json(out/'gradient_audit.json',audit)
            step_before=[p.detach().clone() for p in model.parameters()]
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True))
            norms.append(norm);clips+=int(norm>5);opt.step();losses.append(float(loss.detach()))
            updates_epoch.append(float(torch.cat([(p.detach()-q).flatten() for p,q in zip(model.parameters(),step_before)]).norm()))
            batch_history.append(dict(optimizer_step=len(batch_history)+1,epoch=epoch,supervised_loss=float(loss.detach()),
                gradient_L2=norm,gradient_RMS=norm/np.sqrt(sum(p.numel() for p in model.parameters())),
                clipped_L2=min(norm,5.),update_L2=updates_epoch[-1]))
        metrics=validation(model,val)
        row=dict(epoch=epoch,loss=float(np.mean(losses)),gradient_l2_mean=float(np.mean(norms)),
                 gradient_rms_mean=float(np.mean(norms)/np.sqrt(sum(p.numel() for p in model.parameters()))),
                 clipped_l2_mean=float(np.mean(np.minimum(norms,5.))),update_l2_mean=float(np.mean(updates_epoch)),
                 clip_rate=clips/len(norms),**metrics);history.append(row)
        criterion=(metrics['screen_BD_reference_bits_worst'] if metrics['screen_BD_frames']==2 else float('inf'),
            metrics['unsupported_teacher_fraction'],metrics['regret_percent'] if metrics['regret_percent'] is not None else float('inf'))
        if criterion<best:
            best=criterion;best_epoch=epoch;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            best_optimizer=copy.deepcopy(opt.state_dict());best_rng=(torch.get_rng_state(),np.random.get_state(),random.getstate())
        if epoch in (1,20,60,120,240):print(stage,loss_kind,row,flush=True)
    model.load_state_dict(best_state)
    updates=torch.cat([(p.detach()-b).flatten() for p,b in zip(model.parameters(),before)])
    metadata=dict(schema='route7_count_policy_v1',config=model.config(),model=best_state,optimizer=best_optimizer,
                  optimizer_note='保存modelと同じepochのoptimizer/乱数状態。',
                  split_sha256=sha256(Path(root)/'split.json'),feature_schema=index['schema'],loss_kind=loss_kind,
                  stage=stage,epoch=best_epoch,training_epochs=epochs,torch_rng=best_rng[0],
                  numpy_rng=best_rng[1],python_rng=best_rng[2],source42_frozen=True,
                  initial_checkpoint=str(initial) if initial else None)
    metadata['candidate_preselection']='Validation Native SR品質+参照bitsの全9点screen。最終選定は別途Actual BD。'
    import scipy
    metadata['environment']=dict(python=sys.version,executable=sys.executable,torch=torch.__version__,
        numpy=np.__version__,scipy=scipy.__version__,seed=173,optimizer='AdamW',learning_rate=.002,
        weight_decay=.0001,batch_groups=12,KL_temperature_percent=.75,clip_L2=5.)
    torch.save(metadata,out/'candidate.pth')
    with(out/'history.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    with(out/'batch_history.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(batch_history[0]));writer.writeheader();writer.writerows(batch_history)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    import pandas as pd
    fig,axs=plt.subplots(1,2,figsize=(10,3));loss_values=pd.Series([r['supervised_loss'] for r in batch_history])
    axs[0].plot(loss_values,alpha=.3,label='raw minibatch');axs[0].plot(loss_values.rolling(20,min_periods=1).mean(),label='20-step mean')
    axs[0].legend();axs[0].set_title('supervised loss (not Actual Rate/BD)')
    axs[1].plot([r['regret_percent'] for r in history]);axs[1].set_title('validation teacher-label regret [%]')
    fig.tight_layout();fig.savefig(out/'training.png');plt.close(fig)
    save_json(out/'summary.json',dict(parameters=sum(p.numel() for p in model.parameters()),
        encoder42_trainable_parameters=0,best_label_epoch=best_epoch,gradient_finite=True,
        parameter_update_l2=float(updates.norm()),parameter_update_rms=float(updates.square().mean().sqrt()),
        best_validation_teacher_labels=validation(model,val),seconds=time.perf_counter()-started,
        train_teacher_metrics=validation(model,train),
        final_checkpoint_selection='このcandidateは未確定。固定Validationの実符号化9点BDで最終checkpointを選ぶ。',
        train_points=len(train),validation_points=len(val)))
    return out/'candidate.pth'


def restore(path):
    d=torch.load(path,map_location='cpu')
    if d['schema']!='route7_count_policy_v1':raise ValueError('Route7 checkpoint形式不一致')
    from models.route7.features import FEATURE_VERSION
    if d['feature_schema']!=FEATURE_VERSION:raise ValueError('Route7入力特徴schema不一致')
    model=CountPolicy(**d['config']);model.load_state_dict(d['model'],strict=True);model.eval()
    return model,d


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--loss',choices=['kl','ce'],default='kl')
    a=p.parse_args();fit(a.root,a.loss)
