"""固定候補の教師あり学習。過去教師をon-policy標本とは扱わない。"""
import argparse,copy,json,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from experiments.route8.data import TeacherDataset,loader,rank_metrics,R7
from experiments.route8.rd import curves
from models.route8.policy import CountPolicy
from models.route8.features import VERSION
from utils.bdrate.io import save_json,sha256

def entries(root,mode,roles):
    rows=[]
    for p in sorted((Path(root)/'prepared').glob('*.json')):
        d=json.loads(p.read_text())
        if d['record']['entry']['role'] in roles:rows.extend(d['entries'][mode])
    return rows

def restore(path):
    d=torch.load(path,map_location='cpu')
    if d['schema']!=VERSION:raise ValueError('Route8 checkpoint schema不一致')
    if d.get('source7_sha256') and sha256(R7/'best_policy.pth')!=d['source7_sha256']:raise ValueError('候補生成器Route7のhash不一致')
    m=CountPolicy(**d['config']);state=dict(d['model'])
    # 既存Route8は無変換(0/1)を補い、旧Forwardを維持する。
    for key in ('extra_mean','extra_scale'):state.setdefault(key,m.state_dict()[key])
    m.load_state_dict(state)
    for n,p in m.named_parameters():p.requires_grad_(d.get('trainable_mask',{}).get(n,True))
    m.eval();return m,d

def loss_for(scores,row,kind):
    cost=row['cost'];mask=row['support'];losses=[]
    if kind=='joint_kl':
        valid=mask.all(1);worst=cost[valid].max(1).values
        target=torch.softmax(-worst/.75,0)
        # 決定基準と同じ両品質の悪い方を直接教師にする。個別品質の平均で代用しない。
        logits=scores[:,0]
        return (target*(target.clamp_min(1e-12).log()-torch.log_softmax(logits,0)[valid])).sum()
    for j in range(2):
        valid=mask[:,j]
        if kind=='kl':
            target=torch.softmax(-cost[valid,j]/.75,0)
            # 未定義のRD外挿を避け、合法候補は全て正規化に残す。
            losses.append((target*(target.clamp_min(1e-12).log()-torch.log_softmax(scores[:,j],0)[valid])).sum())
        else:
            predicted=-.75*(scores[:,j]-scores[0,j])
            losses.append(torch.nn.functional.smooth_l1_loss(predicted[valid],cost[valid,j]))
    return torch.stack(losses).mean()

def screen(model,rows,details=False):
    grouped={};predictions=[];unsupported=0
    with torch.no_grad():
        for row in rows:
            s=model.metric_scores(row['context'],row['actions'],row['extra'])[0].numpy();predictions.append(s)
            i=int(s.min(1).argmax());meta=row['metadata'];e=meta['entry']
            unsupported+=int(not row['support'][i].all())
            group=grouped.setdefault(e['id'],dict(dataset=e['dataset'],base=meta['baseline'],mine=[]))
            measured=meta['quality_labels_only'][i]
            group['mine'].append(dict(measured,voxel_size=meta['voxel'],bpp=measured['bits']/e['points']))
    by_dataset={};frame_values=[]
    for group in grouped.values():
        bd=curves(group['base'],sorted(group['mine'],key=lambda r:r['voxel_size']))
        if any(v['status']!='ok' for methods in bd.values() for v in methods.values()):continue
        value={m:bd[m]['akima']['bd_rate_percent'] for m in ('d1','d2')}
        by_dataset.setdefault(group['dataset'],[]).append(value);frame_values.append(dict(dataset=group['dataset'],**value))
    dataset_metrics={k:{m:float(np.mean([r[m] for r in rs])) for m in ('d1','d2')} for k,rs in by_dataset.items()}
    criterion=float(np.mean([max(r.values()) for r in dataset_metrics.values()])) if dataset_metrics and len(frame_values)==len(grouped) else float('inf')
    result=dict(screen_worst_balanced=criterion,screen_datasets=dataset_metrics,
        unsupported_fraction=unsupported/len(rows),screen_frames=len(frame_values),
        screen_trust='Native SR + reference bits; 最終checkpoint採否は物理Actual BDで別途確認')
    if details:result['ranks']=rank_metrics(predictions,rows)
    return result

def fit(root,name,mode='coarse',kind='kl',domain='mixed',epochs=120,initial=None,datasets=None,normalize_extra=False):
    root=Path(root);out=root/'training'/name
    if(out/'candidate.pth').exists():return out/'candidate.pth'
    if(root/'frozen.json').exists():raise ValueError('Test方式凍結後に同じsplitで追加学習しない')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(173);np.random.seed(173);random.seed(173)
    train_roles={'train_cached','train_additional'}|({'train_mixed'} if domain=='mixed' else set())
    val_roles={'validation_8i'}|({'validation_mixed'} if domain=='mixed' else set())
    if domain=='adapt':train_roles={'adapt_train'};val_roles={'adapt_validation'}
    ts=entries(root,mode,train_roles);vs=entries(root,mode,val_roles)
    if datasets:
        ts=[e for e in ts if e['entry']['dataset'] in datasets];vs=[e for e in vs if e['entry']['dataset'] in datasets]
    if not ts or not vs:raise ValueError('教師が不足している')
    train=list(TeacherDataset(ts));val=list(TeacherDataset(vs));model=CountPolicy()
    if initial:model,_=restore(initial)
    else:model.initialize(R7/'best_policy.pth')
    if normalize_extra:
        # 入力の尺度だけを訓練データで校正する。Val/Test統計や勾配の強制均等化は使わない。
        extra=torch.cat([r['extra'] for r in train],0)
        model.extra_mean.copy_(extra.mean(0));model.extra_scale.copy_(extra.std(0).clamp_min(1e-4))
    if kind=='joint_kl':
        # 互換stateは残し、未使用の成分Headは学習しない。単一の共同scoreへ戻す。
        with torch.no_grad():model.dual.weight.zero_()
        model.dual.requires_grad_(False)
    else:model.dual.requires_grad_(True)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003,weight_decay=.0001)
    generator=torch.Generator().manual_seed(173);start_epoch=0;history=[];batches=[];best=None;best_state=None
    def payload(epoch):
        return dict(schema=VERSION,model=copy.deepcopy(model.state_dict()),config=model.config(),optimizer=copy.deepcopy(optimizer.state_dict()),
            epoch=epoch,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),generator_rng=generator.get_state(),
            candidate_mode=mode,kind=kind,domain=domain,source7=str(R7/'best_policy.pth'),source7_sha256=sha256(R7/'best_policy.pth'),
            training_datasets=sorted({e['entry']['dataset'] for e in ts}),validation_datasets=sorted({e['entry']['dataset'] for e in vs}),
            initial=str(initial) if initial else None,manifest_sha256=sha256(root/'manifest.json'),train_entries=ts,validation_entries=vs,
            normal_method='Original GT KNN16 + MST, supplied normals if present',parameters=sum(p.numel() for p in model.parameters()),
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            optimizer_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
            trainable_mask={n:p.requires_grad for n,p in model.named_parameters()},
            extra_normalization='training-only mean/std' if normalize_extra else ('inherited' if initial else 'identity'),
            value_interpretation='single worst-D1/D2 RD score' if kind=='joint_kl' else 'separate D1/D2 scores',
            optimizer_config=dict(lr=.0003,weight_decay=.0001,clip=5.,batch=12),history=history,batches=batches)
    resume=out/'last.pth'
    if resume.exists():
        d=torch.load(resume,map_location='cpu');state=dict(d['model'])
        for key in ('extra_mean','extra_scale'):state.setdefault(key,model.state_dict()[key])
        model.load_state_dict(state);optimizer.load_state_dict(d['optimizer']);start_epoch=d['epoch']
        torch.set_rng_state(d['torch_rng']);np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng']);generator.set_state(d['generator_rng'])
        history=d['history'];batches=d['batches'];best=d.get('best');best_state=d.get('best_state')
    started=time.perf_counter();origin={k:p.detach().clone() for k,p in model.named_parameters()}
    counts={}
    for r in train:counts[r['metadata']['entry']['dataset']]=counts.get(r['metadata']['entry']['dataset'],0)+1
    weights=torch.tensor([1./counts[r['metadata']['entry']['dataset']] for r in train],dtype=torch.float64)
    for epoch in range(start_epoch+1,epochs+1):
        order=torch.multinomial(weights,len(train),replacement=True,generator=generator) if len(counts)>1 else torch.randperm(len(train),generator=generator)
        losses=[];norms=[];updates=[]
        for offset in range(0,len(train),12):
            sample=[train[int(i)] for i in order[offset:offset+12]]
            loss=torch.stack([loss_for(model.metric_scores(r['context'],r['actions'],r['extra'])[0],r,kind) for r in sample]).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            if epoch==1 and offset==0:
                audit={n:dict(l2=float(p.grad.norm()) if p.grad is not None else None,
                    finite=bool(torch.isfinite(p.grad).all()) if p.grad is not None else not p.requires_grad,frozen=not p.requires_grad) for n,p in model.named_parameters()}
                if not all(v['finite'] for v in audit.values()):raise RuntimeError('勾配が非有限または未接続')
                if not(out/'gradient.json').exists():save_json(out/'gradient.json',audit)
            before=[p.detach().clone() for p in model.parameters()]
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True));optimizer.step()
            update=float(torch.cat([(p.detach()-q).flatten() for p,q in zip(model.parameters(),before)]).norm())
            losses.append(float(loss.detach()));norms.append(norm);updates.append(update)
            batches.append(dict(step=len(batches)+1,epoch=epoch,loss=losses[-1],gradient_l2=norm,
                gradient_rms=norm/np.sqrt(sum(p.numel() for p in model.parameters())),clipped_l2=min(norm,5.),update_l2=update))
        metrics=screen(model,val);history.append(dict(epoch=epoch,loss=float(np.mean(losses)),gradient_l2=float(np.mean(norms)),clip_rate=float(np.mean(np.asarray(norms)>5)),update_l2=float(np.mean(updates)),**metrics))
        criterion=(metrics['screen_worst_balanced'],metrics['unsupported_fraction'])
        if best is None or criterion<best:best=criterion;best_state=payload(epoch)
        if epoch%10==0 or epoch==epochs:
            d=payload(epoch);d.update(best=best,best_state=best_state);torch.save(d,out/'last.tmp');(out/'last.tmp').replace(resume)
            print('TRAIN8',name,epoch,history[-1],flush=True)
    torch.save(best_state,out/'candidate.pth');model.load_state_dict(best_state['model'])
    pd.DataFrame(history).to_csv(out/'history.csv',index=False);pd.DataFrame(batches).to_csv(out/'batches.csv',index=False)
    for split,rs in (('train',train),('validation',val)):
        stats=screen(model,rs,True);pd.DataFrame(stats.pop('ranks')).to_csv(out/(split+'_ranks.csv'),index=False)
        save_json(out/(split+'_summary.json'),stats)
    import resource
    save_json(out/'summary.json',dict(best_epoch=best_state['epoch'],seconds=time.perf_counter()-started,
        process_peak_CPU_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,GPU_bytes=0,
        parameters=sum(p.numel() for p in model.parameters()),source42_frozen=True,train_points=len(train),validation_points=len(val),
        optimizer_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),value_interpretation=best_state.get('value_interpretation'),
        update_l2=float(torch.cat([(p.detach()-origin[n]).flatten() for n,p in model.named_parameters()]).norm()),
        parameter_updates={n:float((p.detach()-origin[n]).norm()) for n,p in model.named_parameters()},
        final_selection='Native screenのみ。独立Actual Validationによって採否を確定する'))
    return out/'candidate.pth'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--name',required=True)
    p.add_argument('--mode',choices=['coarse','unified'],default='coarse');p.add_argument('--kind',choices=['kl','huber','joint_kl'],default='kl')
    p.add_argument('--domain',choices=['8i','mixed','adapt'],default='mixed');p.add_argument('--epochs',type=int,default=120);p.add_argument('--initial')
    p.add_argument('--datasets',nargs='+');p.add_argument('--normalize-extra',action='store_true')
    a=p.parse_args();fit(a.root,a.name,a.mode,a.kind,a.domain,a.epochs,a.initial,a.datasets,a.normalize_extra)
