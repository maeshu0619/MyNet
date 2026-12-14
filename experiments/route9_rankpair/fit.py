"""Actual対照の短期Replayと、検証用チェックポイントを作る。"""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.route9.monitor import console_log
from experiments.route9.run import atomic_json
from experiments.route9_integrated.learning import rng_state, restore_rng
from experiments.route9_integrated.log_paths import LOG_ROOT, publish_logs
from experiments.route9_integrated.run import seed
from experiments.route9_online.run import lock
from experiments.route9_retention.run import Monitor, save
from utils.bdrate.io import sha256

from .model import Residual, data, labels, objectives, candidate_order


NAMES = ("actor","regression","rank")


def build():
    models = dict(actor=Residual(1),regression=Residual(2),rank=Residual(2))
    optimizers = {k:torch.optim.Adam(m.parameters(),lr=0.008) for k,m in models.items()}
    return models,optimizers


def state_dict(models, opts, cfg, history, replay, archive, calibration, bank):
    return dict(format=1, reference=cfg["reference"], config=cfg, history=history,
                actor=models["actor"].state_dict(),
                **{k:models[k].state_dict() for k in ("regression","rank")},
                opt={k:v.state_dict() for k,v in opts.items()}, rng=rng_state(),
                archive=archive, replay=replay, calibration=calibration, bank=bank,
                curriculum={"next":len(history)+1,"mode":"fixed_actual_replay"})


def fit(a):
    paths = sorted((a.bank/"fit").glob("*.pth"))
    if len(paths)!=4:
        raise ValueError("Actual訓練bankの4条件が必要")
    bank = {p.name:sha256(p) for p in paths}
    samples = [torch.load(p,map_location="cpu") for p in paths]
    assert all(r["group"]=="fit" for r in samples)
    from .bank import REFERENCE
    cfg = dict(seed=a.seed,variant=a.variant,reference=sha256(REFERENCE))
    if a.resume:
        p = torch.load(a.run/"last.pth", map_location="cpu")
        assert p["bank"]==bank and p["reference"]==cfg["reference"]
        cfg = p["config"]
        models,opts = build()
        for k in NAMES:
            models[k].load_state_dict(p[k],strict=True)
            opts[k].load_state_dict(p["opt"][k])
        restore_rng(p["rng"])
        history,replay,archive,calibration = (p[k] for k in ("history","replay","archive","calibration"))
    else:
        if (a.run/"last.pth").exists():
            raise FileExistsError(a.run/"last.pth")
        seed(cfg["seed"])
        models,opts = build()
        x = torch.cat([data(row)[0] for row in samples])
        scale = x.square().mean(0).sqrt().clamp_min(0.05)
        for m in models.values():
            m.scale.copy_(scale)
        history,replay,archive,calibration = [],[],{},{}
    a.run.joinpath("steps").mkdir(exist_ok=True)
    monitor = Monitor(a.run)
    monitor.restore_log(history)
    for t in range(len(history),a.updates):
        start = time.perf_counter()
        slot = (t+t//len(samples))%len(samples)
        row = samples[slot]
        i,y = labels(row)
        x,prediction = data(row)
        if slot not in calibration:
            # 各形状を新しい採点器で初めて見る時点の誤差だけを校正へ使う。
            with torch.no_grad():
                calibration[slot] = (y-models["rank"](x[i],prediction[i])).tolist()
        replay.append(slot)
        best = max([0.0]+[-max(d["delta"]) for d in row["obs"].values() if d["delta"] is not None])
        archive[slot] = tuple(row["keys"][j] for j in i if max(row["obs"][j]["delta"])<0)
        replay_indexes = [slot] + [replay[j] for j in torch.randperm(len(replay)-1)[:3].tolist()]
        per_group = [objectives(samples[j],*models.values(),cfg["variant"]) for j in replay_indexes]
        losses = [torch.stack(components).mean() for components in zip(*per_group)]
        grads, differences = {},{}
        for k,loss in zip(NAMES,losses):
            model,opt = models[k],opts[k]
            before = [p.detach().clone() for p in model.parameters()]
            opt.zero_grad()
            loss.backward()
            grads[k] = float(torch.nn.utils.clip_grad_norm_(model.parameters(),2,error_if_nonfinite=True))
            if grads[k]:
                opt.step()
            differences[k] = sum(float((p.detach()-q).square().sum()) for p,q in zip(model.parameters(),before))**0.5
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise FloatingPointError(k)
        top = candidate_order(row,models["actor"])
        record = []
        for n,j in enumerate(top):
            d = row["obs"].get(j,{})
            record.append(dict(index=n,source="actual_replay",family=row["geometry"][j]["family"],
                               realized=True,predicted_axes=row["prediction"][j].tolist(),
                               axes=d.get("axes"),bits=d.get("bits"),selected=False,
                               rank=n+1,key=row["keys"][j],**{k:row["geometry"][j][k] for k in ("where","amount")}))
        gains=[-max(row["obs"][j]["delta"]) for j in top if j in row["obs"] and row["obs"][j]["delta"] is not None]
        # 順位の未知ラベルは集計に混ぜない。
        entry=dict(
            update=t+1,frame=row["frame"],voxel=row["voxel"],seconds=time.perf_counter()-start,
            actions=record,actual_labeled=len(i),actor_top_keys=[row["keys"][j] for j in top],
            settings=dict(phase=1,epsilon=0),next_phase=1,epsilon=0,
            average_rate=100*(sum(row["obs"][j]["bits"] for j in i)/len(i)/row["old_bits"]-1),
            average_reward=sum(gains)/len(gains) if gains else None,
            rd_d1=None,rd_d2=None,selected_rate=None,selected_reward=None,
            actor_loss=float(losses[0].detach()),value_loss=float(losses[2].detach()),
            regression_loss=float(losses[1].detach()),actor_grad=grads["actor"],value_grad=grads["rank"],
            regression_grad=grads["regression"],actor_update=differences["actor"],value_update=differences["rank"],
            actor_clipped=grads["actor"]>2,value_clipped=grads["rank"]>2,
            new_actual=0,reused=len(i),spent=0,novel=len(top),positives=sum(g>0 for g in gains),
            legal=len(top),behavior_count=len(top),legal_rate=1,where_amount_match=1,discovery_rate=sum(g>0 for g in gains)/len(gains) if gains else None,
            retained=1,reference_positive=1,new_success=sum(g>0 for g in gains),
            selected_candidate=None,regret=best-max([0.0]+gains) if len(gains)==len(top) else None,
            outside=len(top)-len(gains),opportunity=best>0,selection_success=False,
            wrong_accept=False,unknown_accept=False,misrank=False,margin_reject=False,
        )
        history.append(entry)
        save(a.run,state_dict(models,opts,cfg,history,replay,archive,calibration,bank))
        monitor.append(history,a.updates,0)
    monitor.render(history,True,strict=True)


def load(path):
    payload = torch.load(path,map_location="cpu")
    model,_ = build()
    for k,m in model.items():
        m.load_state_dict(payload[k],strict=True)
        m.eval().requires_grad_(False)
    errors = np.asarray([v for rows in payload["calibration"].values() for v in rows])
    risk = np.maximum(0,np.quantile(errors,0.75,axis=0)).tolist() if len(errors) else [1.,1.]
    return model,risk,payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--updates",type=int,default=4)
    p.add_argument("--variant",choices=("pair","top2"),default="top2")
    p.add_argument("--seed",type=int,default=309)
    p.add_argument("--resume",action="store_true")
    a = p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    with lock(a.run), console_log(a.run):
        dated, log = publish_logs(a.run,LOG_ROOT,remember_start=True)
        print("日付別ログ",log,flush=True)
        fit(a)


if __name__=="__main__":
    main()
