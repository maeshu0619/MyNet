"""Route9の実測値だけを逐次表示・保存する。学習計算と乱数列には介入しない。"""
from contextlib import contextmanager,redirect_stdout,redirect_stderr
import csv
from datetime import datetime,timezone,timedelta
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np

JST=timezone(timedelta(hours=9))


def atomic_json(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)


def atomic_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row));tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


def fmt(x):
    return 'n/a' if x is None or not math.isfinite(float(x)) else format(float(x),'+.6g')


@contextmanager
def console_log(root):
    """既存の記録へ追記し、起動中の待ち・例外も端末と同時に残す。"""
    folder=Path(root)/'monitor';folder.mkdir(exist_ok=True)
    with (folder/'console.log').open('a',buffering=1) as log:
        class Tee:
            def __init__(self,original):self.original=original
            def write(self,text):
                self.original.write(text);log.write(text);return len(text)
            def flush(self):self.original.flush();log.flush()
            def __getattr__(self,name):return getattr(self.original,name)
        with redirect_stdout(Tee(sys.stdout)),redirect_stderr(Tee(sys.stderr)):
            try:yield
            except BaseException:
                # 呼出元へ再送出した例外は端末に表示されるので、ここではファイルだけに記録する。
                traceback.print_exc(file=log);raise


@contextmanager
def preserve_rng():
    """matplotlib等の内部処理が方策サンプリングの乱数を消費しないようにする。"""
    py=random.getstate();np_state=np.random.get_state();torch=sys.modules.get('torch')
    state=torch.get_rng_state() if torch is not None else None
    try:yield
    finally:
        random.setstate(py);np.random.set_state(np_state)
        if state is not None:torch.set_rng_state(state)


def flatten(record,settings):
    m=record['metric'];run=record['rollout'];end=run['final'];root=run['root_result'];actions=run['actions']
    row={k:v for k,v in m.items() if isinstance(v,(int,float,bool)) or v is None}
    row.update(source=run.get('source'),dataset=run.get('dataset'),voxel=run.get('voxel'),
        episode=m.get('episode',(m['update']-1)//settings['steps_per_episode']+1),
        step_in_episode=m.get('step_in_episode',(m['update']-1)%settings['steps_per_episode']+1),
        D1_PSNR=end.get('d1_psnr'),D2_PSNR=end.get('d2_psnr'),
        Root_D1_PSNR=root.get('d1_psnr'),Root_D2_PSNR=root.get('d2_psnr'),bits=end.get('bits'),
        root_family=actions[0]['action']['family'],Add=sum(a['operations'].get('Add',0) for a in actions),
        Prune=sum(a['operations'].get('Prune',0) for a in actions),decisions=len(actions),
        Stop=sum(a['action']['family']=='Stop' for a in actions),
        Count=sum(a['action']['family']=='Count' for a in actions),
        proposal_seconds=sum(a.get('proposal_seconds',0) for a in actions),
        codec_seconds=sum(a.get('codec_seconds',0) for a in actions))
    for key,value in m.get('part_gradient_l2',{}).items():row[key+'_PG_l2']=value
    # 保存されている探索値は更新後の「次の標本用」。使用済み設定と混同しない。
    for key in ('phase','temperature','epsilon','count_width'):
        row['next_'+key]=m.get('curriculum',{}).get(key)
        row['sampled_'+key]=m.get('sampling',{}).get(key)
    for family in ('Stop','StartGT','StartPrune','Count','Add','Prune','Swap','FineAdd','FinePrune'):
        row['root_probability_'+family]=actions[0]['family_probability'].get(family,0)
        row['executed_'+family]=sum(a['action']['family']==family for a in actions)
        follows=[a['family_probability'].get(family,0) for a in actions if a['phase']>0]
        row['probability_'+family]=float(np.mean(follows)) if follows else None
    return row


class TrainingMonitor:
    def __init__(self,root,plot_every=16,plots=True):
        if plot_every<1:raise ValueError('plot-everyは1以上')
        self.root=Path(root);self.out=self.root/'monitor';self.out.mkdir(exist_ok=True)
        self.settings=json.loads((self.root/'settings.json').read_text());self.plot_every=plot_every;self.plots=plots
        self.rows={};self.validation=[];self.plot_seconds=0.;self.read_saved()

    def read_saved(self):
        for path in sorted((self.root/'steps').glob('*/measurement.json')):
            if not path.parent.name.isdigit():continue
            row=flatten(json.loads(path.read_text()),self.settings)
            row['recorded_at_JST']=datetime.fromtimestamp(path.stat().st_mtime,JST).isoformat()
            self.rows[row['update']]=row
        self.read_validation()

    def read_validation(self):
        self.validation=[];protocol=self.root/'protocol.json'
        expected=len(json.loads(protocol.read_text())['validation']) if protocol.exists() else None
        for path in sorted((self.root/'validation').glob('*/summary.json')):
            d=json.loads(path.read_text());parent=Path(d['checkpoint']).parent.name
            update=int(parent) if parent.isdigit() else None
            for value in d.get('summary') or []:
                complete=value['valid']==value['total'] and (expected is None or value['total']==expected)
                self.validation.append(dict(update=update,tag=d['tag'],method=value['method'],metric=value['metric'],
                    interpolator=value['interpolator'],BD_rate=value['formal_BD'] if complete else None,
                    valid_subset_BD=value['formal_BD'],valid=value['valid'],total=value['total'],
                    expected_frames=expected,full_validation=complete))

    def status(self,stage,**extra):
        rows=list(self.rows.values());last=max(rows,key=lambda r:r['update']) if rows else None
        scores={}
        for v in self.validation:
            if v['method']=='Network' and v['interpolator']=='akima' and v['full_validation'] and v['BD_rate'] is not None:
                scores.setdefault(v['update'],{})[v['metric']]=v['BD_rate']
        complete={k:v for k,v in scores.items() if k is not None and set(v)=={'d1','d2'}}
        latest=complete[max(complete)] if complete else None;reference=complete.get(0);improved=None
        if reference is not None and complete and max(complete)>0:
            improved=all(latest[m]<=reference[m] for m in ('d1','d2')) and any(latest[m]<reference[m] for m in ('d1','d2'))
        atomic_json(self.out/'status.json',dict(stage=stage,updated_at_JST=datetime.now(JST).isoformat(),
            completed_optimizer_updates=last['update'] if last else 0,
            nonzero_policy_gradient_updates=sum(r.get('PG_l2',0)>0 for r in rows),
            nonzero_parameter_updates=sum(r.get('parameter_update_l2',0)>0 for r in rows),
            full_validation_measured=any(v['full_validation'] and v['BD_rate'] is not None for v in self.validation),
            plotting_seconds=self.plot_seconds,reference_validation=reference,latest_validation=latest,
            both_validation_metrics_improved=improved,
            step_definition='one completed trajectory and optimizer update; wall_seconds includes preparation; seconds is compute-only',**extra))

    def tables(self):
        rows=[self.rows[k] for k in sorted(self.rows)];atomic_csv(self.out/'training.csv',rows)
        atomic_csv(self.out/'validation.csv',self.validation)
        atomic_csv(self.out/'episodes.csv',self.episode_rows())

    def episode_rows(self):
        """全Stepが揃ったEpisodeだけを完了とし、実測Step値の平均を返す。"""
        rows=list(self.rows.values());steps=self.settings['steps_per_episode']
        episodes=[]
        for ep in sorted(set(r['episode'] for r in rows)):
            part=[r for r in rows if r['episode']==ep]
            complete=len(part)==steps and {r['step_in_episode'] for r in part}==set(range(1,steps+1))
            value=dict(episode=ep,updates=len(part),complete=complete)
            for key in ('Actual_compression_percent','Actual_RD_loss','Actor_loss','regularizer_loss',
                    'reward','root_reward','follow_gain','seconds','wall_seconds'):
                values=[r[key] for r in part if r.get(key) is not None]
                value['mean_'+key]=float(np.mean(values)) if values else None
            value['new_Actual_encodes']=sum(r.get('new_Actual_encodes',0) for r in part);episodes.append(value)
        return episodes

    def text(self,row):
        stamp=str(row.get('recorded_at_JST',''))[:19].replace('T',' ')
        return ('Epi%d/Step%d:%.4fs [Update %d] | %s JST | Actual=%s%% RD=%s Actor=%s | '
            'D1=%s D2=%s | RootR=%s FinalR=%s Follow=%s | Add=%d Prune=%d | '
            'PG=%s UpdateL2=%s Clip=%s | NextPhase=%s T=%s eps=%s | Compute=%.4fs Prepare=%s s' % (
            row['episode'],row['step_in_episode'],row.get('wall_seconds',row.get('seconds',0)),row['update'],stamp,
            fmt(row.get('Actual_compression_percent')),fmt(row.get('Actual_RD_loss')),fmt(row.get('Actor_loss')),
            fmt(row['D1_PSNR']),fmt(row['D2_PSNR']),fmt(row.get('root_reward')),fmt(row.get('reward')),fmt(row.get('follow_gain')),
            row['Add'],row['Prune'],fmt(row.get('PG_l2')),fmt(row.get('parameter_update_l2')),row.get('clipped'),
            row.get('next_phase'),fmt(row.get('next_temperature')),fmt(row.get('next_epsilon')),
            row.get('seconds',0),fmt(row.get('frame_preparation_seconds'))))

    def step_start(self,update,total,voxel):
        """前処理に時間がかかるStepも、開始時点でEpisodeと位置を表示する。"""
        steps=self.settings['steps_per_episode'];ep=(update-1)//steps+1;pos=(update-1)%steps+1
        print('Epi%d/Step%d: 開始 [Update %d/%d, voxel=%s]' % (ep,pos,update,total,voxel),flush=True)

    def record_step(self,record):
        started=time.perf_counter()
        row=flatten(record,self.settings);row['recorded_at_JST']=datetime.now(JST).isoformat();self.rows[row['update']]=row
        line=self.text(row);print(line,flush=True)
        with (self.out/'training.log').open('a') as stream:stream.write(row['recorded_at_JST']+' '+line+'\n')
        self.tables();self.status('training')
        episode_end=row['step_in_episode']==self.settings['steps_per_episode']
        completed=next((ep for ep in self.episode_rows() if ep['episode']==row['episode'] and ep['complete']),None)
        if episode_end and completed:
            summary='Episode%d 完了: %d Step | 平均Actual=%s%% RD=%s Actor=%s' % (
                row['episode'],completed['updates'],fmt(completed['mean_Actual_compression_percent']),
                fmt(completed['mean_Actual_RD_loss']),fmt(completed['mean_Actor_loss']))
            print(summary,flush=True)
            with (self.out/'training.log').open('a') as stream:stream.write(row['recorded_at_JST']+' '+summary+'\n')
        if row['update']==1 or row['update']%self.plot_every==0 or (episode_end and completed):self.render()
        self.status('training',last_monitor_seconds=time.perf_counter()-started)

    def record_validation(self,value):
        self.read_validation();self.tables()
        if value.get('summary') is None:print('Validation: diagnostic only; BD-rate未測定',flush=True)
        for row in self.validation:
            if row['tag']==value['tag'] and row['interpolator']=='akima':
                print('Validation checkpoint=%s %s %s BD-rate=%s%% valid=%s/%s full=%s' % (
                    row['update'],row['method'],row['metric'].upper(),fmt(row['BD_rate']),row['valid'],row['total'],row['full_validation']),flush=True)
        self.status('validation');self.render()

    def render(self):
        if not self.plots:return
        started=time.perf_counter()
        with preserve_rng():
            os.environ.setdefault('MPLCONFIGDIR',str(self.root/'tmp/matplotlib'))
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import pandas as pd
            rows=[self.rows[k] for k in sorted(self.rows)];frame=pd.DataFrame(rows)
            x=frame['update'] if rows else []
            def plot(ax,key,label=None,smooth=False):
                if not rows or key not in frame:return
                y=pd.to_numeric(frame[key],errors='coerce');ax.plot(x,y,label=label or key,alpha=.45 if smooth else .85)
                if smooth:ax.plot(x,y.rolling(8,min_periods=1).mean(),label=(label or key)+' SMA8')
            def save(fig,axes,name,xlabel='Optimizer update'):
                for ax in np.asarray(axes).flat:
                    ax.set_xlabel(xlabel);ax.grid(alpha=.2)
                    if ax.get_legend_handles_labels()[0]:ax.legend(fontsize=7)
                fig.tight_layout();temp=self.out/(name+'.tmp.png');fig.savefig(temp,dpi=120);plt.close(fig);temp.replace(self.out/(name+'.png'))
            fig,axes=plt.subplots(6,1,figsize=(12,24))
            for ax,key in zip(axes.flat,('Actual_compression_percent','Actual_RD_loss','Actor_loss','reward','follow_gain','regularizer_loss')):
                plot(ax,key,smooth=True);ax.set_title(key)
            save(fig,axes,'losses')
            # 未完了Episodeを平均曲線に混ぜず、横軸をEpisode番号にする。
            episodes=[ep for ep in self.episode_rows() if ep['complete']]
            fig,axes=plt.subplots(3,1,figsize=(12,12))
            for ax,key,title in zip(axes,('Actual_compression_percent','Actual_RD_loss','Actor_loss'),
                    ('Actual compression loss (%)','Actual RD loss','Actor loss')):
                if episodes:ax.plot([ep['episode'] for ep in episodes],[ep['mean_'+key] for ep in episodes],'o-',label='Episode mean')
                else:ax.text(.5,.5,'No completed episodes',ha='center',transform=ax.transAxes)
                from matplotlib.ticker import MaxNLocator
                ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.set_title(title);ax.set_ylabel('Mean loss')
            save(fig,axes,'episode_losses',xlabel='Episode')
            fig,axes=plt.subplots(3,1,figsize=(12,12))
            for key in ('Add','Prune'):plot(axes[0],key)
            axes[0].set_title('Executed X0 operations / trajectory (Count included)')
            for family in ('Stop','Count','Add','Prune','Swap','FineAdd','FinePrune'):
                plot(axes[1],'executed_'+family,family);plot(axes[2],'probability_'+family,family)
            axes[1].set_title('Executed actions');axes[2].set_title('Follow Family probability (Root excluded)');save(fig,axes,'operations')
            fig,axes=plt.subplots(4,1,figsize=(12,16))
            for key in ('Root','Family','Where','Amount'):plot(axes[0],key+'_PG_l2',key)
            axes[0].set_title('Policy gradient by decision')
            for key in ('gradient_before_clip','gradient_after_clip'):plot(axes[1],key)
            axes[1].axhline(self.settings.get('clip',5),linestyle='--',color='r',label='clip limit');axes[1].set_title('Gradient L2')
            plot(axes[2],'parameter_update_l2');axes[2].set_title('Actual parameter change L2')
            plot(axes[3],'root_coarse_KL');axes[3].set_title('Root KL after update');save(fig,axes,'gradients')
            fig,axes=plt.subplots(2,1,figsize=(12,8))
            for ax,metric in zip(axes,('d1','d2')):
                for method in ('Network','Root_only'):
                    for interp,style in (('akima','o-'),('pchip','.--')):
                        vals=sorted([v for v in self.validation if v['metric']==metric and v['method']==method and v['interpolator']==interp
                            and v['full_validation'] and v['BD_rate'] is not None and v['update'] is not None],key=lambda v:v['update'])
                        if vals:ax.plot([v['update'] for v in vals],[v['BD_rate'] for v in vals],style,label=method+' '+interp)
                ax.set_title(metric.upper()+' full 9-point Validation');ax.set_ylabel('BD-rate (%)')
                if not ax.lines:ax.text(.5,.5,'Not measured',ha='center',transform=ax.transAxes)
            save(fig,axes,'validation')
            fig,axes=plt.subplots(2,1,figsize=(12,8))
            for key in ('seconds','frame_preparation_seconds','proposal_seconds','codec_seconds'):plot(axes[0],key)
            axes[0].set_title('Update and preparation time (separate)');axes[0].set_ylabel('Seconds')
            for key in ('decisions','new_Actual_encodes'):plot(axes[1],key)
            axes[1].set_title('Decisions and fresh Actual evaluations');save(fig,axes,'timing')
            fig,axes=plt.subplots(2,1,figsize=(12,8))
            for key in ('next_temperature','next_epsilon','next_phase'):plot(axes[0],key)
            axes[0].set_title('Next-sample exploration settings')
            for key in ('D1_PSNR','D2_PSNR','Root_D1_PSNR','Root_D2_PSNR'):plot(axes[1],key)
            axes[1].set_title('Training PSNR (different inputs / voxels)');save(fig,axes,'quality_exploration')
        self.plot_seconds+=time.perf_counter()-started

    def finish(self,stage='finished',**extra):
        self.read_validation();self.tables();self.render();self.status(stage,**extra)

    def backfill(self):
        # 過去の実測から新しいmonitor成果物だけを作る。元reportやcheckpointは更新しない。
        path=self.out/'training.log'
        if not path.exists():
            with path.open('x') as stream:
                for key in sorted(self.rows):stream.write(self.rows[key]['recorded_at_JST']+' [saved record] '+self.text(self.rows[key])+'\n')
        self.finish('saved_records');print('Route9 logs / plots: '+str(self.out),flush=True)
