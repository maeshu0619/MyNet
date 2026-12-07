"""経過Stepだけで探索を絞らず、Actualの発見率と方策不確実性を監視する。"""
import numpy as np


class Curriculum:
    def __init__(self,config):
        self.config=config;self.phase=1;self.entered=0;self.history=[]
        self.temperature=config['initial_temperature'];self.epsilon=config['initial_epsilon']
    def settings(self,evaluation=False):
        if evaluation:return dict(temperature=2.,epsilon=.10,count_width=.02,phase=self.phase)
        return dict(temperature=self.temperature,epsilon=self.epsilon,
            count_width={1:.04,2:.025,3:.01}[self.phase],phase=self.phase)
    def observe(self,step,record):
        follows=record['actions'][1:];families={a['action']['family'] for a in follows}
        good=sum(a['gain']>0 and a['action']['family']!='Stop' and not a['invalid'] and not a['outside_support'] for a in follows)
        ps=[list(a['family_probability'].values()) for a in follows]
        uncertainty=float(np.mean([-sum(p*np.log(max(p,1e-30)) for p in row)/max(np.log(len(row)),1e-6) for row in ps])) if ps else 0.
        self.history.append(dict(reward=record['final_reward'],good=good,follow_gain=sum(a['gain'] for a in follows),
            families=sorted(families),uncertainty=uncertainty))
        w=self.config['adapt_window'];recent=self.history[-w:];previous=self.history[-2*w:-w]
        discovered=sum(x['good'] for x in recent);covered=set(f for x in recent for f in x['families'])
        successful=sum(x.get('follow_gain',0)>0 for x in recent)
        mean_follow=float(np.mean([x.get('follow_gain',0) for x in recent]))
        if self.phase==1 and step>=self.config['min_broad_updates'] and len(covered)>=4:
            self.phase=2;self.entered=step;self.temperature=self.config['initial_temperature']*.8;self.epsilon=self.config['initial_epsilon']*.75
        elif self.phase==2 and step-self.entered>=self.config['min_improve_updates'] and discovered>=4 and successful>=4 and mean_follow>0 and previous:
            if np.mean([x['reward'] for x in recent])>np.mean([x['reward'] for x in previous]):
                self.phase=3;self.entered=step;self.temperature=self.config['initial_temperature']*.68;self.epsilon=self.config['initial_epsilon']*.5
        elif self.phase==3 and len(recent)==w:
            if not discovered or mean_follow<=0:
                # 改善を失った場合は探索を戻す。良い行動の履歴を推論へ持ち込まない。
                self.temperature=min(self.config['initial_temperature'],self.temperature+.05);self.epsilon=min(self.config['initial_epsilon'],self.epsilon+.02)
            elif step%w==0 and previous and np.mean([x['reward'] for x in recent])>=np.mean([x['reward'] for x in previous]):
                self.temperature=max(1.,self.temperature*.95);self.epsilon=max(self.config['minimum_epsilon'],self.epsilon*.95)
        return dict(discovered=discovered,successful_follow_plans=successful,mean_follow_gain=mean_follow,
            covered=sorted(covered),uncertainty=uncertainty,**self.settings())
    def state(self):return dict(phase=self.phase,entered=self.entered,history=self.history,temperature=self.temperature,epsilon=self.epsilon)
    def load(self,x):self.__dict__.update(x)
