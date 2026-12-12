"""少数の空間的代表を共有Actorで集約し、Familyを一候補に依存させない。"""
import math
import time
import numpy as np
import torch
from experiments.route9.geometry import SparseState
from experiments.route9.sampling import categorical,kl,pick,location
from experiments.route8.selfplay.actions import SLOTS


class AggregateState(SparseState):
    def tensors(self,rows,role,remaining,descriptors=None):
        inputs=list(super().tensors(rows,role,remaining,descriptors))
        # 複数セル編集では、中心一親だけでなく全変更親のmaskを同じ次元へ集約する。
        if role==2:
            for i,a in enumerate(rows):
                changed=a.get('activated',[])+a.get('removed',[])
                if not changed:continue
                parents=np.unique(np.asarray(changed,np.int64)//2,axis=0)
                before=[];after=[]
                gone=set(map(tuple,a.get('removed',[])));new=set(map(tuple,a.get('activated',[])))
                for parent in parents:
                    cells=parent*2+SLOTS
                    before.append([tuple(c) in self.occupied for c in cells])
                    after.append([(tuple(c) in self.occupied and tuple(c) not in gone) or tuple(c) in new for c in cells])
                inputs[3][i,9:17]=torch.tensor(np.mean(before,axis=0),dtype=torch.float32)
                inputs[3][i,17:25]=torch.tensor(np.mean(after,axis=0),dtype=torch.float32)
                # 初期重みが0の判断条件層へ、親の共有度と編集領域の広がりも渡す。
                # 同じ編集数で平均maskが一致しても、異なる配置を区別できるようにする。
                cells=np.asarray(changed,np.float64)
                inputs[4][i,4]=np.log1p(len(parents))/np.log(65)
                inputs[4][i,5]=float(np.mean(np.sum(before,axis=1)==1))
                inputs[4][i,7]=float(np.sqrt(np.mean(np.sum((cells-cells.mean(0))**2,axis=1)))/max(np.linalg.norm(self.extent),1))
        return tuple(inputs)

    def templates(self,family,c,scopes):
        rows=super().templates(family,c,scopes)
        if family=='Add':
            # 新規X2内でX1保存数への影響が異なる二つの合法配置もPolicyに選ばせる。
            # どちらがRDに有利かは固定せず、同じActual報酬で学習する。
            originals=list(rows)
            for raw in originals:
                for separate in (False,True):
                    additions=[];valid=True
                    for first in np.asarray(raw['add'],np.int64):
                        if separate:
                            alternatives=(first//4*4+np.asarray(list(np.ndindex(4,4,4))))
                            mask=np.any(alternatives//2!=first//2,axis=1)
                        else:
                            alternatives=first//2*2+SLOTS
                            mask=np.any(alternatives!=first,axis=1)
                        mask &= np.all(alternatives>=self.lower,1)&np.all(alternatives<=self.upper,1)
                        alternatives=alternatives[mask]
                        if not len(alternatives):valid=False;break
                        second=alternatives[np.argmin(((alternatives-first)**2).sum(1))]
                        additions.extend([first,second])
                    if valid:
                        row=self.row(family,[],additions,c)
                        if row:row.update(scope=raw['scope'],layout='two_X1' if separate else 'one_X1');rows.append(row)
        # 同じX2数でも異なる親間配置を選べる。Actualで良否を決め、固定優先順位にしない。
        if family in ('Add','Prune') and len(self.leaves[family])>1:
            leaves=self.leaves[family];c=np.asarray(c)
            distance=((leaves-c)**2).sum(1)
            for scope in scopes:
                if scope<4:continue
                local=leaves[np.argsort(distance,kind='stable')[:min(len(leaves),scope*4)]]
                same=np.all(local//2==c//2,axis=1)
                indices=np.r_[np.flatnonzero(same),np.flatnonzero(~same)][:scope]
                selected=local[indices]
                if family=='Add':add=np.asarray([self.representative(v) for v in selected]);remove=[]
                else:remove=np.concatenate([self.group(v) for v in selected]);add=[]
                row=self.row(family,remove,add,c)
                if row:row.update(scope=len(selected),layout='shared_parent');rows.append(row)
        seen={}
        for a in rows:
            key=(tuple(map(tuple,a['remove'])),tuple(map(tuple,a['add'])))
            if key not in seen:seen[key]=a
        return list(seen.values())


def choose_follow(model,env,phase,config,settings,budget,greedy):
    start=time.perf_counter();state=AggregateState(env,budget)
    remaining=(config['max_decisions']-phase)/config['max_decisions']
    count_rows=state.count_rows()
    stop=dict(kind='Count',family='Stop',n0=state.n0,n1=state.n1,ratio0=1.,ratio1=1.)
    proxies=[[stop]];names=['Stop']
    if count_rows:proxies.append(count_rows);names.append('Count')
    for name,leaves in state.leaves.items():
        if not len(leaves):continue
        ids=sorted(set([0,len(leaves)//2,len(leaves)-1]));rows=[]
        for index in ids:rows.extend(state.templates(name,leaves[index],(1,)))
        if rows:proxies.append(rows);names.append(name)
    family_values=[];scored=0
    for rows in proxies:
        z=model(*state.tensors(rows,0,remaining))/settings['temperature']
        family_values.append(torch.logsumexp(z,0)-math.log(len(rows)));scored+=len(rows)
    family=categorical(torch.stack(family_values),1.,settings['epsilon'])
    i=pick(family,greedy);name=names[i];lp=family.log_prob(torch.tensor(i));parts={'Family':lp};reg=kl(family)
    path=[];amount_count=0
    if name=='Stop':action=stop
    else:
        if name=='Count':rows=count_rows
        else:
            coordinate,w,wreg,path,n=location(model,state,name,settings,remaining,greedy)
            lp=lp+w;parts['Where']=w;reg=reg+wreg;scored+=n
            rows=state.templates(name,coordinate,config['scopes'])
        values=model(*state.tensors(rows,2,remaining));scored+=len(rows);amount_count=len(rows)
        prior=None
        if name=='Count':
            delta=values.new_tensor([(r['ratio0']-1)**2+(r['ratio1']-1)**2 for r in rows])
            prior=(-delta/(2*settings['count_width']**2)).softmax(0)
        amount=categorical(values,settings['temperature'],settings['epsilon'],prior)
        j=pick(amount,greedy);part=amount.log_prob(torch.tensor(j));parts['Amount']=part;lp=lp+part;reg=reg+kl(amount);action=rows[j]
    audit=dict(action=action,family_probability=dict(zip(names,map(float,family.probs.detach()))),
               location_path=path,proposal='multi-region log-mean Family; full edited-parent mask',
               scored_candidates=scored,materialized_templates=amount_count,proposal_seconds=time.perf_counter()-start)
    return action,dict(logp=lp,parts=parts,regularizer=reg),audit
