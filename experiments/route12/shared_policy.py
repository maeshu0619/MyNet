"""Shared two-proposal algorithm. Zero exploration is exactly legacy inference."""
import hashlib
import torch
from experiments.route10.proposal import Decision
from experiments.route10.evaluation import choose
from .integrated_policy import Models as Inherited


def proposals(corpus, preview, state, actor, rng=None, epsilon=0., temperature=1., stochastic=None):
    if state.q < 1.75:return [],[]
    out,banned,seen,draws=[],[],set(),[]
    for _ in range(2):
        draw=Decision(actor,rng,epsilon,temperature,greedy=(epsilon==0. if stochastic is None else not stochastic))
        value=state.actions().propose(draw,banned=banned,allow_keep=False)
        if value is None:break
        points,plan,x=value
        banned.append(tuple(plan['source'][0]))
        # Preserve latent likelihood even if Native-equivalent candidates collide.
        draws.append(draw)
        identity=corpus.space_digest(state,points)
        if identity not in seen:
            seen.add(identity)
            out.append(dict(points=points,plan=plan,x=x,id=identity,
                            features=preview.features(state,points,identity),
                            probability=float(torch.stack(draw.logp).sum().detach().exp())))
    return out,draws


def select(options,scorer,rng=None,epsilon=0.,record_branch=False):
    exploit=choose(options,scorer)
    exploit_index=next((i+1 for i,v in enumerate(options) if v is exploit),0)
    p=torch.full((len(options)+1,),epsilon/(len(options)+1))
    p[exploit_index]+=1-epsilon
    branch=None
    if record_branch:
        branch=epsilon>0 and float(torch.rand((),generator=rng))<epsilon
        index=int(torch.randint(len(p),(),generator=rng)) if branch else exploit_index
    else:index=exploit_index if epsilon==0 else int(torch.multinomial(p,1,generator=rng))
    return (options[index-1] if index else None),dict(index=index,exploit_index=exploit_index,
               selection_probability=float(p[index]),selection_distribution=p.tolist(),exploration_branch=branch,
               deviated_from_greedy=index!=exploit_index)


def completed_plan(state,choice):
    if choice is None:return state.first_plan
    key=hashlib.sha256(choice['points'].tobytes()).hexdigest()
    return state.actions().compiled[key]


class Models(Inherited):
    @torch.no_grad()
    def second_forward(self,corpus,preview,state):
        options,_=proposals(corpus,preview,state,self.second['actor'])
        return options,select(options,self.second['scorer'])[0]
