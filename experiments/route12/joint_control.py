"""Bounded, stage-local LR response. State lives in optimizer groups."""
def stage_at(step,cfg):
    ratio=step/max(1,cfg['horizon'])
    return 1 if ratio<cfg['joint_boundaries'][0] else 2 if ratio<cfg['joint_boundaries'][1] else 3

def adjust(opts,kls,step):
    actions={}
    for stage,opt in opts.items():
        kl=kls.get(stage,0.)
        for group in opt.param_groups:
            last=group.get('joint_adjusted_at',-100)
            if step-last<100:continue
            scale=group.get('lr_scale',1.)
            if kl>.05 and scale>.05:
                group['lr_scale']=max(.05,scale*.5);group['joint_adjusted_at']=step;actions[stage]='reduce'
            elif kl<.005 and scale<1.:
                group['lr_scale']=min(1.,scale*1.25);group['joint_adjusted_at']=step;actions[stage]='recover'
    return actions
