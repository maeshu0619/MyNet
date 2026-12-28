"""Publish all new monitoring panels without changing legacy publish behavior."""
from .logging import publish as legacy_publish
from experiments.route11.runtime import record


def publish(root,log_root):
    txt=legacy_publish(root,log_root)
    prefix=txt.stem
    for name in ('compression','geometry','measured_rd','learning_losses','exploration','actions','gradients','time'):
        link=txt.parent/(prefix+'_'+name+'.png');target=(root/(name+'.png')).resolve()
        if link.is_symlink() and link.resolve()==target:continue
        if link.exists() or link.is_symlink():raise FileExistsError(link)
        link.symlink_to(target)
    import json
    if json.loads((root/'config.json').read_text()).get('probe_every'):
        for suffix in ('.png','.csv'):
            link=txt.parent/(prefix+'_policy_probe'+suffix);target=(root/('policy_probe'+suffix)).resolve()
            if link.is_symlink() and link.resolve()==target:continue
            if link.exists() or link.is_symlink():raise FileExistsError(link)
            link.symlink_to(target)
    return txt
