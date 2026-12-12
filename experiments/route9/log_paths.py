"""Route1と同じ日付別ログ配置。稼働中の旧runは移動せずsymlinkで公開する。"""
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import re

JST=timezone(timedelta(hours=9))
LOG_ROOT=Path('/data/maejima/log')
EXPERIMENT_ROOT=LOG_ROOT/'independent_experiments'
FILES={'.txt':'console.log','_epi_loss.png':'episode_losses.png','_step_loss.png':'losses.png',
    '_epi_metrics.csv':'episodes.csv','_training.csv':'training.csv','_gradients.png':'gradients.png',
    '_point_edits.png':'operations.png','_validation.png':'validation.png','_timing.png':'timing.png',
    '_status.json':'status.json'}


def default_run_root(log_root=LOG_ROOT,now=None):
    now=(now or datetime.now(JST)).astimezone(JST)
    parent=Path(log_root)/now.strftime('%Y%m%d')/'MyNetwork_train'/'SparsePCGC'
    name=now.strftime('%H%M%S')+'_route9';root=parent/name;index=0
    while root.exists() or root.is_symlink():
        index+=1;root=parent/(name+'_%02d'%index)
    return root


def allowed_root(root,log_root=LOG_ROOT):
    root=Path(root).resolve();logs=Path(log_root).resolve()
    return EXPERIMENT_ROOT in root.parents or (root.parent.name=='SparsePCGC' and
        root.parent.parent.name=='MyNetwork_train' and re.fullmatch(r'\d{8}',root.parent.parent.parent.name) is not None
        and root.parent.parent.parent.parent==logs)


def publish(root,log_root=LOG_ROOT):
    root=Path(root).resolve();logs=Path(log_root).resolve()
    if root.parent.name=='SparsePCGC' and root.parent.parent.name=='MyNetwork_train' and root.parent.parent.parent.parent==logs:
        parent=root.parent;name=root.name
    else:
        matched=re.fullmatch(r'route9_(\d{8})_(\d{6})',root.name)
        if matched:day,stamp=matched.groups()
        else:
            created=json.loads((root/'protocol.json').read_text())['created_JST']
            when=datetime.fromisoformat(created).astimezone(JST);day,stamp=when.strftime('%Y%m%d'),when.strftime('%H%M%S')
        parent=logs/day/'MyNetwork_train'/'SparsePCGC';name=stamp+'_route9'
    parent.mkdir(parents=True,exist_ok=True);index=0
    def same(path,target):return path.is_symlink() and path.resolve()==target.resolve()
    while True:
        prefix=name+('_%02d'%index if index else '');view=parent/prefix
        targets={parent/(prefix+suffix):root/'monitor'/filename for suffix,filename in FILES.items()}
        occupied=(view!=root and (view.exists() or view.is_symlink()) and not same(view,root))
        occupied |= any((path.exists() or path.is_symlink()) and not same(path,target) for path,target in targets.items())
        if not occupied:break
        index+=1
    if view!=root and not view.is_symlink():view.symlink_to(root,target_is_directory=True)
    for path,target in targets.items():
        if not path.is_symlink():path.symlink_to(target)
    return dict(run_root=str(root),dated_run=str(view),console=str(parent/(prefix+'.txt')),
        episode_plot=str(parent/(prefix+'_epi_loss.png')))
