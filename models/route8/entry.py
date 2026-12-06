"""Route1〜7の状態を変更しない、Route8専用の早期分岐。"""
def requested(argv):
    value=None
    for i,t in enumerate(argv):
        if t in ('--test_route','--test-route') and i+1<len(argv):value=argv[i+1]
        elif t.startswith(('--test_route=','--test-route=')):value=t.split('=',1)[1]
    return str(value).strip()=='8'

def main():
    import os,sys
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
    mode='v2';args=sys.argv[1:];clean=[];i=0
    while i<len(args):
        if args[i]=='--route8-mode':mode=args[i+1];i+=2;continue
        if args[i].startswith('--route8-mode='):mode=args[i].split('=',1)[1];i+=1;continue
        clean.append(args[i]);i+=1
    if mode not in ('v2','self','self-v1','legacy'):raise ValueError('--route8-mode は v2 / self / self-v1 / legacy')
    sys.argv=[sys.argv[0]]+clean
    if mode=='legacy':from experiments.route8.run import main as run
    elif mode in ('self','self-v1'):from experiments.route8.selfplay.run import main as run
    else:from experiments.route8.selfplay_v2.run import main as run
    run()
