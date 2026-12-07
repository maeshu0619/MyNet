"""9を明示したときだけ新しいrunnerへ分岐する。"""
def requested(argv):
    value=None
    for i,t in enumerate(argv):
        if t in ('--test_route','--test-route') and i+1<len(argv):value=argv[i+1]
        elif t.startswith(('--test_route=','--test-route=')):value=t.split('=',1)[1]
    return str(value).strip()=='9'


def main():
    import sys
    args=[];i=0
    while i<len(sys.argv[1:]):
        t=sys.argv[1:][i]
        if t in ('--test_route','--test-route'):i+=2;continue
        if t.startswith(('--test_route=','--test-route=')):i+=1;continue
        args.append(t);i+=1
    from experiments.route9.run import main as run
    run(args)
