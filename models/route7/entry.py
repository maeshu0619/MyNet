"""旧Routeの引数・乱数状態へ影響しない明示起動。"""


def requested(argv):
    value = None
    for i, token in enumerate(argv):
        if token in ('--test_route', '--test-route') and i + 1 < len(argv):
            value = argv[i + 1]
        elif token.startswith(('--test_route=', '--test-route=')):
            value = token.split('=', 1)[1]
    return str(value).strip() == '7'


def main():
    import os
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    from experiments.route7_distill.run import main as run
    run()
