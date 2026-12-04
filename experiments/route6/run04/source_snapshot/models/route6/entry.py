"""既存Routeに副作用を与えない明示的な起動分岐。"""


def requested(argv):
    value = None
    for i, token in enumerate(argv):
        if token in ('--test_route', '--test-route') and i + 1 < len(argv):
            value = argv[i + 1]
        elif token.startswith(('--test_route=', '--test-route=')):
            value = token.split('=', 1)[1]
    return str(value).strip() == '6'


def main():
    import os
    import sys
    # CPU検証が共有GPUにCUDA contextを作らないよう、torch import前に分離する。
    def option(name, default):
        result = default
        for i, token in enumerate(sys.argv[1:]):
            if token == name and i+2 < len(sys.argv): result = sys.argv[i+2]
            elif token.startswith(name+'='): result = token.split('=',1)[1]
        return result
    if option('--device','cpu') == option('--codec-device','cpu') == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from .runtime import main as run
    run()
