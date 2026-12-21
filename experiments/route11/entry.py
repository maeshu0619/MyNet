"""Route番号11だけを遅延dispatchする。"""


def route11_args(argv):
    for index, token in enumerate(argv):
        if token in ("--test_route", "--test-route") and argv[
            index + 1 : index + 2
        ] == ["11"]:
            return argv[:index] + argv[index + 2 :]
        if token in ("--test_route=11", "--test-route=11"):
            return argv[:index] + argv[index + 1 :]
    return None
