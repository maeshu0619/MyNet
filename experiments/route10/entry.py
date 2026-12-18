"""Route番号10だけを遅延dispatchする。"""


def route10_args(argv):
    for index, token in enumerate(argv):
        if token in ("--test_route", "--test-route") and argv[
            index + 1 : index + 2
        ] == ["10"]:
            return argv[:index] + argv[index + 2 :]
        if token in ("--test_route=10", "--test-route=10"):
            return argv[:index] + argv[index + 1 :]
    return None
