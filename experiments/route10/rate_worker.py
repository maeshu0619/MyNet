"""研究側のmodels名前空間と分離した、常駐CPU確定長計算。"""

from contextlib import redirect_stdout
import json
import sys
import traceback

import numpy as np
import torch

from experiments.route9_patch_rd.rate import recompute
from experiments.route9_rd_explore.context_probe import load_codec


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    with redirect_stdout(sys.stderr):
        codec = load_codec()
    print("@R10 " + json.dumps({"ready": True}), flush=True)
    for message in sys.stdin:
        try:
            grid, order = json.loads(message)
            with redirect_stdout(sys.stderr), torch.inference_mode():
                values = recompute(codec, grid)
                np.save(order, values.pop("native_order"))
            response = {"result": values}
        except Exception:
            response = {"error": traceback.format_exc()}
        print("@R10 " + json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
