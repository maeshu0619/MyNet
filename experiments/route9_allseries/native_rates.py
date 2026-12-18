"""別PythonプロセスでNativeのSOPA重みを開いて出力長だけ計算する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.route9_patch_rd.rate import recompute
from experiments.route9_rd_explore.context_probe import load_codec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    codec = load_codec()
    plan = json.loads((a.folder / "rates_plan.json").read_text())
    out = {}
    for key, value in plan.items():
        with torch.inference_mode():
            row = recompute(codec, value["grid"])
        low = Path(value["order"])
        np.save(low, row.pop("native_order"))
        out[key] = row
    (a.folder / "rates.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
