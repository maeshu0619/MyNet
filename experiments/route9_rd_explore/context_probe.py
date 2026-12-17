"""算術符号化を呼ばず、編集後のNative SOPA確率を再計算して照合する。"""

import argparse
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from experiments.route9.fused_sopa import pyramid
from utils.bdrate.io import save_json
from utils.bdrate.route5_actual import default_settings

REPO = Path(__file__).resolve().parents[2]


def read_json(path):
    return json.loads(path.read_text())


def load_codec():
    settings = default_settings("cpu")
    path = REPO.parent / "compress/octree/SparsePCGC/encoder_multiple.py"
    spec = importlib.util.spec_from_file_location("rd_explore_sopa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encoder = module.SparsePCGCEncoder(
        SimpleNamespace(
            device="cpu",
            mode="dense_lossy",
            ckptdir=Path(settings["sp_checkpoint"]),
            ckptdir_ae=Path(settings["sp_ae_checkpoint"]),
            ckptdir_sr=Path(settings["sp_sr_checkpoint"]),
        )
    )
    encoder.coder.basic_coder.model.eval().requires_grad_(False)
    return encoder.coder


def observe(coder, grid):
    import MinkowskiEngine as ME
    import torch
    from data_utils.sparse_tensor import isin, sort_sparse_tensor

    t = time.perf_counter()
    basic = coder.basic_coder
    x = basic.load_data(grid, voxel_size=1.0, posQuantscale=1)
    low, _, counts = coder.downscale(x, scale_AE=0, scale_SR=2)
    levels, header = pyramid(basic, low)
    coarse = torch.from_numpy(basic.bit2num(header).astype(np.int32))
    coarse, feats = ME.utils.sparse_collate([coarse], [torch.ones(len(coarse), 1)])
    decoded = ME.SparseTensor(features=feats, coordinates=coarse, device="cpu")
    up = basic.model.upsampler
    layer_nll = []
    f_coords, f_probs = [], []
    for expected in reversed(levels):
        scaled = ME.SparseTensor(
            features=decoded.F, coordinates=decoded.C * 2, tensor_stride=2, device="cpu"
        )
        slices = up.split(up.block_in(scaled))
        out, nll = None, [0.0, 0.0]
        for block, stage in zip(up.block_list, slices):
            # 推論時に候補X2の占有は既知。算術符号の復号値を参照しない。
            out, cls = up.basic_module(block, up.classifier, stage, out, expected)
            cls = sort_sparse_tensor(cls)
            prob = torch.sigmoid(cls.F).detach().cpu().reshape(-1).numpy()
            occupied = isin(cls.C, expected.C).cpu().numpy().astype(bool)
            safe = np.clip(prob.astype(np.float64), 1e-12, 1 - 1e-12)
            nll[0] -= float(np.log2(safe[occupied]).sum())
            nll[1] -= float(np.log2(1 - safe[~occupied]).sum())
            if expected is levels[0]:
                f_coords.append(cls.C[:, 1:].cpu().numpy())
                f_probs.append(prob)
        decoded = ME.SparseTensor(
            features=torch.ones(len(out), 1),
            coordinate_map_key=out.coordinate_map_key,
            coordinate_manager=out.coordinate_manager,
            device="cpu",
        )
        layer_nll.append(nll)
    return dict(
        ordered=decoded.C.cpu().numpy(),
        coords=np.concatenate(f_coords) if f_coords else np.empty((0, 3)),
        probs=np.concatenate(f_probs) if f_probs else np.empty(0),
        levels_nll=list(reversed(layer_nll)),
        counts=counts,
        seconds=time.perf_counter() - t,
    )


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--run", type=Path)
    kind.add_argument("--requests", type=Path)
    args = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    c = load_codec()
    if args.requests:
        for request in read_json(args.requests):
            dest = Path(request["output"])
            if dest.is_file():
                continue
            with torch.inference_mode():
                value = observe(c, request["grid"])
            np.savez(dest, **value)
            print(str(dest), value["seconds"], flush=True)
        return
    records = []
    # 同じ幅の基準と候補を固定し、事後に有利な候補だけを抽出しない。
    for group in (args.run, args.run / "collapse"):
        for series, q in (
            ("loot", "2.25"),
            ("BlueBackpack", "2.25"),
            ("ElegantDance", "4.0"),
        ):
            for f in group.glob(f"cases/*_{series}_*/{q}/joint.json"):
                for name, row in (
                    ("anchor", read_json(f.parent / "baseline.json")["anchor"]),
                    ("joint", read_json(f)["row"]),
                ):
                    with torch.inference_mode():
                        values = observe(c, row["grid"])
                    actual = row["actual"]
                    ordered = np.array_equal(values["ordered"], np.load(actual["low"]))
                    with np.load(actual["native_context"]) as old:
                        coordinates = np.array_equal(values["coords"], old["coords"])
                        probability = np.array_equal(
                            values["probs"], old["probability"]
                        )
                    result = dict(
                        experiment=group.name,
                        series=series,
                        q=float(q),
                        mode=name,
                        ordered_x2_exact=ordered,
                        context_coordinates_exact=coordinates,
                        probabilities_exact=probability,
                        entropy_encode_calls=0,
                        entropy_decode_calls=0,
                        seconds=values["seconds"],
                        levels_float_nll=values["levels_nll"],
                    )
                    records.append(result)
                    print(result, flush=True)
    if not records:
        raise ValueError("照合ケースなし")
    save_json(args.run / "context_probe.json", records)


if __name__ == "__main__":
    main()
