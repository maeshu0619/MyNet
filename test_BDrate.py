#!/usr/bin/env python3
"""Actual encode/decode + MPEG D1/D2 + BD-rate, with automatic Excel export.

Run: python test_BDrate.py
The editable settings below select the checkpoint, Original GT and metrics.
CLI --input / --input-dir overrides the configured dataset-frame selection.

Use --identity-control for a codec/metric self-test, NOT trained MINE evidence.
See reports/20261019_bdrate_evaluation.md for protocol and limitations.
"""
from pathlib import Path
import argparse
import json
import sys

# ---------- 1. 学習済みモデル（日時・保存名・学習時の推論経路） ----------
# Existing args.py, Network, training code and checkpoints are not modified.
model_date = "20261104"
model_time = "174041"
model_name = "candidate_loss_joint"  # このrunに実在する保存名。bestへの昇格を意味しない。
checkpoint = ""  # empty: resolve using existing args.py checkpoint convention
compression = "SparsePCGC"       # codec used for BOTH RD curves
network_compression = "SparsePCGC"  # architecture/config under which MINE was trained
network_dataset = "8i"  # Original test.py dataset family (8i / MVUB / UVG)
network_extra_args = ["--test_route", "false", "--test_force_single_plan_student", "false"]
# True only for a NEW shared-condition checkpoint trained by --test_route True.
# Existing 20261104/174041 remains a single-condition checkpoint.
conditioned_network = False
# None preserves the existing checkpoint route. 4: frozen Route-1 checkpoint,
# quantize -> Network on unit grid -> Codec -> serialized inverse scaling.
# Route 4 defaults to args.py's route4_model_date/time/name. Override any of
# them with --model-date/--model-time/--model-name (e.g. --model-name 42).
test_route = None

# ---------- 2. 評価するOriginal GT（Networkの出力PLYを入力しない） ----------
dataset_name = ""  # 空ならdataset familyと選択条件をExcelの評価名へ記録する。
evaluation_root = ""  # 空なら既存のdata/ground/{network_dataset}。
evaluation_sequences = None  # None=全sequence。例: ["loot", "soldier"]。
evaluation_frame_indices = [150]  # 各sequenceをファイル名順に並べた0始まりのindex。
# 既定8iは4sequence×1frame。増やす例: [50, 100, 150, 200, 250]。
# Noneなら全frame。訓練との独立性は対象モデルのmanifestで確認すること。
point_clouds = []  # 任意のGTを直接指定する場合。このlistを優先する。

# ---------- 3. Geometry評価 ----------
normals_files = []  # Same order/coordinates as GT; omit only with d1_only=True.
geometry_resolution = 1023  # 既定の8i vox10。別の座標精度へ変更したら明示的に合わせる。
d1_only = True  # 既定GTに法線がないためD1のみ。D2は正しいGT法線と共に明示指定する。

# ---------- 4. Codec・RD曲線・出力 ----------
codec_device = "cuda"  # CPUで実行する場合は"cpu"。
# 選択モデル20261104/174041の訓練条件。AE/SRはRD点間で変更しない。
sparsepcgc_scale_ae = 0
sparsepcgc_scale_sr = 2
sparsepcgc_native_bit_depth = 10  # 訓練時m=8。mはbit_depth-AE-SRで整合させる。
# AE/SR固定でBD-rateを測るためのCodec量子化設定。Native実装のvoxel_sizeを使う。
# 1.0の点が訓練時の量子化条件。他の点はRD曲線用に量子化だけを変更する。
sparsepcgc_voxel_sizes = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
rate_points = None  # None=上記の固定AE/SR sweep。他Codecは既存preset。明示listは優先。
coarse_point_indices = None  # Dense run: select six indices for interpolation audit
output_directory = ""  # empty: existing log_root/YYYYMMDD/MyNetwork_test_BDrate/codec/run


def parse_args(argv=None):
    from utils.bdrate.codecs import ROOT, default_points, validate_points
    from models.utils.config.args import _LOG_ROOT, _DATA_ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", nargs="+", default=point_clouds, help="Explicit held-out Original GT files; alternative: --input-dir")
    p.add_argument("--input-dir", help="Explicit evaluation dataset directory; never inferred from --dataset")
    p.add_argument("--input-pattern", default="**/*.ply", help="Glob relative to --input-dir (default: recursive PLY)")
    p.add_argument("--max-clouds", type=int, help="Optional limit after stable relative-path sorting; default: all matches")
    p.add_argument("--normals", nargs="*", default=normals_files, help="One unit-normal PLY per GT, in same order")
    p.add_argument("--normals-dir", help="GT-normal directory mirroring --input-dir filenames and subdirectories")
    p.add_argument("--resolution", type=float, help="MPEG intrinsic resolution; file preset uses geometry_resolution")
    metric_mode = p.add_mutually_exclusive_group()
    metric_mode.add_argument("--d1-only", action="store_true", dest="d1_only", default=None)
    metric_mode.add_argument("--d1-d2", action="store_false", dest="d1_only", help="Require D1 and D2 with valid GT normals")
    p.add_argument("--codec", choices=("G-PCC", "Draco", "OctAttention", "SparsePCGC"), default=compression)
    p.add_argument("--network-codec", default=network_compression, choices=("G-PCC", "Draco", "OctAttention", "SparsePCGC"))
    p.add_argument('--conditioned-network', action='store_true', default=conditioned_network,
                   help='Conditional checkpoint: separate MINE per (voxel_size, AE, SR); use --points-json for a mixed or dense sweep')
    from models.utils.config.training_route import parse_training_route
    p.add_argument('--test_route','--test-route',type=parse_training_route,default=test_route,
                   help='4: 既存Route1 checkpointを各RD点の量子化後gridへ適用する。1/2/3も指定可能')
    p.add_argument("--network-dataset", default=network_dataset, choices=("8i", "MVUB", "UVG"), help="Dataset family used for MINE inference configuration, not an input-directory selector")
    p.add_argument("--model-date", default=model_date)
    p.add_argument("--model-time", default=model_time)
    p.add_argument("--model-name", default=model_name)
    p.add_argument("--checkpoint", default=checkpoint)
    p.add_argument("--dataset", default=dataset_name, help="Dataset label recorded in Excel/logs; select actual GT via --input or --input-dir")
    p.add_argument("--points-json", help="JSON file containing explicit RD setting dicts; supports 10-15 points")
    p.add_argument("--coarse-indices", type=int, nargs="+", default=coarse_point_indices, help="Six zero-based dense-point indices")
    p.add_argument("--output", default=output_directory)
    p.add_argument("--log-root", default=str(_LOG_ROOT))
    p.add_argument("--minimum-overlap-db", type=float, default=0.0)
    p.add_argument("--timeout", type=float, default=3600)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--codec-device", default=codec_device, choices=("cpu", "cuda"))
    p.add_argument("--network-python", default=sys.executable)
    p.add_argument("--oa-python", default=sys.executable)
    p.add_argument("--sparse-python", default="/home/maejima/miniconda3/envs/sparsepcgc/bin/python")
    p.add_argument("--identity-control", action="store_true", help="No Network; explicitly labelled identity control")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--gpcc-binary", default=str(ROOT / "G-PCC/build/tmc3/tmc3"))
    p.add_argument("--gpcc-config", default=str(ROOT / "G-PCC/cfg/octree-predlift/lossy-geom-lossy-attrs/longdress_vox10_1300/r01/encoder.cfg"))
    p.add_argument("--draco-encoder", default=str(ROOT / "Draco/build/draco_encoder"))
    p.add_argument("--draco-decoder", default=str(ROOT / "Draco/build/draco_decoder"))
    p.add_argument("--pc-error", default=str(ROOT / "SparsePCGC/extension/pc_error_d"))
    p.add_argument("--oa-checkpoint", default=str(ROOT / "OctAttention/modelsave/obj/encoder_epoch_00800093.pth"))
    p.add_argument("--sp-checkpoint", default=str(ROOT / "SparsePCGC/ckpts/dense/epoch_last.pth"))
    p.add_argument("--sp-ae-checkpoint", default=str(ROOT / "SparsePCGC/ckpts/dense_slne/epoch_last.pth"))
    p.add_argument("--sp-sr-checkpoint", default=str(ROOT / "SparsePCGC/ckpts/dense_1stage/epoch_last.pth"))
    p.add_argument("--sp-scale-ae", type=int, choices=(0, 1), default=sparsepcgc_scale_ae,
                   help="Trained SparsePCGC AE; fixed across default RD points and MINE inference")
    p.add_argument("--sp-scale-sr", type=int, default=sparsepcgc_scale_sr,
                   help="Trained SparsePCGC SR; fixed across default RD points and MINE inference")
    p.add_argument("--sp-native-bit-depth", type=int, default=sparsepcgc_native_bit_depth,
                   help="MINE native input depth; m=depth-AE-SR (distinct from PSNR resolution)")
    p.add_argument("--sp-voxel-sizes", type=float, nargs="+", default=sparsepcgc_voxel_sizes,
                   help="Codec voxel_size RD settings with the trained AE/SR fixed; at least four distinct values")
    # Everything after -- is forwarded to the original test.py argument parser.
    tokens = list(sys.argv[1:] if argv is None else argv)
    if "--" in tokens:
        split = tokens.index("--")
        tokens, extra = tokens[:split], tokens[split + 1:]
    else:
        extra = []
    args = p.parse_args(tokens)
    args.grid_route4=args.test_route==4
    if args.grid_route4:
        from models.utils.config import args as network_config
        provided={t.split('=',1)[0] for t in tokens}
        for field in ('model_date','model_time','model_name'):
            if '--'+field.replace('_','-') not in provided:
                setattr(args,field,getattr(network_config,'route4_'+field))
        from utils.bdrate.grid_route import checkpoint_stem
        try:args.model_name=checkpoint_stem(args.model_name)
        except ValueError as exc:p.error(str(exc))
        if args.codec!='SparsePCGC' or args.network_codec!='SparsePCGC' or args.conditioned_network:
            p.error('Route 4 requires a frozen route-1 SparsePCGC model, not --conditioned-network')
        if any(t.split('=',1)[0] in ('--test_route','--test-route') for t in extra):
            p.error('Select Route 4 before --; do not forward a second route override')
    from utils.bdrate.inputs import resolve_evaluation_inputs, select_dataset_frames
    configured_inputs = not args.input_dir and not args.input
    # Explicit --input-dir also overrides a populated point_clouds file preset.
    input_switches = {token.split('=')[0] for token in tokens}
    if args.input_dir and "--input" not in input_switches:
        args.input = []
    file_points = bool(point_clouds) and "--input" not in input_switches and not args.input_dir
    try:
        if configured_inputs:
            root = Path(evaluation_root).expanduser() if evaluation_root else _DATA_ROOT / "ground" / args.network_dataset
            args.input = select_dataset_frames(root, evaluation_frame_indices, evaluation_sequences)
            args.input_selection = dict(source="file_dataset_preset", root=str(root),
                                        sequences=evaluation_sequences, frame_indices=evaluation_frame_indices)
        else:
            args.input_selection = dict(source="file_points" if file_points else "explicit_cli")
        resolve_evaluation_inputs(args)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if args.checkpoint:
        import re
        match = re.search(r"/(\d{8})/(?:MyNetwork_train|Mynetwork_train)/(?:pretrained/)?(\d{6})_[^/]+/([^/]+)\.pth$", str(Path(args.checkpoint).expanduser().resolve()))
        if match:
            # Explicit checkpoint paths take precedence over the example dates;
            # never accidentally label an October checkpoint as the August one.
            args.model_date, args.model_time, args.model_name = match.groups()
        if args.grid_route4:
            args.model_name=Path(args.checkpoint).stem
    args.checkpoint_condition_config = None
    if args.codec=='SparsePCGC' and not args.identity_control:
        from models.utils.config.args import _pretrained_checkpoint_path
        candidate=Path(args.checkpoint or _pretrained_checkpoint_path(args.model_date,args.model_time,args.network_codec,model_stem=args.model_name)).expanduser()
        if candidate.is_file():
            import torch
            payload=torch.load(candidate,map_location='cpu')
            saved=payload.get('args',{}) if isinstance(payload,dict) else {}
            if not isinstance(saved,dict):saved=vars(saved)
            if saved.get('multi_condition_training') and saved.get('conditional_design')=='recovered':
                if args.grid_route4:p.error('Route 4 needs an original route-1 checkpoint, not a route-2/3 checkpoint')
                args.conditioned_network=True
                args.checkpoint_condition_config=dict(voxel_panel=saved.get('conditional_validation_voxel_panel',[1.,1.25,1.5,2.,3.,4.]))
            del payload
    args.network_extra_args = list(network_extra_args) + extra
    if args.test_route is not None and not args.grid_route4:
        args.network_extra_args+=['--test_route',str(args.test_route)]
    if args.conditioned_network:
        if args.codec != 'SparsePCGC' or args.network_codec != 'SparsePCGC':
            p.error('Conditioned evaluation currently supports SparsePCGC only')
        args.network_extra_args += ['--test_route', 'true']
    if args.network_codec == 'SparsePCGC':
        from utils.bdrate.rd_settings import sparsepcgc_network_switches
        native_flags = ('--sparsepcgc_scale_ae', '--sparsepcgc_scale_sr', '--sparsepcgc_scale_m',
                        '--sparsepcgc_native_bit_depth', '--sparsepcgc_dense_scale_ae_list',
                        '--sparsepcgc_dense_scale_sr_list')
        if any(token.split('=')[0] in native_flags for token in args.network_extra_args):
            p.error('Set SparsePCGC AE/SR/depth via the dedicated file settings or --sp-scale-ae/--sp-scale-sr/--sp-native-bit-depth')
        try:
            args.network_extra_args += sparsepcgc_network_switches(
                args.sp_scale_ae, args.sp_scale_sr, args.sp_native_bit_depth)
        except ValueError as exc:
            p.error(str(exc))
    if args.resolution is None and (configured_inputs or file_points):
        args.resolution = geometry_resolution
    if args.d1_only is None:
        args.d1_only = bool(d1_only) if (configured_inputs or file_points) else False
        if args.normals:
            args.d1_only = False
    if not args.dataset:
        args.dataset = args.network_dataset + ("_configured_frames" if configured_inputs else "_selected")
    if not args.input:
        p.error("Explicit held-out --input files are required")
    if args.resolution is None or not 0 < args.resolution < float("inf"):
        p.error("An explicit positive --resolution is required")
    if args.normals and len(args.normals) != len(args.input):
        p.error("--normals must have exactly one path per GT")
    if args.d1_only and args.normals:
        p.error("Choose D1-only OR explicit D2 normals, not both")
    if args.timeout <= 0 or args.threads < 1 or args.minimum_overlap_db < 0:
        p.error("Invalid timeout/threads/minimum overlap")
    if args.points_json:
        args.points = json.loads(Path(args.points_json).read_text())
        args.rd_point_source = 'explicit_points_json_overrides_file_sweep'
    elif rate_points is not None:
        args.points = rate_points
        args.rd_point_source = 'explicit_file_rate_points_overrides_sweep'
    elif args.codec == 'SparsePCGC':
        if args.conditioned_network:
            args.points = [dict(p, voxel_size=1.) for p in default_points('SparsePCGC')]
            args.rd_point_source = 'conditional_six_native_ae_sr_settings'
            if args.checkpoint_condition_config:
                args.points=[dict(p,voxel_size=v) for p,v in zip(args.points,args.checkpoint_condition_config['voxel_panel'])]
                args.rd_point_source='checkpoint_fixed_representative_voxel_AE_SR_panel'
        else:
            from utils.bdrate.rd_settings import fixed_sparsepcgc_points
            args.points = fixed_sparsepcgc_points(args.sp_scale_ae, args.sp_scale_sr, args.sp_voxel_sizes)
            args.rd_point_source = 'fixed_ae_sr_codec_voxel_size_sweep'
    else:
        args.points = default_points(args.codec)
        args.rd_point_source = 'codec_default'
    validate_points(args.codec, args.points)
    if args.coarse_indices is None:
        import numpy as np
        args.coarse_indices = np.linspace(0, len(args.points) - 1, min(6, len(args.points))).round().astype(int).tolist()
    if sorted(set(args.coarse_indices)) != args.coarse_indices or any(i < 0 or i >= len(args.points) for i in args.coarse_indices) or len(args.coarse_indices) < 4:
        p.error("Invalid coarse indices (need >=4 unique sorted in-range indices)")
    return args


def main(argv=None):
    from utils.bdrate.runner import run
    args = parse_args(argv)
    print("[CONFIG] model={}/{}/{}; codec={}; dataset={}; clouds={}; metrics={}; resolution={}".format(
        args.model_date, args.model_time, args.model_name, args.codec, args.dataset,
        len(args.input), "D1 only (D2 not measured)" if args.d1_only else "D1 + D2", args.resolution), flush=True)
    for path in args.input:
        print("[INPUT] " + path, flush=True)
    print('[RD SOURCE] ' + args.rd_point_source, flush=True)
    if args.grid_route4:
        print('[ROUTE 4] Frozen Route-1 checkpoint; independent inference AFTER quantization for every RD point. Actual decode is compared to Original GT.',flush=True)
    for index, point in enumerate(args.points, 1):
        print('[RD {}/{}] {}'.format(index, len(args.points), point), flush=True)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
