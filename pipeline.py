"""Reproduce the training, compression and evaluation pipeline."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = {
    # images, MSv2 importance metric, rank rules, optimizer schedule
    "m360-indoor": ("images_2", "indoor", True, True),
    "m360-outdoor": ("images_4", "outdoor", False, False),
    "tandt": ("images", "outdoor", False, True),
    "db": ("images", "indoor", True, False),
    "lerf": ("images", "indoor", True, True),
}


def settings(split, variant):
    images, metric, rules, schedule = SPLITS[split]
    if variant == "baseline":
        rules = schedule = False
    if variant == "schedule":
        rules, schedule = False, True
    return dict(images=images, imp_metric=metric, split=split, variant=variant,
                resolution=-1, sh_degree=3, data_device="cuda", iterations=18000,
                position_lr_init=0.00016, position_lr_final=0.0000016,
                position_lr_delay_mult=0.01, position_lr_max_steps=30000,
                feature_lr=0.0025, opacity_lr=0.025, scaling_lr=0.005, rotation_lr=0.001,
                percent_dense=0.01, lambda_dssim=0.2, densification_interval=100,
                opacity_reset_interval=3000, densify_from_iter=500, densify_until_iter=3000,
                densify_grad_threshold=0.0002, aggressive_clone_from_iter=500,
                aggressive_clone_interval=250, depth_reinit_iter=2000, num_depth_factor=1,
                warn_until_iter=3000, simp_iteration1=3000, simp_iteration2=8000,
                sampling_factor=0.6, mv_gate_enable=rules, mv_gate_tau=0.15,
                mv_gate_tau_min=0.05, mv_gate_decay_iters=3000, simp_mv_weight=0.5,
                highfeature_lr=0.00125 if schedule else 0.000125,
                opt_step_interval_after=15000 if schedule else 18001,
                opt_step_interval=32 if schedule else 1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    for name in ("run", "train", "compress", "decode", "evaluate", "fps"):
        cmd = sub.add_parser(name)
        cmd.add_argument("-o", "--output", required=True, type=Path, help="Run directory")
        if name in ("train", "run"):
            cmd.add_argument("-s", "--source", type=Path, required=True, help="COLMAP scene")
            cmd.add_argument("--split", required=True, choices=SPLITS)
            cmd.add_argument("--seed", type=int, default=1)
            cmd.add_argument("--variant", choices=("main", "baseline", "schedule"), default="main")
            cmd.add_argument("--images", help="Image folder relative to the scene")
        if name in ("evaluate", "fps"):
            cmd.add_argument("--decoded", action="store_true")
            cmd.add_argument("--source", type=Path, help="Override the saved dataset location")
        if name in ("evaluate", "run"):
            cmd.add_argument("--save-images", action="store_true")
        if name == "fps":
            cmd.add_argument("--backend", choices=("msfast", "ms", "msacc"), default="msfast")
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.output.resolve()
    task = args.task
    os.environ["MS_RASTERIZER"] = getattr(args, "backend", "msfast")
    if task == "run":
        # A separate process per phase releases all CUDA state between stages.
        train_args = [x for x in sys.argv[2:] if x != "--save-images"]
        phases = [["train", *train_args], ["compress"], ["decode"], ["evaluate"],
                  ["evaluate", "--decoded"], ["fps"], ["fps", "--decoded"]]
        for phase in phases:
            if phase[0] != "train":
                phase.extend(["-o", str(out)])
            if phase[0] == "evaluate" and args.save_images:
                phase.append("--save-images")
            subprocess.run([sys.executable, str(ROOT / "pipeline.py"), *phase], check=True)
        return
    if task == "train":
        cfg = settings(args.split, args.variant)
        if not 0 <= args.seed < 2**32:
            raise SystemExit("Seed must be in [0, 2**32).")
        source = args.source.resolve()
        cfg.update(seed=args.seed, source_path=str(source), model_path=str(out))
        if args.images:
            cfg["images"] = args.images
        for p in (source / cfg["images"], source / "sparse/0/points3D.bin"):
            if not p.exists():
                raise SystemExit(f"Missing input: {p}")
        if out.exists():
            raise SystemExit(f"Choose a new output directory: {out}")
        if out.is_relative_to(source):
            raise SystemExit("Keep outputs outside the input scene.")
        from training import train
        out.mkdir(parents=True)
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        train(cfg, out)
        return
    model, archive, decoded = out / "model.ply", out / "model.tsv4", out / "decoded.ply"
    if task in ("compress", "decode"):
        if task == "compress":
            from post_process.compress_ply import compress_ply
            if archive.exists():
                raise SystemExit(f"Archive already exists: {archive}")
            compress_ply(str(model), str(archive), sh_bits=4, pos_bits=32, dc_bits=32,
                         scale_bits=32, rot_bits=16, opacity_bits=16, entropy="zstd",
                         sh_degree=3, seed=0, compression_level=19, prune_ratio=0.0)
            print(f"{archive}  {model.stat().st_size / archive.stat().st_size:.3f}x")
        else:
            from post_process.decompress_ply import decompress_ply
            if decoded.exists():
                raise SystemExit(f"Decoded model already exists: {decoded}")
            decompress_ply(str(archive), str(decoded))
            print(decoded)
        return
    from evaluation import evaluate
    cfg = json.loads((out / "config.json").read_text())
    if args.source:
        cfg["source_path"] = str(args.source.resolve())
    evaluate(cfg, decoded if args.decoded else model, task, getattr(args, "save_images", False))


if __name__ == "__main__":
    main()

