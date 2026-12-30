"""Deterministic ODE inference for APD-Flow."""

import argparse
import json
from pathlib import Path

from apdflow.metrics import ALL_METRICS, FR_METRICS, NR_METRICS, evaluate_metrics
from apdflow.models import (
    MODELS,
    STEPS,
    build,
    clear_device_cache,
    condition,
    list_images,
    load_update,
    source_noise,
)


def parse(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    cfg = {}
    if pre_args.config is not None:
        import yaml

        with pre_args.config.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle) or {}

    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    p.add_argument("--model", choices=MODELS, default=cfg.get("model"))
    p.add_argument("--base", action="store_true", default=bool(cfg.get("base", False)))
    p.add_argument("--checkpoint", type=Path, default=cfg.get("checkpoint"))
    p.add_argument("--source", type=Path, default=cfg.get("source"))
    p.add_argument("--weights", type=Path, default=cfg.get("weights"))
    p.add_argument("--input", type=Path, default=cfg.get("input"))
    p.add_argument("--output", type=Path, default=cfg.get("output"))
    p.add_argument("--gt", type=Path, default=cfg.get("gt"))
    p.add_argument(
        "--metrics",
        nargs="*",
        choices=ALL_METRICS,
        default=cfg.get("metrics") or [],
        help="Optional metrics to compute after inference (disabled by default)",
    )
    p.add_argument("--metrics-out", type=Path, default=cfg.get("metrics_out"))
    p.add_argument("--skip-infer", action="store_true", default=bool(cfg.get("skip_infer", False)))
    p.add_argument("--clip-model", default=cfg.get("clip_model", "ViT-B/32"))
    p.add_argument("--arcface-source", type=Path, default=cfg.get("arcface_source"))
    p.add_argument("--arcface-weights", type=Path, default=cfg.get("arcface_weights"))
    p.add_argument("--fan-source", type=Path, default=cfg.get("fan_source"))
    p.add_argument("--fan-weights", type=Path, default=cfg.get("fan_weights"))
    p.add_argument("--seed", type=int, default=cfg.get("seed", 12345))
    p.add_argument("--shard", type=int, default=cfg.get("shard", 0))
    p.add_argument("--shards", type=int, default=cfg.get("shards", 1))
    p.add_argument("--limit", type=int, default=cfg.get("limit"))
    p.add_argument("--device", default=cfg.get("device", "cuda"))
    args = p.parse_args(argv)

    raw_argv = list(argv) if argv is not None else None
    if raw_argv is None:
        import sys

        raw_argv = sys.argv[1:]
    cli_base = "--base" in raw_argv
    cli_ckpt = any(a == "--checkpoint" or a.startswith("--checkpoint=") for a in raw_argv)
    if cli_base and not cli_ckpt:
        args.checkpoint = None
    elif cli_ckpt and not cli_base:
        args.base = False

    for field in (
        "checkpoint",
        "source",
        "weights",
        "input",
        "output",
        "gt",
        "metrics_out",
        "arcface_source",
        "arcface_weights",
        "fan_source",
        "fan_weights",
    ):
        val = getattr(args, field)
        if val is not None and not isinstance(val, Path):
            setattr(args, field, Path(val))

    if args.output is None:
        p.error("Missing required option: --output")

    if not args.skip_infer:
        missing = [
            name
            for name in ("model", "source", "weights", "input")
            if getattr(args, name) is None
        ]
        if missing:
            p.error("Missing required options: " + ", ".join(f"--{m}" for m in missing))
        if bool(args.base) == (args.checkpoint is not None):
            p.error("Specify exactly one of --base or --checkpoint PATH.")
        if not 0 <= args.shard < args.shards or (
            args.limit is not None and args.limit < 1
        ):
            p.error("Invalid --shard/--shards or --limit.")

    if args.metrics:
        if not args.skip_infer and args.shards > 1:
            p.error(
                "Cannot combine --metrics with --shards > 1; run --skip-infer --metrics after all shards finish."
            )
        if args.gt is None and any(m in FR_METRICS for m in args.metrics):
            needed = [m for m in args.metrics if m in FR_METRICS]
            p.error(f"Metrics require --gt: {', '.join(needed)}")
        if "deg" in args.metrics and (
            args.arcface_source is None or args.arcface_weights is None
        ):
            p.error("Metric 'deg' requires --arcface-source and --arcface-weights.")
        if "lmd" in args.metrics and (
            args.fan_source is None or args.fan_weights is None
        ):
            p.error("Metric 'lmd' requires --fan-source and --fan-weights.")

    return args


def run_inference(args):
    import cv2
    import numpy as np
    import torch

    cv2.setNumThreads(1)
    paths = list_images(args.input)
    if args.limit is not None:
        paths = paths[: args.limit]

    args.output.mkdir(parents=True, exist_ok=True)
    policy, module = build(args.model, args.source, args.weights, device=args.device)
    if args.base:
        module.eval()
        print(f"[{args.model}] pretrained baseline ({STEPS[args.model]} steps)", flush=True)
    else:
        loaded = load_update(module, args.model, args.checkpoint)
        print(
            f"[{args.model}] loaded {loaded} tensors from {args.checkpoint}",
            flush=True,
        )

    indices = list(range(args.shard, len(paths), args.shards))
    with torch.no_grad():
        for local_idx, i in enumerate(indices, 1):
            path = paths[i]
            out_path = args.output / f"{path.stem}.png"
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Unreadable image: {path}")
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            cond, txt, hw = condition(policy, [rgb])
            gen = torch.Generator(device=args.device).manual_seed(args.seed + i)
            z0 = source_noise(args.model, cond, hw, args.device, gen)
            x_out, _, _ = policy.rollout(cond, txt, z0)
            decoded = policy.decode(x_out)
            if not torch.isfinite(decoded).all():
                raise RuntimeError(f"Non-finite output for {path.name}")

            sr = (
                (
                    (decoded * 0.5 + 0.5)
                    .clamp(0.0, 1.0)[0]
                    .permute(1, 2, 0)
                    .float()
                    .cpu()
                    .numpy()
                    * 255.0
                )
                .round()
                .astype(np.uint8)
            )
            ok, png = cv2.imencode(".png", cv2.cvtColor(sr, cv2.COLOR_RGB2BGR))
            if not ok:
                raise IOError(f"Failed to encode {out_path}")
            out_path.write_bytes(png.tobytes())

            if local_idx == 1 or local_idx % 50 == 0 or local_idx == len(indices):
                print(
                    f"[{args.model}] {local_idx}/{len(indices)} saved -> {args.output}",
                    flush=True,
                )


def main(argv=None):
    args = parse(argv)
    if args.metrics and any(m in NR_METRICS for m in args.metrics):
        import pyiqa  # noqa: F401  # import before backbone builders to avoid pyarrow/torch dlopen clashes

    if not args.skip_infer:
        run_inference(args)
        if args.metrics:
            clear_device_cache(args.device)

    if args.metrics:
        results = evaluate_metrics(
            args.metrics,
            args.output,
            gt_path=args.gt,
            device=args.device,
            clip_model=args.clip_model,
            arcface_source=args.arcface_source,
            arcface_weights=args.arcface_weights,
            fan_source=args.fan_source,
            fan_weights=args.fan_weights,
        )
        if args.metrics_out is not None:
            args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "output": str(args.output),
                "gt": str(args.gt) if args.gt is not None else None,
                "metrics": results,
            }
            args.metrics_out.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
