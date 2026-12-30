"""APD-Flow reward post-training."""

import argparse
import contextlib
import json
import os
from pathlib import Path

from apdflow.models import MODELS, STEPS, build, condition, load_update, source_noise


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
    p.add_argument("--source", type=Path, default=cfg.get("source"))
    p.add_argument("--weights", type=Path, default=cfg.get("weights"))
    p.add_argument("--hq", type=Path, default=cfg.get("hq"))
    p.add_argument("--rali", type=Path, default=cfg.get("rali"))
    p.add_argument("--adaface", type=Path, default=cfg.get("adaface"))
    p.add_argument("--output", type=Path, default=cfg.get("output"))
    p.add_argument(
        "--steps",
        type=int,
        default=cfg.get("steps"),
        help="Optional maximum number of updates (runs continuously until interrupted if omitted)",
    )
    p.add_argument(
        "--decay-updates",
        type=int,
        default=cfg.get("decay_updates", 0),
        help="Optional cosine LR decay horizon in updates (0 keeps learning rate constant)",
    )
    p.add_argument("--initial", type=Path, default=cfg.get("initial"))
    p.add_argument("--lr", type=float, default=cfg.get("lr"))
    p.add_argument("--w", type=float, default=cfg.get("w", 0.25))
    p.add_argument("--clip-range", type=float, default=cfg.get("clip_range", 0.03))
    p.add_argument("--trust-weight", type=float, default=cfg.get("trust_weight", 1.0))
    p.add_argument("--batch", type=int, default=cfg.get("batch", 2))
    p.add_argument("--buffer", type=int, default=cfg.get("buffer", 16))
    p.add_argument("--save-every", type=int, default=cfg.get("save_every", 100))
    p.add_argument("--seed", type=int, default=cfg.get("seed", 231))
    p.add_argument("--workers", type=int, default=cfg.get("workers", 2))
    p.add_argument("--reward-device", default=cfg.get("reward_device"))
    p.add_argument("--no-offload", action="store_true", default=bool(cfg.get("no_offload", False)))
    args = p.parse_args(argv)

    missing = [
        name
        for name in ("model", "source", "weights", "hq", "rali", "output")
        if getattr(args, name) is None
    ]
    if missing:
        p.error("Missing required options: " + ", ".join(f"--{m}" for m in missing))
    for path_field in ("source", "weights", "hq", "rali", "adaface", "output", "initial"):
        val = getattr(args, path_field)
        if val is not None and not isinstance(val, Path):
            setattr(args, path_field, Path(val))

    if (
        (args.steps is not None and args.steps < 1)
        or args.batch < 2
        or args.buffer < args.batch
        or args.buffer % args.batch
    ):
        p.error("Require steps >= 1 (if set), batch >= 2, and buffer divisible by batch.")
    if args.save_every < 0 or args.workers < 0 or args.decay_updates < 0:
        p.error("Intervals and worker count must be non-negative.")
    if args.steps is None and args.save_every == 0:
        p.error("Continuous training (without --steps) requires --save-every > 0.")
    if not 0.0 < args.w <= 1.0:
        p.error("Antithetic strength --w must lie in (0, 1].")
    if args.clip_range <= 0.0 or args.trust_weight < 0.0:
        p.error("Require --clip-range > 0 and --trust-weight >= 0.")
    if args.lr is not None and not 0.0 < args.lr < 1.0:
        p.error("Learning rate must lie in (0, 1).")
    if args.model == "flowie_bfr" and args.adaface is None:
        p.error("FlowIE-BFR post-training requires --adaface.")
    return args


def save(module, out):
    import torch

    weights = {
        k: v.detach().contiguous().cpu()
        for k, v in module.named_parameters()
        if v.requires_grad
    }
    if not weights:
        raise RuntimeError("No trainable parameters found")
    with out.open("xb") as handle:
        torch.save(weights, handle)


def collect(policy, name, batch, score, controller, device, w):
    import torch
    from apdflow.objective import pair_noise

    lq, gt = batch
    with torch.no_grad():
        cond, txt, hw = condition(policy, lq)
        eps = source_noise(name, cond, hw, device)
        delta = source_noise(name, cond, hw, device)
        a, b = pair_noise(eps, delta, w=w)
        x1, s1, r1 = policy.rollout(cond, txt, a)
        x2, s2, r2 = policy.rollout(cond, txt, b)
        reward, stats = controller(
            score(policy.decode(x1), gt), score(policy.decode(x2), gt)
        )
        return cond, txt, s1, s2, r1, r2, x1 - x2, reward, stats


def update(
    policy,
    name,
    data,
    opt,
    params,
    lr,
    clip,
    offload,
    clip_range,
    trust_weight,
):
    import torch
    import torch.distributed as dist
    from apdflow.objective import pair_loss

    cond, txt, s1, s2, r1, r2, delta, reward, stats = data
    n_steps = STEPS[name]
    if any(len(seq) != n_steps for seq in (s1, s2, r1, r2)):
        raise RuntimeError("Trajectory length mismatch")

    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = 0.0

    with (
        torch.autograd.graph.save_on_cpu(pin_memory=True)
        if offload
        else contextlib.nullcontext()
    ):
        for k in range(n_steps):
            v1 = policy.recompute_v(s1[k], k, cond, txt)
            v2 = policy.recompute_v(s2[k], k, cond, txt)
            step_loss = (
                pair_loss(
                    name,
                    v1,
                    v2,
                    r1[k],
                    r2[k],
                    delta,
                    reward,
                    clip_range=clip_range,
                    trust_weight=trust_weight,
                )
                / n_steps
            )
            step_loss.backward()
            loss += float(step_loss.detach())

    if dist.is_initialized():
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad)
                p.grad.div_(dist.get_world_size())

    norm = torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
    opt.step()
    return dict(stats, loss=loss, grad_norm=float(norm), lr=lr)


def main(argv=None):
    args = parse(argv)
    import random
    from dataclasses import replace
    import numpy as np
    import pyiqa  # noqa: F401  # import before backbone builders to avoid pyarrow/torch dlopen clashes
    import torch
    import torch.distributed as dist

    from apdflow.data import batches
    from apdflow.objective import Controller, RECIPES, learning_rate
    from apdflow.rewards import Scores

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(local_rank)
    if world_size > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world_size > 1 else 0
    device = f"cuda:{local_rank}"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if rank == 0:
        args.output.mkdir(exist_ok=False, parents=True)
    if world_size > 1:
        dist.barrier()

    policy, model = build(args.model, args.source, args.weights, device=device)
    if args.initial is not None:
        load_update(model, args.model, args.initial)

    params = [p for p in model.parameters() if p.requires_grad]
    if world_size > 1:
        with torch.no_grad():
            for p in params:
                dist.broadcast(p, 0)

    cfg = RECIPES[args.model]
    if args.lr is not None:
        cfg = replace(cfg, lr=args.lr)
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    scores = Scores(cfg, args.rali, args.adaface, args.reward_device or device)
    controller = Controller(cfg)

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    data = batches(
        args.model,
        args.hq,
        args.batch,
        args.workers,
        rank,
        world_size,
        device,
    )
    decay = args.decay_updates

    step = 0
    try:
        while args.steps is None or step < args.steps:
            size = (
                args.buffer // args.batch
                if args.steps is None
                else min(args.buffer // args.batch, args.steps - step)
            )
            buffer = [
                collect(policy, args.model, next(data), scores, controller, device, args.w)
                for _ in range(size)
            ]
            for sample in buffer:
                metrics = update(
                    policy,
                    args.model,
                    sample,
                    opt,
                    params,
                    learning_rate(cfg, step, decay),
                    cfg.grad_clip,
                    not args.no_offload,
                    args.clip_range,
                    args.trust_weight,
                )
                step += 1
                if rank == 0:
                    print(
                        json.dumps(dict(step=step, **metrics), allow_nan=False),
                        flush=True,
                    )
                    if args.save_every and step % args.save_every == 0:
                        save(model, args.output / f"update-{step}.pt")
            del sample, buffer
    except KeyboardInterrupt:
        if rank == 0:
            print(f"Stopped at step {step}.", flush=True)
    finally:
        if rank == 0 and args.steps is not None and step == args.steps:
            save(model, args.output / "apd.pt")
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
