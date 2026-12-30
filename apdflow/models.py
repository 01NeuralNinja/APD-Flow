"""Model builders, checkpoint loading, and source-state helpers."""

import gc
from pathlib import Path
import pickle

MODELS = ("flowie_bfr", "dit4sr")
STEPS = {"flowie_bfr": 4, "dit4sr": 15}
LATENT_CHANNELS = {"flowie_bfr": 4, "dit4sr": 16}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_third_party_ckpt(path):
    """Load an upstream checkpoint, falling back to full unpickling for legacy PL files."""
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if not isinstance(exc, pickle.UnpicklingError) and "weights_only" not in str(exc):
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def clear_device_cache(device="cuda"):
    """Release Python references and cached CUDA allocator blocks."""
    gc.collect()
    if str(device).startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def list_images(path):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported image extension: {path}")
        return [path]
    paths = sorted(
        p
        for p in path.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTS
    )
    if not paths or len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"No valid images or duplicate stems in {path}")
    return paths


def build(name, source, weights, device="cuda"):
    if name not in STEPS:
        raise ValueError(f"Unsupported model: {name}. Choose from {sorted(STEPS)}.")
    source, weights = Path(source).resolve(), Path(weights).resolve()
    if not source.is_dir() or not weights.is_dir():
        raise FileNotFoundError(f"Missing directory: source={source}, weights={weights}")

    import sys
    import torchvision.transforms.functional as functional

    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)

    if name == "flowie_bfr":
        from .flowie_bfr import FlowIEBFRPolicy

        policy = FlowIEBFRPolicy(source, weights, device=device)
        return policy, policy.model

    from .dit import DiT4SRPolicy

    policy = DiT4SRPolicy(
        str(source), str(weights), device=device, n_steps=STEPS[name]
    )
    return policy, policy.transformer


def load_update(module, name, path):
    """Load an APD-Flow checkpoint into the trainable parameters of a backbone."""
    import torch

    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        weights = load_file(str(path))
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)

    expected = {k for k, p in module.named_parameters() if p.requires_grad}
    given = set(weights)
    if not expected or given != expected:
        missing = sorted(expected - given)[:4]
        extra = sorted(given - expected)[:4]
        raise ValueError(
            f"{name} checkpoint mismatch: missing={missing}, unexpected={extra}"
        )

    result = module.load_state_dict(weights, strict=False)
    if result.unexpected_keys or expected.intersection(result.missing_keys):
        raise RuntimeError(f"Failed to load all trainable tensors for {name}")
    module.eval()
    return len(given)


def condition(policy, images):
    cond, control = policy.prepare_cond(images)
    return cond, policy.null_context(len(images)), control.shape[-2:]


def source_noise(name, cond, hw, device, generator=None):
    import torch

    h, w = hw
    return torch.randn(
        (len(cond), LATENT_CHANNELS[name], h // 8, w // 8),
        generator=generator,
        device=device,
    )
