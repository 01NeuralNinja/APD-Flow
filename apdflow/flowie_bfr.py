"""Deterministic 4-step FlowIE-BFR policy for blind face restoration."""

import importlib.util
import sys
import types
import numpy as np
from PIL import Image
import torch
from torch import nn

from .models import load_third_party_ckpt


def _ensure_flowie_compat():
    """Register compatibility shims for unpatched upstream FlowIE and lora_diffusion."""
    if "pytorch_lightning.utilities.distributed" not in sys.modules:
        try:
            import pytorch_lightning.utilities.rank_zero as rank_zero

            sys.modules["pytorch_lightning.utilities.distributed"] = rank_zero
        except ImportError:
            pass

    if "fire" not in sys.modules and importlib.util.find_spec("fire") is None:
        sys.modules["fire"] = types.ModuleType("fire")

    if "lpips_pytorch" in sys.modules or importlib.util.find_spec("lpips_pytorch") is not None:
        return

    stub = types.ModuleType("lpips_pytorch")

    class _MissingLPIPS(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, *args, **kwargs):
            raise NotImplementedError(
                "lpips_pytorch is not used by APD-Flow; install lpips_pytorch to invoke upstream FlowIE LPIPS."
            )

    def _missing_lpips(*args, **kwargs):
        raise NotImplementedError(
            "lpips_pytorch is not used by APD-Flow; install lpips_pytorch to invoke upstream FlowIE LPIPS."
        )

    stub.LPIPS = _MissingLPIPS
    stub.lpips = _missing_lpips
    sys.modules["lpips_pytorch"] = stub


def _prepare_images_512(images):
    prepared = []
    for im in images:
        if im.shape[:2] != (512, 512):
            im = np.asarray(Image.fromarray(im).resize((512, 512), Image.BICUBIC))
        prepared.append(im)
    return prepared


class FlowIEBFRPolicy(nn.Module):
    def __init__(self, source, weights, device="cuda"):
        super().__init__()
        self.device = device
        self.steps = (999, 799, 599, 399)

        cfg_path = source / "configs/model/cldm.yaml"
        ckpt_path = weights / "FlowIE_bfr_v1.ckpt"
        missing = [str(p) for p in (cfg_path, ckpt_path) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing pretrained FlowIE-BFR files (download from https://github.com/EternalEvan/FlowIE): "
                + ", ".join(missing)
            )

        extra_paths = [str(source)]
        if (source / "lora").is_dir():
            extra_paths.append(str(source / "lora"))
        for entry in reversed(extra_paths):
            if entry not in sys.path:
                sys.path.insert(0, entry)

        if importlib.util.find_spec("lora_diffusion") is None:
            raise ImportError(
                "FlowIE-BFR requires `lora_diffusion` (install from https://github.com/cloneofsimo/lora "
                f"or place it under {source / 'lora'})."
            )

        _ensure_flowie_compat()
        from omegaconf import OmegaConf
        from utils.common import instantiate_from_config, load_state_dict

        config = OmegaConf.load(cfg_path)
        # The pretrained checkpoint already includes the text encoder weights.
        config.params.cond_stage_config.params.version = None

        model = instantiate_from_config(config)
        state = load_third_party_ckpt(ckpt_path)
        load_state_dict(model, state, strict=True)
        del state

        model.freeze()
        for key, param in model.named_parameters():
            param.requires_grad_(
                key.startswith("control_model.") or "lora" in key.lower()
            )
        self.model = model.to(device).eval()
        self.model.control_scales = [1.0] * 13

    @torch.no_grad()
    def prepare_cond(self, images):
        control = torch.tensor(
            np.stack(_prepare_images_512(images)) / 255.0,
            dtype=torch.float32,
            device=self.device,
        ).clamp_(0.0, 1.0)
        control = self.model.preprocess_model(control.permute(0, 3, 1, 2).contiguous())
        latent = self.model.apply_condition_encoder(control)
        return latent, control

    @torch.no_grad()
    def null_context(self, batch_size):
        return self.model.get_learned_conditioning([""] * batch_size)

    def recompute_v(self, x, k, cond, txt):
        t = torch.ones(x.shape[0], device=self.device) * self.steps[k]
        ctl = self.model.control_model(x=x, hint=cond, timesteps=t, context=txt)
        ctl = [v * s for v, s in zip(ctl, self.model.control_scales)]
        return self.model.model.diffusion_model(
            x=x,
            timesteps=t,
            context=txt,
            control=ctl,
            only_mid_control=self.model.only_mid_control,
        )

    @torch.no_grad()
    def rollout(self, cond, txt, noise):
        inputs, velocities = [], []
        x = noise
        for i, t in enumerate(self.steps):
            inputs.append(x)
            v = self.recompute_v(x, i, cond, txt)
            velocities.append(v)
            if i + 1 < len(self.steps):
                x = x + v * (t / 1000.0 - self.steps[i + 1] / 1000.0)
        return noise + v, inputs, velocities

    @torch.no_grad()
    def decode(self, x):
        return self.model.decode_first_stage(x)
