"""Deterministic 15-step DiT4SR policy for blind image super-resolution."""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from .models import load_third_party_ckpt


def _resolve_dit4sr_paths(dit4sr_root, weights_dir):
    dit4sr_root = os.path.abspath(dit4sr_root)
    weights_dir = os.path.abspath(weights_dir)
    nested = os.path.join(weights_dir, "DiT4SR")
    flat_present = any(
        os.path.exists(os.path.join(weights_dir, rel))
        for rel in (
            os.path.join("dit4sr_f", "transformer"),
            "NULL_prompt_embeds.pt",
            "NULL_pooled_prompt_embeds.pt",
        )
    )
    dit_base = nested if (not flat_present and os.path.isdir(nested)) else weights_dir
    return {
        "repo_module": os.path.join(dit4sr_root, "model_dit4sr", "transformer_sd3.py"),
        "transformer": os.path.join(dit_base, "dit4sr_f", "transformer"),
        "vae": os.path.join(weights_dir, "stable-diffusion-3.5-medium", "vae"),
        "scheduler": os.path.join(weights_dir, "stable-diffusion-3.5-medium", "scheduler"),
        "prompt_embeds": os.path.join(dit_base, "NULL_prompt_embeds.pt"),
        "pooled_embeds": os.path.join(dit_base, "NULL_pooled_prompt_embeds.pt"),
    }


class NullContext(dict):
    def detach(self):
        return NullContext(
            {k: v.detach() if torch.is_tensor(v) else v for k, v in self.items()}
        )


class DiT4SRPolicy(nn.Module):
    def __init__(
        self, dit4sr_root, weights_dir, device="cuda", lora_rank=16, n_steps=15
    ):
        super().__init__()
        self.device = device
        self.n_steps = int(n_steps)
        dit4sr_root = os.path.abspath(dit4sr_root)
        paths = _resolve_dit4sr_paths(dit4sr_root, weights_dir)
        tdir = paths["transformer"]
        vae_dir = paths["vae"]
        sched_dir = paths["scheduler"]
        pe_path = paths["prompt_embeds"]
        pp_path = paths["pooled_embeds"]
        required = (
            paths["repo_module"],
            tdir,
            vae_dir,
            sched_dir,
            pe_path,
            pp_path,
        )
        missing = [p for p in required if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                "Missing pretrained DiT4SR / SD3.5 files (download from https://github.com/Adam-duan/DiT4SR "
                "and https://huggingface.co/stabilityai/stable-diffusion-3.5-medium): "
                + ", ".join(missing)
            )

        if dit4sr_root not in sys.path:
            sys.path.append(dit4sr_root)

        from model_dit4sr.transformer_sd3 import SD3Transformer2DModel
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

        self.transformer = SD3Transformer2DModel.from_pretrained(
            tdir, torch_dtype=torch.float16, local_files_only=True
        ).to(device)
        self.vae = AutoencoderKL.from_pretrained(
            vae_dir, torch_dtype=torch.float16, local_files_only=True
        ).to(device)
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.shift_factor = float(getattr(self.vae.config, "shift_factor", 0.0) or 0.0)

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            sched_dir, local_files_only=True
        )
        self.scheduler.set_timesteps(self.n_steps, device=device)
        self.sigmas = self.scheduler.sigmas.detach().to("cpu", torch.float32).clone()
        self.timesteps = (
            self.scheduler.timesteps.detach().to("cpu", torch.float32).clone()
        )
        if self.sigmas.numel() != self.n_steps + 1 or float(self.sigmas[-1]) != 0.0:
            raise ValueError("Invalid FlowMatchEuler sigma schedule")

        pe = load_third_party_ckpt(pe_path)
        pp = load_third_party_ckpt(pp_path)
        pe = (pe["null_prompt_embeds"] if isinstance(pe, dict) else pe).squeeze()
        pp = (pp["null_pooled_prompt_embeds"] if isinstance(pp, dict) else pp).squeeze()
        if pe.ndim != 2 or pp.ndim != 1:
            raise ValueError(f"Unexpected null embedding shapes: {pe.shape}, {pp.shape}")
        self.null_prompt_embeds = pe.to(device=device, dtype=torch.float16)
        self.null_pooled = pp.to(device=device, dtype=torch.float16)

        self.transformer.eval().requires_grad_(False)
        self.vae.eval().requires_grad_(False)

        if lora_rank and lora_rank > 0:
            from peft import LoraConfig, inject_adapter_in_model

            lora_cfg = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_rank,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                lora_dropout=0.0,
                bias="none",
            )
            inject_adapter_in_model(lora_cfg, self.transformer)
            for param_name, param in self.transformer.named_parameters():
                if "lora" in param_name.lower():
                    if "control" in param_name:
                        raise RuntimeError(f"Unexpected LoRA in control branch: {param_name}")
                    param.data = param.data.float()
                    param.requires_grad_(True)

        self.transformer.eval()
        self.model = self.transformer

    @torch.no_grad()
    def prepare_cond(self, lq_uint8):
        ims = []
        for im in lq_uint8:
            h, w = im.shape[:2]
            if (h, w) != (512, 512):
                pil = Image.fromarray(im)
                if min(w, h) < 128:
                    scale = 128.0 / min(w, h)
                    pil = pil.resize(
                        (max(1, int(scale * w)), max(1, int(scale * h))),
                        Image.BICUBIC,
                    )
                pil = pil.resize((pil.size[0] * 4, pil.size[1] * 4), Image.BICUBIC)
                pil = pil.resize((512, 512), Image.BICUBIC)
                im = np.asarray(pil)
            ims.append(im)
        x = torch.tensor(np.stack(ims).astype(np.float32) / 255.0, device=self.device)
        x = x.permute(0, 3, 1, 2).contiguous() * 2.0 - 1.0
        lat = self.vae.encode(x.to(torch.float16)).latent_dist.mode()
        c_latent = (lat - self.shift_factor) * self.scaling_factor
        return (c_latent.to(torch.float16), x)

    def null_context(self, batch_size):
        return NullContext(
            prompt_embeds=self.null_prompt_embeds.unsqueeze(0).expand(batch_size, -1, -1),
            pooled=self.null_pooled.unsqueeze(0).expand(batch_size, -1),
        )

    def init_noise(self, batch_size, h=512, w=512):
        return torch.randn(
            (batch_size, 16, h // 8, w // 8), device=self.device, dtype=torch.float32
        )

    def _forward_v(self, x_t, step_idx, c_latent, cond_txt):
        batch_size = x_t.shape[0]
        t = self.timesteps[step_idx].to(self.device).expand(batch_size)
        out = self.transformer(
            hidden_states=x_t.to(torch.float16),
            controlnet_image=c_latent.to(torch.float16),
            encoder_hidden_states=cond_txt["prompt_embeds"],
            pooled_projections=cond_txt["pooled"],
            timestep=t,
            return_dict=False,
        )[0]
        return out.to(torch.float32)

    @torch.no_grad()
    def predict_v(self, x_t, step_idx, c_latent, cond_txt):
        return self._forward_v(x_t, step_idx, c_latent, cond_txt)

    def recompute_v(self, x_in, step_idx, c_latent, cond_txt):
        return self._forward_v(x_in, step_idx, c_latent, cond_txt)

    @torch.no_grad()
    def rollout(self, c_latent, cond_txt, x_T):
        x = x_T.to(torch.float32)
        xs_in, vs = [], []
        for i in range(self.n_steps):
            v = self.predict_v(x, i, c_latent, cond_txt)
            xs_in.append(x)
            vs.append(v)
            dsig = float(self.sigmas[i + 1] - self.sigmas[i])
            x = x + dsig * v
        return x, xs_in, vs

    @torch.no_grad()
    def decode(self, latent):
        lat = latent.to(torch.float16) / self.scaling_factor + self.shift_factor
        return self.vae.decode(lat).sample.to(torch.float32)
