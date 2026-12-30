"""Frozen reward models for APD-Flow post-training."""

import contextlib
from importlib.util import module_from_spec, spec_from_file_location
import torch
import torch.nn.functional as F

from .models import load_third_party_ckpt


def _load_module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _legacy_torch_load():
    """Allow upstream scripts calling bare torch.load() to open legacy checkpoints on PyTorch >= 2.6."""
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        yield
    finally:
        torch.load = orig_load


class Scores:
    def __init__(self, recipe, rali, adaface, device):
        import pyiqa
        import timm
        from transformers import CLIPImageProcessor

        self.device = device
        demo_path = rali / "demo_rali_score.py"
        if not demo_path.is_file():
            raise FileNotFoundError(demo_path)
        mod = _load_module("rali_scorer", demo_path)
        mod.CLIPProcessor = CLIPImageProcessor
        ckpt_dir = rali / "checkpoints"
        for filename in ("ckpt.pt", "best", "pca.pkl", "basis.npz"):
            if not (ckpt_dir / filename).exists():
                raise FileNotFoundError(ckpt_dir / filename)

        with _legacy_torch_load():
            self.rali = mod.ClipScorer(
                ckpt_path=str(ckpt_dir / "ckpt.pt"),
                clip_model=str(ckpt_dir / "best"),
                pca_path=str(ckpt_dir / "pca.pkl"),
                basis_path=str(ckpt_dir / "basis.npz"),
                device=torch.device(device),
            )
        self.rali.eval().requires_grad_(False)

        self.dino = (
            timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

        self.ada = None
        if "adaface" in recipe.fidelity:
            net_path = adaface / "net.py"
            ckpt_path = adaface / "pretrained/adaface_ir101_webface12m.ckpt"
            for req in (net_path, ckpt_path):
                if not req.is_file():
                    raise FileNotFoundError(req)
            net = _load_module("adaface_net", net_path)
            self.ada = net.build_model("ir_101")
            state = load_third_party_ckpt(ckpt_path)["state_dict"]
            self.ada.load_state_dict(
                {k[6:]: v for k, v in state.items() if k.startswith("model.")}
            )
            self.ada = self.ada.eval().requires_grad_(False).to(device)

        specs = {
            "psnr": ("psnr", dict(test_y_channel=True, color_space="ycbcr")),
            "topiqface": ("topiq_nr-face", dict(align_crop_face=False)),
            "dists": ("dists", {}),
            "maniqa": ("maniqa", {}),
        }
        self.metrics = {
            k: pyiqa.create_metric(arch, device=device, **kw).eval()
            for k, (arch, kw) in specs.items()
            if k in recipe.fidelity or k in recipe.preference
        }

    def _dino_feature(self, x):
        x = F.interpolate(x, (224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        return F.normalize(self.dino((x - self.mean) / self.std), dim=-1)

    def _face_identity(self, x):
        x = F.interpolate(
            x[:, [2, 1, 0]], (112, 112), mode="bilinear", align_corners=False
        )
        return F.normalize(self.ada(x)[0], dim=1)

    @torch.no_grad()
    def __call__(self, sr, gt):
        out_device = sr.device
        sr, gt = sr.to(self.device), gt.to(self.device)
        x = (sr * 0.5 + 0.5).clamp(0, 1)
        y = (gt * 0.5 + 0.5).clamp(0, 1)

        values = {
            "rali": self.rali(x).flatten(),
            "dino": (1.0 - (self._dino_feature(x) * self._dino_feature(y)).sum(-1)).flatten(),
        }
        if self.ada is not None:
            values["adaface"] = (
                (self._face_identity(sr) * self._face_identity(gt)).sum(1).clamp(-1, 1)
            )
        for k, metric in self.metrics.items():
            score = metric(x) if k in ("topiqface", "maniqa") else metric(x, y)
            values[k] = score.flatten()

        if any(v.numel() != len(sr) for v in values.values()):
            raise RuntimeError("Reward shape mismatch with batch size")
        return {k: v.to(out_device) for k, v in values.items()}
