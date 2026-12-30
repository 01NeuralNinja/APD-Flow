"""Optional image quality and fidelity metrics for evaluation."""

import importlib.util
import math
from pathlib import Path
import sys
import types

from apdflow.models import clear_device_cache, list_images, load_third_party_ckpt

NR_METRICS = ("liqe", "qalign", "clipiqa")
FR_METRICS = ("clip_sim", "deg", "lmd")
ALL_METRICS = ("liqe", "qalign", "clip_sim", "deg", "lmd", "clipiqa")


def _ensure_eval_compat():
    """Compatibility shims for openai-clip on setuptools>=82, VQFR on torchvision>=0.17, and pyiqa qalign."""
    if "pkg_resources" not in sys.modules and importlib.util.find_spec("pkg_resources") is None:
        import packaging
        import packaging.version

        stub = types.ModuleType("pkg_resources")
        stub.packaging = packaging
        sys.modules["pkg_resources"] = stub

    if "icecream" not in sys.modules and importlib.util.find_spec("icecream") is None:
        ic_stub = types.ModuleType("icecream")
        ic_stub.ic = lambda *args, **kwargs: args[0] if len(args) == 1 else args
        sys.modules["icecream"] = ic_stub

    if "torchvision.transforms.functional_tensor" not in sys.modules:
        import torchvision.transforms.functional as functional

        sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)


def pair_directories(pred_path, gt_path=None):
    preds = list_images(pred_path)
    if gt_path is None:
        return preds, []
    gts = list_images(gt_path)
    if [p.stem for p in preds] != [g.stem for g in gts]:
        raise ValueError(
            f"Filename stem mismatch between {pred_path} ({len(preds)}) and {gt_path} ({len(gts)})"
        )
    return preds, gts


def _compute_clip_sim(preds, gts, device, clip_model="ViT-B/32", batch_size=64):
    _ensure_eval_compat()
    import clip
    from PIL import Image
    import torch
    import torch.nn.functional as F

    model, preprocess = clip.load(str(clip_model), device=device, jit=False)
    model.eval()

    def embed(paths):
        batch = []
        for p in paths:
            with Image.open(p) as im:
                batch.append(preprocess(im.convert("RGB")))
        feats = model.encode_image(torch.stack(batch).to(device))
        return F.normalize(feats.float(), dim=-1).cpu()

    scores = []
    with torch.no_grad():
        for i in range(0, len(preds), batch_size):
            a = embed(preds[i : i + batch_size])
            b = embed(gts[i : i + batch_size])
            scores.extend((a * b).sum(-1).tolist())
    return scores


def _compute_deg(preds, gts, device, arcface_source, arcface_weights):
    import cv2
    import numpy as np
    import torch

    if not arcface_source or not arcface_weights:
        raise ValueError("Metric 'deg' requires --arcface-source and --arcface-weights")

    spec = importlib.util.spec_from_file_location("arcface_resnet", str(arcface_source))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.resnet_face18(False)
    state = load_third_party_ckpt(arcface_weights)
    net.load_state_dict(
        {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    )
    net.eval().to(device)

    def load_gray(path):
        im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError(f"Unreadable image: {path}")
        im = cv2.resize(im, (128, 128), interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy((im.astype(np.float32) - 127.5) / 127.5)[None]

    scores = []
    with torch.no_grad():
        for x, y in zip(preds, gts):
            feats = net(torch.stack([load_gray(y), load_gray(x)]).to(device)).cpu().numpy()
            g, s = feats[0], feats[1]
            cos = float(
                np.clip(
                    np.dot(g, s) / (np.linalg.norm(g) * np.linalg.norm(s) + 1e-12),
                    -1.0,
                    1.0,
                )
            )
            scores.append(float(np.arccos(cos) / math.pi * 180.0))
    return scores


def _compute_lmd(preds, gts, device, fan_source, fan_weights):
    _ensure_eval_compat()
    import cv2
    import numpy as np
    import torch

    if not fan_source or not fan_weights:
        raise ValueError("Metric 'lmd' requires --fan-source and --fan-weights")

    fan_dir = str(Path(fan_source).resolve())
    if fan_dir not in sys.path:
        sys.path.insert(0, fan_dir)
    from vqfr.archs.awing_arch import FAN

    net = FAN()
    state = load_third_party_ckpt(fan_weights)
    net.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    net.eval().to(device)

    scores = []
    with torch.no_grad():
        for x, y in zip(preds, gts):
            im_s = cv2.imread(str(x), cv2.IMREAD_COLOR)
            im_g = cv2.imread(str(y), cv2.IMREAD_COLOR)
            if im_s is None:
                raise ValueError(f"Unreadable image: {x}")
            if im_g is None:
                raise ValueError(f"Unreadable image: {y}")
            s = net.get_landmarks(im_s, device=device)
            g = net.get_landmarks(im_g, device=device)
            scores.append(float(np.sqrt(((g - s) ** 2).sum(axis=1)).mean()))
    return scores


def _compute_pyiqa_nr(name, preds, device):
    _ensure_eval_compat()
    from PIL import Image
    import pyiqa
    import torch
    from torchvision.transforms.functional import to_tensor

    arch = "liqe_mix" if name == "liqe" else name
    metric = pyiqa.create_metric(arch, device=device).eval()
    scores = []
    with torch.no_grad():
        for p in preds:
            with Image.open(p) as im:
                x = to_tensor(im.convert("RGB")).unsqueeze(0).to(device)
            scores.append(float(metric(x).item()))
    return scores


def evaluate_metrics(
    metric_names,
    pred_path,
    gt_path=None,
    device="cuda",
    clip_model="ViT-B/32",
    arcface_source=None,
    arcface_weights=None,
    fan_source=None,
    fan_weights=None,
):
    _ensure_eval_compat()
    preds, gts = pair_directories(pred_path, gt_path)
    results = {}

    for name in dict.fromkeys(metric_names):
        if name in FR_METRICS and not gts:
            raise ValueError(f"Metric '{name}' requires --gt")
        if name == "clip_sim":
            vals = _compute_clip_sim(preds, gts, device, clip_model=clip_model)
        elif name == "deg":
            vals = _compute_deg(preds, gts, device, arcface_source, arcface_weights)
        elif name == "lmd":
            vals = _compute_lmd(preds, gts, device, fan_source, fan_weights)
        else:
            vals = _compute_pyiqa_nr(name, preds, device)

        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite values encountered for metric '{name}'")
        mean = math.fsum(vals) / len(vals)
        results[name] = mean
        print(f"{name:>10s}: {mean:.4f}", flush=True)
        clear_device_cache(device)

    return results
