"""Online synthetic degradation datasets for blind face restoration and blind SR."""

from pathlib import Path
import random
import cv2
import numpy as np
from PIL import Image
from scipy import special
import torch


def _seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(0)


def _mesh_grid(kernel_size):
    ax = np.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    return np.stack((xx, yy), axis=-1)


def _sigma_matrix2(sig_x, sig_y, theta):
    d = np.array([[sig_x**2, 0.0], [0.0, sig_y**2]], dtype=np.float64)
    u = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    return u @ d @ u.T


def _random_mixed_kernels(
    kernel_list,
    kernel_prob,
    kernel_size,
    sigma_x_range,
    sigma_y_range,
    rotation_range,
    betag_range=(0.5, 4.0),
    betap_range=(1.0, 2.0),
):
    kind = str(np.random.choice(kernel_list, p=kernel_prob))
    sig_x = float(np.random.uniform(*sigma_x_range))
    if kind.endswith("_iso") or kind == "iso":
        sig_y, theta = sig_x, 0.0
    else:
        sig_y = float(np.random.uniform(*sigma_y_range))
        theta = float(np.random.uniform(*rotation_range))

    grid = _mesh_grid(kernel_size)
    inv_sigma = np.linalg.inv(_sigma_matrix2(sig_x, sig_y, theta))
    quad = np.sum((grid @ inv_sigma) * grid, axis=2)

    if kind.startswith("generalized_"):
        beta = (
            float(np.random.uniform(betag_range[0], 1.0))
            if np.random.uniform() < 0.5
            else float(np.random.uniform(1.0, betag_range[1]))
        )
        kernel = np.exp(-0.5 * np.power(np.maximum(quad, 0.0), beta))
    elif kind.startswith("plateau_"):
        beta = (
            float(np.random.uniform(betap_range[0], 1.0))
            if np.random.uniform() < 0.5
            else float(np.random.uniform(1.0, betap_range[1]))
        )
        kernel = np.reciprocal(np.power(np.maximum(quad, 0.0), beta) + 1.0)
    else:
        kernel = np.exp(-0.5 * quad)

    return (kernel / np.sum(kernel)).astype(np.float32)


def _circular_lowpass_kernel(cutoff, kernel_size):
    ax = np.arange(-kernel_size // 2 + 1.0, kernel_size // 2 + 1.0)
    xx, yy = np.meshgrid(ax, ax)
    radius = np.sqrt(xx**2 + yy**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = cutoff * special.j1(cutoff * radius) / (2.0 * np.pi * radius)
    kernel[radius == 0.0] = cutoff**2 / (4.0 * np.pi)
    return (kernel / np.sum(kernel)).astype(np.float32)


def _center_crop(image, size=512):
    while min(image.size) >= 2 * size:
        image = image.resize((image.size[0] // 2, image.size[1] // 2), Image.BOX)
    scale = size / min(image.size)
    arr = np.array(
        image.resize((round(image.size[0] * scale), round(image.size[1] * scale)), Image.BICUBIC)
    )
    y = (arr.shape[0] - size) // 2
    x = (arr.shape[1] - size) // 2
    return arr[y : y + size, x : x + size]


def _random_crop(image, size=512):
    w, h = image.size
    if min(w, h) < size:
        scale = size / min(w, h)
        image = image.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
        w, h = image.size
    x = int(np.random.randint(0, w - size + 1))
    y = int(np.random.randint(0, h - size + 1))
    return np.array(image.crop((x, y, x + size, y + size)))


def _jpeg_compress(bgr, quality):
    ok, enc = cv2.imencode(
        ".jpg",
        np.clip(bgr * 255.0, 0.0, 255.0).round().astype(np.uint8),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32) / 255.0


class FaceHQ(torch.utils.data.Dataset):
    """Online blind face degradation dataset on 512x512 HQ face images."""

    def __init__(self, paths, out_size=512):
        self.paths = paths
        self.out_size = int(out_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            rgb = _center_crop(im.convert("RGB"), self.out_size)

        kernel = _random_mixed_kernels(
            ["iso", "aniso"],
            [0.5, 0.5],
            41,
            [0.1, 12.0],
            [0.1, 12.0],
            [-np.pi, np.pi],
        )
        scale = float(np.random.uniform(1.0, 12.0))
        sigma = float(np.random.uniform(0.0, 15.0))
        quality = int(np.random.randint(30, 100))

        bgr = (rgb[:, :, ::-1] / 255.0).astype(np.float32)
        low = cv2.filter2D(bgr, -1, kernel)
        side = max(16, int(self.out_size // scale))
        low = cv2.resize(low, (side, side), interpolation=cv2.INTER_LINEAR)
        low = np.clip(
            low + np.random.randn(*low.shape).astype(np.float32) * sigma / 255.0,
            0.0,
            1.0,
        )
        low = _jpeg_compress(low, quality)
        low = cv2.resize(low, (self.out_size, self.out_size), interpolation=cv2.INTER_LINEAR)
        gt = (bgr[:, :, ::-1] * 2.0 - 1.0).copy()
        lq = np.clip(low[:, :, ::-1], 0.0, 1.0).copy()
        return gt, lq


class SRHQ(torch.utils.data.Dataset):
    """Online two-stage Real-ESRGAN degradation dataset on 512x512 random crops."""

    _KERNEL_LIST = [
        "iso",
        "aniso",
        "generalized_iso",
        "generalized_aniso",
        "plateau_iso",
        "plateau_aniso",
    ]
    _KERNEL_PROB = [0.45, 0.25, 0.12, 0.03, 0.12, 0.03]

    def __init__(self, paths, out_size=512):
        self.paths = paths
        self.out_size = int(out_size)

    def __len__(self):
        return len(self.paths)

    def _sample_kernel(self, sigma_range, sinc_prob):
        if np.random.uniform() < sinc_prob:
            omega_c = float(np.random.uniform(np.pi / 3.0, np.pi))
            return _circular_lowpass_kernel(omega_c, 21)
        return _random_mixed_kernels(
            self._KERNEL_LIST,
            self._KERNEL_PROB,
            21,
            sigma_range,
            sigma_range,
            [-np.pi, np.pi],
            [0.5, 4.0],
            [1.0, 2.0],
        )

    @staticmethod
    def _random_resize(img, size):
        interp = int(
            np.random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC])
        )
        return cv2.resize(img, (size, size), interpolation=interp)

    @staticmethod
    def _add_noise(img, gauss_prob, gauss_range, poisson_range, gray_prob):
        gray = np.random.uniform() < gray_prob
        if np.random.uniform() < gauss_prob:
            sigma = float(np.random.uniform(*gauss_range)) / 255.0
            if gray:
                noise = np.random.randn(*img.shape[:2], 1).astype(np.float32) * sigma
            else:
                noise = np.random.randn(*img.shape).astype(np.float32) * sigma
            return np.clip(img + noise, 0.0, 1.0)

        scale = float(np.random.uniform(*poisson_range))
        vals = 2.0 ** np.ceil(np.log2(len(np.unique(img)) + 1.0))
        vals = max(float(vals), 32.0)
        if gray:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[..., None]
            noisy = np.random.poisson(np.clip(gray_img, 0.0, 1.0) * vals) / vals
            noise = (noisy - gray_img).astype(np.float32) * scale
        else:
            noisy = np.random.poisson(np.clip(img, 0.0, 1.0) * vals) / vals
            noise = (noisy - img).astype(np.float32) * scale
        return np.clip(img + noise, 0.0, 1.0)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            rgb = _random_crop(im.convert("RGB"), self.out_size)

        bgr = (rgb[:, :, ::-1] / 255.0).astype(np.float32)

        # Stage 1 degradation
        k1 = self._sample_kernel([0.2, 3.0], sinc_prob=0.1)
        low = cv2.filter2D(bgr, -1, k1)
        s1 = max(16, int(round(self.out_size * float(np.random.uniform(0.15, 1.5)))))
        low = self._random_resize(low, s1)
        low = self._add_noise(low, 0.5, (1.0, 30.0), (0.05, 3.0), 0.4)
        low = _jpeg_compress(low, np.random.randint(30, 96))

        # Stage 2 degradation
        if np.random.uniform() < 0.8:
            k2 = self._sample_kernel([0.2, 1.5], sinc_prob=0.1)
            low = cv2.filter2D(low, -1, k2)
        s2 = max(16, int(round((self.out_size / 4.0) * float(np.random.uniform(0.3, 1.2)))))
        low = self._random_resize(low, s2)
        low = self._add_noise(low, 0.5, (1.0, 25.0), (0.05, 2.5), 0.4)
        low = _jpeg_compress(low, np.random.randint(30, 96))

        low = self._random_resize(low, self.out_size // 4)
        if np.random.uniform() < 0.8:
            omega_c = float(np.random.uniform(np.pi / 3.0, np.pi))
            sinc = _circular_lowpass_kernel(omega_c, 21)
            low = cv2.filter2D(low, -1, sinc)

        low = cv2.resize(low, (self.out_size, self.out_size), interpolation=cv2.INTER_CUBIC)
        gt = (bgr[:, :, ::-1] * 2.0 - 1.0).copy()
        lq = np.clip(low[:, :, ::-1], 0.0, 1.0).copy()
        return gt, lq


def batches(name, hq, batch, workers, rank, world, device):
    lines = [Path(line.strip()) for line in hq.read_text().splitlines() if line.strip()]
    if len(lines) < batch * world or any(not p.is_file() for p in lines):
        raise ValueError("Missing HQ files or fewer images than global batch size")

    ds = FaceHQ(lines) if name == "flowie_bfr" else SRHQ(lines)
    sampler = (
        torch.utils.data.distributed.DistributedSampler(
            ds, num_replicas=world, rank=rank, shuffle=True, drop_last=True
        )
        if world > 1
        else None
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=batch,
        num_workers=workers,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        worker_init_fn=_seed_worker,
    )
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for gt, low in loader:
            lq = (low.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            yield list(lq), gt.permute(0, 3, 1, 2).contiguous().to(device)
        epoch += 1
