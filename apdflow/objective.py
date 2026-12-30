"""APD-Flow source-state antithetic pairing, proxy objective, and fidelity controller."""

from dataclasses import dataclass
import math
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Recipe:
    preference: dict
    fidelity: dict
    references: dict
    target: float
    preference_weight: float
    calibration_weight: float
    lr: float
    floor: float
    grad_clip: float


RECIPES = {
    "flowie_bfr": Recipe(
        preference={"rali": 0.7, "topiqface": 0.3},
        fidelity={"adaface": 0.5, "dists": 0.5, "dino": 0.3},
        references={"adaface": 0.766, "dino": 0.099},
        target=0.95,
        preference_weight=0.8,
        calibration_weight=0.5,
        lr=2e-6,
        floor=2e-6,
        grad_clip=0.3,
    ),
    "dit4sr": Recipe(
        preference={"rali": 0.5, "maniqa": 0.5},
        fidelity={"psnr": 0.3, "dists": 0.5, "dino": 0.5},
        references={"psnr": 20.0, "dino": 0.18},
        target=1.05,
        preference_weight=0.7,
        calibration_weight=0.1,
        lr=2e-5,
        floor=5e-8,
        grad_clip=0.3,
    ),
}
LOWER_IS_BETTER = {"dists", "dino"}


def learning_rate(recipe, step, decay):
    if not decay:
        return recipe.lr
    factor = 0.5 * (1.0 + math.cos(math.pi * min(step / decay, 1.0)))
    return recipe.floor + (recipe.lr - recipe.floor) * factor


def _gather(values):
    if not dist.is_initialized():
        return values
    result = {}
    for k in sorted(values):
        v = values[k].contiguous()
        buffers = [torch.empty_like(v) for _ in range(dist.get_world_size())]
        dist.all_gather(buffers, v)
        result[k] = torch.cat(buffers)
    return result


def rms(x):
    return torch.sqrt((x * x).mean()) + 1e-6


class Controller:
    """Closed-loop adaptive fidelity weighting over paired terminal scores."""

    def __init__(self, recipe, mu_init=0.5, eta_mu=0.02, max_val=4.0):
        self.recipe = recipe
        self.mu = float(mu_init)
        self.eta_mu = float(eta_mu)
        self.max_val = float(max_val)

    @torch.no_grad()
    def __call__(self, plus, minus):
        a, b = _gather(plus), _gather(minus)
        cfg = self.recipe
        differences = {}
        for key in set(cfg.preference) | set(cfg.fidelity):
            delta = a[key] - b[key]
            if not torch.isfinite(delta).all():
                raise FloatingPointError(f"Non-finite reward difference for {key}")
            differences[key] = delta / rms(delta)

        def combine(weights):
            return 0.5 * sum(
                w * (-differences[k] if k in LOWER_IS_BETTER else differences[k])
                for k, w in weights.items()
            )

        dp, df = combine(cfg.preference), combine(cfg.fidelity)
        alignment = float((dp * df).sum())
        energy = float(df.square().sum())

        total = mass = 0.0
        for k, reference in cfg.references.items():
            mean = 0.5 * (a[k].mean() + b[k].mean())
            value = (
                reference / (float(mean) + 1e-6) if k == "dino" else float(mean) / reference
            )
            weight = cfg.fidelity[k]
            total += weight * value
            mass += weight
        score = float(total / mass)

        self.mu = min(
            self.max_val, max(0.0, self.mu + self.eta_mu * (cfg.target - score))
        )
        lam = min(
            self.max_val,
            max(0.0, (self.mu * energy - alignment) / (energy + 1e-6)),
        )
        reward = cfg.preference_weight * dp + lam * df
        reference = cfg.preference_weight * dp + cfg.calibration_weight * df
        reward = reward * (rms(reference) / rms(reward))

        if dist.is_initialized():
            reward = reward.chunk(dist.get_world_size())[dist.get_rank()]
        return reward, {"lambda": lam, "mu": self.mu, "fidelity": score}


def pair_noise(epsilon, delta, w=0.25):
    shared = (1.0 - w**2) ** 0.5 * epsilon
    return shared + w * delta, shared - w * delta


def branch_ratio(v, ref, half_difference):
    dims = tuple(range(1, v.ndim))
    normalized = half_difference / (
        half_difference.square().mean(dim=dims, keepdim=True) + 1e-6
    )
    target = (ref - normalized).detach()
    log_ratio = -(v - target).square().mean(
        dim=dims
    ) + normalized.detach().square().mean(dim=dims)
    return log_ratio.clamp(-20.0, 20.0).exp()


def pair_loss(
    name, v1, v2, ref1, ref2, delta, reward, clip_range=0.03, trust_weight=1.0
):
    """Compute the paired APD-Flow proxy loss with common-mode regularization."""
    offset = delta.detach() / 2.0
    if name != "dit4sr":
        offset = -offset
    r1 = branch_ratio(v1, ref1, offset)
    r2 = branch_ratio(v2, ref2, -offset)
    pref = 0.5 * (-reward * r1 + reward * r2)
    penalty = (
        reward.abs() * trust_weight / (8.0 * clip_range)
        * ((r1 - 1.0) + (r2 - 1.0)).square()
    )
    return (pref + penalty).mean()
