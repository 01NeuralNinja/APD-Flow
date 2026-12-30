"""CPU unit tests for APD-Flow training and inference."""

import argparse
import contextlib
import io
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import infer as infer_cli
import train
from apdflow.data import (
    FaceHQ,
    SRHQ,
    _circular_lowpass_kernel,
    _random_mixed_kernels,
    _seed_worker,
)
from apdflow.dit import _resolve_dit4sr_paths
from apdflow.flowie_bfr import _ensure_flowie_compat, _prepare_images_512
from apdflow.metrics import (
    ALL_METRICS,
    FR_METRICS,
    NR_METRICS,
    _ensure_eval_compat,
    pair_directories,
)
from apdflow.models import (
    MODELS,
    STEPS,
    build,
    list_images,
    load_third_party_ckpt,
    load_update,
)
from apdflow.objective import Controller, RECIPES, learning_rate, pair_loss, pair_noise
from apdflow.rewards import _legacy_torch_load


class _DummyPolicy:
    def __init__(self, model_name):
        self.model_name = model_name
        self.param = torch.nn.Parameter(torch.tensor(0.25))

    def prepare_cond(self, inputs):
        x = torch.zeros(len(inputs), 3, 16, 16)
        return x, x

    def null_context(self, batch_size):
        return None

    def rollout(self, cond, txt, x):
        n = STEPS[self.model_name]
        v = self.recompute_v(x, 0, cond, txt)
        return x + v, [x] * n, [v] * n

    def recompute_v(self, x, k, cond, txt):
        return self.param * x

    def decode(self, x):
        return x


class ObjectiveTests(unittest.TestCase):
    def test_supported_model_list(self):
        self.assertEqual(MODELS, ("flowie_bfr", "dit4sr"))
        self.assertEqual(set(STEPS), set(MODELS))
        self.assertEqual(set(RECIPES), set(MODELS))

    def test_pair_noise_antithetic_properties(self):
        torch.manual_seed(0)
        eps = torch.randn(4, 3, 16, 16)
        delta = torch.randn(4, 3, 16, 16)
        a, b = pair_noise(eps, delta, w=0.25)
        torch.testing.assert_close(a - b, 0.5 * delta)
        torch.testing.assert_close(0.5 * (a + b), (1.0 - 0.25**2) ** 0.5 * eps)

    def test_pair_loss_sign_convention(self):
        ref1 = torch.zeros(2, 3, 4, 4)
        ref2 = torch.zeros(2, 3, 4, 4)
        delta = torch.ones(2, 3, 4, 4)
        reward = torch.tensor([1.0, 1.0])

        for name, expected_sign in (("flowie_bfr", -1.0), ("dit4sr", 1.0)):
            v1 = ref1.clone().requires_grad_(True)
            v2 = ref2.clone().requires_grad_(True)
            loss = pair_loss(name, v1, v2, ref1, ref2, delta, reward)
            loss.backward()
            self.assertTrue(torch.all(v1.grad * expected_sign > 0))
            self.assertTrue(torch.all(v2.grad * expected_sign > 0))

    def test_controller_updates_mu_and_scales_reward(self):
        for recipe in RECIPES.values():
            ctrl = Controller(recipe)
            plus, minus = {}, {}
            for key in set(recipe.preference) | set(recipe.fidelity):
                plus[key] = torch.tensor([1.0, 0.5])
                minus[key] = torch.tensor([0.5, 1.0])
            reward, stats = ctrl(plus, minus)
            self.assertEqual(reward.shape, (2,))
            self.assertTrue(torch.isfinite(reward).all())
            self.assertGreaterEqual(stats["lambda"], 0.0)
            self.assertLessEqual(stats["lambda"], 4.0)

    def test_learning_rate_schedule(self):
        recipe = RECIPES["dit4sr"]
        self.assertAlmostEqual(learning_rate(recipe, 0, 100), recipe.lr)
        self.assertAlmostEqual(learning_rate(recipe, 100, 100), recipe.floor)
        self.assertAlmostEqual(learning_rate(recipe, 50, 0), recipe.lr)


class LoaderAndTrainingTests(unittest.TestCase):
    def test_load_update_strict_trainable_match(self):
        net = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        for p in net[0].parameters():
            p.requires_grad_(False)

        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "upd.pt"
            valid = {
                k: v.clone() + 1.0 for k, v in net.named_parameters() if v.requires_grad
            }
            torch.save(valid, ckpt)
            loaded = load_update(net, "flowie_bfr", ckpt)
            self.assertEqual(loaded, len(valid))

            bad_ckpt = Path(tmp) / "bad.pt"
            bad = dict(valid, extra_key=torch.zeros(1))
            torch.save(bad, bad_ckpt)
            with self.assertRaises(ValueError):
                load_update(net, "flowie_bfr", bad_ckpt)

    def test_build_requires_pretrained_files(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            wts = Path(tmp) / "wts"
            src.mkdir()
            wts.mkdir()
            for model_name in MODELS:
                with self.assertRaises(FileNotFoundError):
                    build(model_name, src, wts, device="cpu")

    def test_flowie_compat_and_image_sizing(self):
        saved = sys.modules.pop("lpips_pytorch", None)
        try:
            _ensure_flowie_compat()
            import lpips_pytorch

            x = torch.zeros(1, 3, 8, 8)
            mod = lpips_pytorch.LPIPS()
            with self.assertRaises(NotImplementedError):
                lpips_pytorch.lpips(x, x)
            with self.assertRaises(NotImplementedError):
                mod(x, x)
        finally:
            if saved is not None:
                sys.modules["lpips_pytorch"] = saved
            else:
                sys.modules.pop("lpips_pytorch", None)

        img512 = np.arange(512 * 512 * 3, dtype=np.uint8).reshape(512, 512, 3)
        img256 = np.zeros((256, 300, 3), dtype=np.uint8)
        out = _prepare_images_512([img512, img256])
        self.assertIs(out[0], img512)
        self.assertEqual(out[1].shape, (512, 512, 3))

        # FlowIE-BFR should not require a `lora/` subdir on disk before checking `lora_diffusion`.
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "FlowIE"
            wts = Path(tmp) / "weights"
            (src / "configs/model").mkdir(parents=True)
            (src / "configs/model/cldm.yaml").write_text("target: dummy\n", encoding="utf-8")
            wts.mkdir()
            (wts / "FlowIE_bfr_v1.ckpt").write_bytes(b"placeholder")
            orig_path = list(sys.path)
            try:
                with self.assertRaises(ImportError):
                    build("flowie_bfr", src, wts, device="cpu")
            finally:
                sys.path[:] = orig_path

    def test_dit4sr_resolves_flat_and_nested_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repo = root / "repo"
            flat = root / "flat"
            (flat / "dit4sr_f" / "transformer").mkdir(parents=True)
            resolved_flat = _resolve_dit4sr_paths(str(repo), str(flat))
            self.assertEqual(
                Path(resolved_flat["transformer"]).resolve(),
                (flat / "dit4sr_f" / "transformer").resolve(),
            )

            nested = root / "nested"
            (nested / "DiT4SR" / "dit4sr_f" / "transformer").mkdir(parents=True)
            resolved_nested = _resolve_dit4sr_paths(str(repo), str(nested))
            self.assertEqual(
                Path(resolved_nested["transformer"]).resolve(),
                (nested / "DiT4SR" / "dit4sr_f" / "transformer").resolve(),
            )

            empty = root / "empty"
            empty.mkdir()
            resolved_empty = _resolve_dit4sr_paths(str(repo), str(empty))
            self.assertEqual(
                Path(resolved_empty["transformer"]).resolve(),
                (empty / "dit4sr_f" / "transformer").resolve(),
            )

    def test_third_party_legacy_checkpoint_loader_and_worker_seed(self):
        with TemporaryDirectory() as tmp:
            legacy = Path(tmp) / "legacy.ckpt"
            payload = {
                "hyper_parameters": argparse.Namespace(arch="ir_101"),
                "state_dict": {"w": torch.tensor([1.0, 2.0])},
            }
            torch.save(payload, legacy)
            loaded = load_third_party_ckpt(legacy)
            torch.testing.assert_close(loaded["state_dict"]["w"], payload["state_dict"]["w"])

            orig_load = torch.load
            with _legacy_torch_load():
                loaded2 = torch.load(legacy, map_location="cpu")
            self.assertIs(torch.load, orig_load)
            torch.testing.assert_close(loaded2["state_dict"]["w"], payload["state_dict"]["w"])

        torch.manual_seed(101)
        _seed_worker(0)
        a_np, a_py = float(np.random.rand()), random.random()
        torch.manual_seed(102)
        _seed_worker(1)
        b_np, b_py = float(np.random.rand()), random.random()
        self.assertNotEqual(a_np, b_np)
        self.assertNotEqual(a_py, b_py)

    def test_builtin_degradations_and_eval_compat(self):
        from PIL import Image

        np.random.seed(0)
        for kind in (
            "iso",
            "aniso",
            "generalized_iso",
            "generalized_aniso",
            "plateau_iso",
            "plateau_aniso",
        ):
            k = _random_mixed_kernels(
                [kind], [1.0], 21, [0.2, 3.0], [0.2, 3.0], [-np.pi, np.pi]
            )
            self.assertEqual(k.shape, (21, 21))
            self.assertTrue(np.isfinite(k).all())
            self.assertAlmostEqual(float(k.sum()), 1.0, places=5)

        sinc = _circular_lowpass_kernel(np.pi / 2.0, 21)
        self.assertEqual(sinc.shape, (21, 21))
        self.assertTrue(np.isfinite(sinc).all())
        self.assertAlmostEqual(float(sinc.sum()), 1.0, places=5)

        with TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample.png"
            arr = np.random.randint(0, 256, size=(512, 512, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            for ds_cls in (FaceHQ, SRHQ):
                gt, lq = ds_cls([img_path])[0]
                self.assertEqual(gt.shape, (512, 512, 3))
                self.assertEqual(lq.shape, (512, 512, 3))
                self.assertGreaterEqual(float(gt.min()), -1.0)
                self.assertLessEqual(float(gt.max()), 1.0)
                self.assertGreaterEqual(float(lq.min()), 0.0)
                self.assertLessEqual(float(lq.max()), 1.0)

        saved_pkg = sys.modules.pop("pkg_resources", None)
        saved_ft = sys.modules.pop("torchvision.transforms.functional_tensor", None)
        try:
            _ensure_eval_compat()
            self.assertIn("torchvision.transforms.functional_tensor", sys.modules)
            if saved_pkg is None and "pkg_resources" in sys.modules:
                import pkg_resources

                self.assertTrue(hasattr(pkg_resources.packaging, "version"))
        finally:
            if saved_pkg is not None:
                sys.modules["pkg_resources"] = saved_pkg
            if saved_ft is not None:
                sys.modules["torchvision.transforms.functional_tensor"] = saved_ft

    def test_train_update_step(self):
        for model_name in MODELS:
            policy = _DummyPolicy(model_name)
            opt = torch.optim.AdamW([policy.param], lr=1e-2)
            cond = (torch.zeros(2, 3, 16, 16), torch.zeros(2, 3, 16, 16))
            x1 = torch.ones(2, 3, 16, 16)
            x2 = 0.5 * torch.ones(2, 3, 16, 16)
            n = STEPS[model_name]
            data = (
                cond,
                None,
                [x1] * n,
                [x2] * n,
                [0.25 * x1] * n,
                [0.25 * x2] * n,
                x1 - x2,
                torch.tensor([1.0, 0.5]),
                {"lambda": 0.5, "mu": 0.5, "fidelity": 1.0},
            )
            metrics = train.update(
                policy,
                model_name,
                data,
                opt,
                [policy.param],
                lr=1e-2,
                clip=1.0,
                offload=False,
                clip_range=0.03,
                trust_weight=1.0,
            )
            self.assertGreater(metrics["grad_norm"], 0.0)


class CLITests(unittest.TestCase):
    def test_train_parse_yaml_and_cli_override(self):
        cfg_dir = Path(__file__).resolve().parents[1] / "configs"
        dit_default = train.parse(["--config", str(cfg_dir / "dit4sr.yaml")])
        self.assertEqual(dit_default.model, "dit4sr")
        self.assertIsNone(dit_default.steps)
        self.assertEqual(dit_default.decay_updates, 0)
        self.assertEqual(dit_default.save_every, 100)

        args = train.parse(["--config", str(cfg_dir / "dit4sr.yaml"), "--steps", "42"])
        self.assertEqual(args.model, "dit4sr")
        self.assertEqual(args.steps, 42)

        bfr_args = train.parse(["--config", str(cfg_dir / "flowie_bfr.yaml")])
        self.assertEqual(bfr_args.model, "flowie_bfr")
        self.assertIsNone(bfr_args.steps)
        self.assertEqual(bfr_args.decay_updates, 0)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                train.parse(["--config", str(cfg_dir / "dit4sr.yaml"), "--save-every", "0"])

    def test_infer_default_config_disables_metrics(self):
        cfg = Path(__file__).resolve().parents[1] / "configs" / "infer.yaml"
        args = infer_cli.parse(["--config", str(cfg)])
        self.assertEqual(args.metrics, [])
        self.assertEqual(args.model, "flowie_bfr")
        base_override = infer_cli.parse(["--config", str(cfg), "--base"])
        self.assertTrue(base_override.base)
        self.assertIsNone(base_override.checkpoint)

    def test_infer_metrics_cli(self):
        self.assertEqual(
            set(ALL_METRICS),
            {"liqe", "qalign", "clip_sim", "deg", "lmd", "clipiqa"},
        )
        self.assertEqual(set(NR_METRICS) | set(FR_METRICS), set(ALL_METRICS))

        base_argv = "--model dit4sr --source s --weights w --base --input i --output o".split()
        default_args = infer_cli.parse(base_argv)
        self.assertEqual(default_args.metrics, [])

        args = infer_cli.parse(base_argv + ["--metrics", "liqe", "qalign", "clipiqa"])
        self.assertEqual(args.metrics, ["liqe", "qalign", "clipiqa"])

        args_fr = infer_cli.parse(base_argv + ["--gt", "g", "--metrics", "clip_sim"])
        self.assertEqual(args_fr.metrics, ["clip_sim"])

        args_skip = infer_cli.parse(["--skip-infer", "--output", "o", "--metrics", "liqe"])
        self.assertTrue(args_skip.skip_infer)
        self.assertEqual(args_skip.metrics, ["liqe"])

        for bad_argv in (
            base_argv + ["--metrics", "unknown_metric"],
            base_argv + ["--metrics", "clip_sim"],
            base_argv + ["--gt", "g", "--metrics", "deg"],
            base_argv + ["--gt", "g", "--metrics", "lmd"],
            base_argv + ["--shards", "2", "--shard", "0", "--metrics", "liqe"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    infer_cli.parse(bad_argv)

    def test_list_images_and_pairing(self):
        with TemporaryDirectory() as tmp:
            pred = Path(tmp) / "pred"
            gt = Path(tmp) / "gt"
            pred.mkdir()
            gt.mkdir()
            (pred / "001.png").write_bytes(b"x")
            (gt / "001.jpg").write_bytes(b"y")
            ps, gs = pair_directories(pred, gt)
            self.assertEqual(len(ps), 1)
            self.assertEqual(len(gs), 1)
            self.assertEqual(list_images(pred)[0].stem, "001")
            self.assertEqual(list_images(pred / "001.png")[0].stem, "001")


if __name__ == "__main__":
    unittest.main()
