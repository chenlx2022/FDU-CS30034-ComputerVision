"""Contract checks for paired data, model variants, checkpoints and RGB metrics."""
import copy
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from sr.data import PairedImages, TrainingPatches, validate_manifest
from sr.engine import bicubic
from sr.metrics import rgb_metrics
from sr.model import EDSR, MultiScaleFusion, VARIANTS, load_model, parameter_count
from sr.prepare import assign_splits, scan_pairs
from sr.utils import atomic_save, write_json

MODEL = {"n_blocks": 2, "n_feats": 8, "bottleneck": 4, "fusion_after": [1, 2], "scale": 2}
PROTOCOL = {"border": 0, "data_range": 1.0, "ssim_win_size": 11, "ssim_sigma": 1.5}


class ModelContracts(unittest.TestCase):
    def test_all_variants_double_odd_image_dimensions_and_backpropagate(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                torch.manual_seed(1)
                model = EDSR(MODEL, variant)
                output = model(torch.rand(1, 3, 9, 11))
                self.assertEqual(tuple(output.shape), (1, 3, 18, 22))
                output.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_global_and_spatial_have_identical_parameter_counts(self):
        self.assertEqual(parameter_count(EDSR(MODEL, "global")), parameter_count(EDSR(MODEL, "spatial")))

    def test_zero_logits_recover_fixed_average(self):
        torch.manual_seed(2)
        spatial = MultiScaleFusion(8, 4, "spatial")
        torch.nn.init.zeros_(spatial.gate.weight)
        torch.nn.init.zeros_(spatial.gate.bias)
        mean = MultiScaleFusion(8, 4, "mean")
        mean.load_state_dict({k: v for k, v in spatial.state_dict().items() if not k.startswith("gate.")})
        global_fusion = MultiScaleFusion(8, 4, "global")
        global_fusion.load_state_dict(spatial.state_dict())
        value = torch.rand(2, 8, 7, 9)
        torch.testing.assert_close(mean(value), spatial(value))
        torch.testing.assert_close(mean(value), global_fusion(value))

    def test_checkpoint_roundtrip_preserves_prediction(self):
        model = EDSR(MODEL, "spatial").eval()
        value = torch.rand(1, 3, 5, 7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            atomic_save({"format_version": 1, "variant": "spatial", "config": {"model": MODEL},
                         "model": model.state_dict()}, path)
            restored, _ = load_model(path, torch.device("cpu"))
            torch.testing.assert_close(model(value), restored(value))


class MetricContracts(unittest.TestCase):
    def test_identity_and_known_rgb_error(self):
        reference = torch.full((3, 17, 19), 0.5)
        identity = rgb_metrics(reference, reference, PROTOCOL)
        self.assertTrue(math.isinf(identity["psnr_rgb_db"]))
        self.assertAlmostEqual(identity["ssim_rgb"], 1.0)
        shifted = rgb_metrics(reference + 0.1, reference, PROTOCOL)
        self.assertAlmostEqual(shifted["psnr_rgb_db"], 20.0, places=5)

    def test_all_rgb_channels_contribute(self):
        reference = torch.full((3, 17, 19), 0.5)
        prediction = reference.clone()
        prediction[2] += 0.1
        scores = rgb_metrics(prediction, reference, PROTOCOL)
        self.assertAlmostEqual(scores["psnr_rgb_db"], -10 * math.log10(0.01 / 3), places=5)

    def test_invalid_metric_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            rgb_metrics(torch.zeros(3, 4, 4), torch.zeros(3, 4, 4), PROTOCOL)
        prediction = torch.zeros(3, 17, 19)
        prediction[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            rgb_metrics(prediction, torch.zeros_like(prediction), PROTOCOL)

    def test_bicubic_preserves_constant_rgb(self):
        value = torch.full((1, 3, 13, 17), 0.25)
        result = bicubic(value)
        self.assertEqual(tuple(result.shape), (1, 3, 26, 34))
        torch.testing.assert_close(result, torch.full_like(result, 0.25))


class DataContracts(unittest.TestCase):
    def fixture(self, root):
        rng = np.random.default_rng(10)
        for split, names in (("Train", ("001", "002", "003")), ("Test", ("004",))):
            for name in names:
                directory = root / "Canon" / split / "2"
                directory.mkdir(parents=True, exist_ok=True)
                lr = rng.integers(0, 256, (17, 19, 3), dtype=np.uint8)
                hr = lr.repeat(2, axis=0).repeat(2, axis=1)
                Image.fromarray(lr).save(directory / f"{name}_LR2.png")
                Image.fromarray(hr).save(directory / f"{name}_HR.png")
        rows = assign_splits(scan_pairs(root), 0.34, 42)
        return {"format_version": 1, "scale": 2, "data_root": str(root), "samples": rows}

    def test_joint_crop_rotation_and_resume_index_are_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            path = root / "manifest.json"
            write_json(path, manifest)
            pairs = PairedImages(path, "train")
            patches = TrainingPatches(pairs, 8, 100, 42)
            for index in (0, 7, 53):
                lr, hr = patches[index]
                torch.testing.assert_close(F.interpolate(lr.unsqueeze(0), scale_factor=2, mode="nearest")[0], hr)
                repeated = TrainingPatches(pairs, 8, 100, 42)[index]
                torch.testing.assert_close(lr, repeated[0])
                torch.testing.assert_close(hr, repeated[1])

    def test_leakage_and_modified_images_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = self.fixture(root)
            corrupted = copy.deepcopy(manifest)
            train = next(r for r in corrupted["samples"] if r["split"] == "train")
            val = next(r for r in corrupted["samples"] if r["split"] == "val")
            val["group"] = train["group"]
            with self.assertRaises(ValueError):
                validate_manifest(corrupted)
            path = root / "manifest.json"
            write_json(path, manifest)
            row = next(r for r in manifest["samples"] if r["split"] == "train")
            Image.new("RGB", tuple(row["lr_size"]), (0, 0, 0)).save(root / row["lr"])
            with self.assertRaises(ValueError):
                PairedImages(path, "train")

    def test_non_x2_data_is_rejected_instead_of_resized(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            Image.new("RGB", (19, 17)).save(root / "Canon" / "Train" / "2" / "001_HR.png")
            with self.assertRaises(ValueError):
                scan_pairs(root)


if __name__ == "__main__":
    unittest.main()
