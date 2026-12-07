import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import rshf
from rshf.gtloc import GTLoc


class GTLocTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vision_config = dict(
            hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1,
            projection_dim=8, image_size=16, patch_size=8,
        )
        cls.model = rshf.from_config("gtloc", {"vision_config": vision_config}).eval()

    def test_upstream_and_standalone_checkpoint_round_trips(self):
        images = torch.rand(2, 3, 16, 16)
        times = torch.tensor([[1, 1, 0, 0, 0], [12, 31, 23, 59, 59]])
        locations = torch.tensor([[0., 0.], [45., -90.]])
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            path = Path(directory)
            backbone = path / "clip"
            self.model.image_encoder.backbone.save_pretrained(backbone)
            weights = path / "gtloc.pt"
            # The release contains 59 tensors. The frozen CLIP weights are separate.
            state = {k: v for k, v in self.model.state_dict().items() if not k.startswith("image_encoder.backbone.")}
            self.assertEqual(len(state), 59)
            self.assertIn("time_encoder.TimeEnc2.capsule.7.weight", state)
            self.assertIn("location_encoder.LocEnc2.capsule.5.weight", state)
            torch.save(state, weights)

            expected = self.model(images, times, locations)
            # Latitude/longitude arrays often arrive from NumPy as float64.
            torch.testing.assert_close(self.model.location_encoder(locations.double()), expected[2], atol=1e-4, rtol=1e-3)
            upstream = rshf.from_pretrained("gtloc", weights, backbone=backbone, local_files_only=True)
            export = path / "export"
            upstream.save_pretrained(export)
            restored = GTLoc.from_pretrained(export, local_files_only=True)
            for model in (upstream, restored):
                self.assertFalse(model.training)
                for reference, actual in zip(expected, model(images, times, locations)):
                    self.assertEqual(actual.shape, (2, 512))
                    torch.testing.assert_close(actual, reference)

            # Incomplete task weights must not leave some encoders randomly initialized.
            torch.save({"img_time_logit_scale": state["img_time_logit_scale"]}, weights)
            with self.assertRaisesRegex(RuntimeError, "Missing keys.*image_encoder.mlp"):
                GTLoc.from_pretrained(weights, backbone=backbone, local_files_only=True)

    def test_angular_time_input_convention(self):
        times = torch.tensor([[1, 1, 0, 0, 0], [7, 1, 12, 0, 0], [1, 2, 0, 30, 15]])
        angles = torch.tensor([
            [-math.pi, -math.pi],
            [0., 0.],
            [-math.pi + 2 * math.pi / 365, -math.pi + 2 * math.pi * 1815 / 86400],
        ])
        with torch.inference_mode():
            expected = sum(capsule(angles) for capsule in self.model.time_encoder.values())
            torch.testing.assert_close(self.model.time_encoder(times), expected, atol=1e-4, rtol=1e-3)

    def test_preprocessing_center_and_ten_crop(self):
        image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (290, 375), dtype=np.uint8))
        center = GTLoc.preprocess_image(image)
        crops = GTLoc.preprocess_image(image, ten_crop=True)
        self.assertEqual(center.shape, (1, 3, 224, 224))
        self.assertEqual(crops.shape, (10, 3, 224, 224))
        torch.testing.assert_close(center[0], crops[4])

    def test_offline_release_cache_miss(self):
        with tempfile.TemporaryDirectory() as directory, patch("torch.hub.load_state_dict_from_url") as download:
            with self.assertRaisesRegex(FileNotFoundError, "offline cache"):
                GTLoc.from_pretrained(cache_dir=directory, local_files_only=True)
            download.assert_not_called()
