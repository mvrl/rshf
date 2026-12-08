import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import rshf
from rshf.dynamic_map import DynamicMap, ecef, time_cyclic, time_original, time_solar


class DynamicMapEncodingTests(unittest.TestCase):
    def test_ecef_no_dateline_seam_and_unit_scale(self):
        lat = torch.tensor([0.0, 0.0, 90.0])
        lon = torch.tensor([180.0, -180.0, 0.0])
        xyz = ecef(lat, lon)
        self.assertEqual(xyz.shape, (3, 3))
        torch.testing.assert_close(xyz[0], xyz[1], atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(xyz[0].norm().item(), 1.0, places=5)
        self.assertLess(xyz[2, 2].item(), 1.0)  # WGS84 polar flattening

    def test_time_encodings_shapes_and_bounds(self):
        lat = torch.tensor([38.63, -33.87])
        lon = torch.tensor([-90.20, 151.21])
        month = torch.tensor([1.0, 12.0])
        hour = torch.tensor([0.0, 23.0])

        orig = time_original(month, hour)
        self.assertEqual(orig.shape, (2, 2))
        torch.testing.assert_close(orig, torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))

        cyc = time_cyclic(month, hour)
        self.assertEqual(cyc.shape, (2, 4))
        self.assertTrue((cyc.abs() <= 1.0 + 1e-6).all())

        doy = torch.tensor([172.0, 172.0])  # June solstice
        sol = time_solar(lat, lon, doy, torch.tensor([18.0, 2.0]))  # local noon at both longitudes
        self.assertEqual(sol.shape, (2, 5))
        self.assertTrue(torch.isfinite(sol).all())
        # Northern summer noon has higher solar elevation than southern winter noon
        self.assertGreater(sol[0, 0].item(), sol[1, 0].item())


class DynamicMapModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.repro = DynamicMap(place_dim=16, time_enc="original").eval()
        cls.modern = DynamicMap(place_dim=12, time_enc="solar").eval()
        cls.timeloc = DynamicMap(place_dim=0, time_enc="cyclic", use_place=False).eval()

    def test_forward_returns_512d_embeddings_by_default_and_logits_when_requested(self):
        lat = torch.tensor([38.63, 37.77])
        lon = torch.tensor([-90.20, -122.42])
        month = torch.tensor([7.0, 1.0])
        hour = torch.tensor([14.0, 20.0])
        place = torch.randn(2, 16)

        with torch.no_grad():
            emb_places = self.repro(lat, lon, month, hour, place)
            emb_trans = self.repro(lat, lon, month, hour, place, head="transient")
            logits = self.repro(lat, lon, month, hour, place, return_feats=False)

        self.assertEqual(emb_places.shape, (2, 512))
        self.assertEqual(emb_trans.shape, (2, 512))
        self.assertEqual(set(logits.keys()), {"places", "transient"})
        self.assertEqual(logits["places"].shape, (2, 365))
        self.assertEqual(logits["transient"].shape, (2, 40))

    def test_embed_matches_forward_without_grad_and_broadcasts_scalars(self):
        lat = torch.tensor([38.63, 37.77])
        lon = torch.tensor([-90.20, -122.42])
        place = torch.randn(2, 12)

        emb = self.modern.embed(lat, lon, month=7.0, hour=18.0, place=place)
        ref = self.modern(
            lat, lon, torch.tensor([7.0, 7.0]), torch.tensor([18.0, 18.0]), place, return_feats=True
        )
        self.assertFalse(emb.requires_grad)
        torch.testing.assert_close(emb, ref)

        emb_doy = self.modern.embed(lat, lon, month=7.0, hour=18.0, place=place, doy=200.0)
        self.assertEqual(emb_doy.shape, (2, 512))
        self.assertFalse(torch.allclose(emb, emb_doy))

    def test_use_place_false_variant(self):
        lat = torch.tensor([38.63, -3.1])
        lon = torch.tensor([-90.20, 60.0])
        with torch.no_grad():
            emb = self.timeloc(lat, lon, month=5.0, hour=12.0)
            logits = self.timeloc(lat, lon, month=5.0, hour=12.0, return_feats=False)
        self.assertEqual(emb.shape, (2, 512))
        self.assertEqual(logits["places"].shape, (2, 365))
        self.assertEqual(logits["transient"].shape, (2, 40))

    def test_registry_config_and_safetensors_round_trip(self):
        self.assertIn("dynamic_map", rshf.list_architectures())
        model = rshf.from_config(
            "dynamic_map",
            {"place_dim": 12, "time_enc": "solar", "heads": {"places": 365, "transient": 40}},
        ).eval()

        lat = torch.tensor([38.63, 37.77])
        lon = torch.tensor([-90.20, -122.42])
        month = torch.tensor([7.0, 1.0])
        hour = torch.tensor([18.0, 4.0])
        place = torch.randn(2, 12)

        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            cfg = json.loads((Path(tmp) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["place_dim"], 12)
            self.assertEqual(cfg["time_enc"], "solar")
            self.assertTrue((Path(tmp) / "model.safetensors").is_file())

            restored = rshf.from_pretrained("dynamic_map", Path(tmp), local_files_only=True).eval()
            self.assertIsInstance(restored, DynamicMap)
            with torch.inference_mode():
                torch.testing.assert_close(
                    restored(lat, lon, month, hour, place),
                    model(lat, lon, month, hour, place),
                )
                ref_logits = model(lat, lon, month, hour, place, return_feats=False)
                new_logits = restored(lat, lon, month, hour, place, return_feats=False)
                for key in ("places", "transient"):
                    torch.testing.assert_close(new_logits[key], ref_logits[key])

    def test_preprocess_overhead_and_extract_does_not_pollute_state_dict(self):
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        batch = DynamicMap.preprocess_overhead([img, img])
        self.assertEqual(batch.shape, (2, 3, 224, 224))
        self.assertTrue(torch.isfinite(batch).all())

        tensor_batch = DynamicMap.preprocess_overhead(torch.zeros(1, 3, 64, 64))
        self.assertEqual(tensor_batch.shape, (1, 3, 224, 224))
        torch.testing.assert_close(tensor_batch[0], batch[0])

        class _FakeResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 1000)

            def forward(self, x):
                return torch.ones(x.shape[0], 2048, device=x.device)

        model = DynamicMap(place_dim=2048).eval()
        keys_before = set(model.state_dict().keys())
        with patch("torchvision.models.resnet50", return_value=_FakeResNet()):
            feats = model.extract_place_features(img)
        self.assertEqual(feats.shape, (1, 2048))
        self.assertEqual(set(model.state_dict().keys()), keys_before)

    def test_input_validation_errors(self):
        with self.assertRaises(ValueError):
            DynamicMap(time_enc="invalid")
        with self.assertRaises(ValueError):
            DynamicMap(use_time=False, use_loc=False, use_place=False)
        with self.assertRaises(ValueError):
            self.repro(torch.tensor([38.6]), torch.tensor([-90.2]), 7.0, 12.0, place=None)
        with self.assertRaises(ValueError):
            self.repro(torch.tensor([38.6]), torch.tensor([-90.2]), 7.0, 12.0, place=torch.zeros(1, 4))
        with self.assertRaises(ValueError):
            self.repro(
                torch.tensor([38.6]),
                torch.tensor([-90.2]),
                7.0,
                12.0,
                place=torch.zeros(1, 16),
                head="unknown",
            )


if __name__ == "__main__":
    unittest.main()
