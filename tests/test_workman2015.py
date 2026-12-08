import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import rshf
from rshf.workman2015 import Workman2015


class Workman2015ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.legacy = Workman2015(variant="legacy_cvplaces", embed_dim=205).eval()
        cls.repro = Workman2015(variant="repro_alexnet", embed_dim=1000).eval()
        cls.modern = Workman2015(
            variant="modern_convnext",
            embed_dim=768,
            backbone_name="convnext_tiny.fb_in22k_ft_in1k",
            normalize=True,
            use_logit_scale=True,
        ).eval()

    def test_legacy_cvplaces_preprocessing_and_shapes(self):
        # Verify exact BGR channel swap + mean subtraction + 227x227 resize
        with torch.no_grad():
            self.legacy.ground_mean_bgr.fill_(10.0)
            self.legacy.aerial_mean_bgr.fill_(20.0)
            # Constant RGB image: R=1.0, G=0.5, B=0.0 -> BGR = [0, 127.5, 255]
            rgb = torch.tensor([1.0, 0.5, 0.0]).view(1, 3, 1, 1).expand(1, 3, 64, 64).clone()
            g_in = self.legacy.preprocess_ground(rgb)
            a_in = self.legacy.preprocess_aerial(rgb)

            self.assertEqual(g_in.shape, (1, 3, 227, 227))
            self.assertEqual(a_in.shape, (1, 3, 227, 227))
            torch.testing.assert_close(
                g_in[0, :, 0, 0], torch.tensor([-10.0, 117.5, 245.0]), atol=1e-4, rtol=0.0
            )
            torch.testing.assert_close(
                a_in[0, :, 0, 0], torch.tensor([-20.0, 107.5, 235.0]), atol=1e-4, rtol=0.0
            )

            out = self.legacy(ground=g_in, aerial=a_in)
            self.assertEqual(set(out.keys()), {"ground", "aerial"})
            self.assertEqual(out["ground"].shape, (1, 205))
            self.assertEqual(out["aerial"].shape, (1, 205))
            self.assertTrue(torch.isfinite(out["ground"]).all())
            self.assertTrue(torch.isfinite(out["aerial"]).all())

    def test_repro_alexnet_forward_single_and_dual_views(self):
        img = Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))
        g_in = self.repro.preprocess_ground([img, img])
        a_in = self.repro.preprocess_aerial(torch.zeros(2, 3, 64, 64))
        self.assertEqual(g_in.shape, (2, 3, 224, 224))
        torch.testing.assert_close(g_in, a_in)

        with torch.no_grad():
            g_only = self.repro(ground=g_in)
            a_only = self.repro(aerial=a_in)
            both = self.repro(ground=g_in, aerial=a_in)

        self.assertEqual(g_only.shape, (2, 1000))
        self.assertEqual(a_only.shape, (2, 1000))
        torch.testing.assert_close(both["ground"], g_only)
        torch.testing.assert_close(both["aerial"], a_only)

    def test_modern_convnext_l2_normalization_and_logit_scale(self):
        self.assertTrue(hasattr(self.modern, "logit_scale"))
        x = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            g_emb = self.modern.encode_ground(x)
            a_emb = self.modern.encode_aerial(x)
        self.assertEqual(g_emb.shape, (2, 768))
        self.assertEqual(a_emb.shape, (2, 768))
        torch.testing.assert_close(g_emb.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=0.0)
        torch.testing.assert_close(a_emb.norm(dim=-1), torch.ones(2), atol=1e-5, rtol=0.0)

    def test_registry_config_and_safetensors_round_trip(self):
        self.assertIn("workman2015", rshf.list_architectures())
        model = rshf.from_config(
            "workman2015",
            {
                "variant": "modern_convnext",
                "embed_dim": 768,
                "backbone_name": "convnext_tiny.fb_in22k_ft_in1k",
                "normalize": True,
                "use_logit_scale": True,
            },
        ).eval()
        self.assertIsInstance(model, Workman2015)

        probe = torch.randn(1, 3, 224, 224)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            cfg = json.loads((Path(tmp) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["variant"], "modern_convnext")
            self.assertEqual(cfg["embed_dim"], 768)
            self.assertTrue(cfg["normalize"])
            self.assertTrue((Path(tmp) / "model.safetensors").is_file())

            restored = rshf.from_pretrained("workman2015", Path(tmp), local_files_only=True).eval()
            self.assertIsInstance(restored, Workman2015)
            with torch.inference_mode():
                torch.testing.assert_close(restored.encode_ground(probe), model.encode_ground(probe))
                torch.testing.assert_close(restored.encode_aerial(probe), model.encode_aerial(probe))

    def test_input_validation_errors(self):
        with self.assertRaises(ValueError):
            Workman2015(variant="unknown_variant")
        with self.assertRaises(ValueError):
            Workman2015(embed_dim=0)
        with self.assertRaises(ValueError):
            self.repro()
        with self.assertRaises(ValueError):
            self.legacy.encode_ground(torch.zeros(1, 3, 224, 224))
        with self.assertRaises(ValueError):
            self.repro.preprocess_ground([])


if __name__ == "__main__":
    unittest.main()
