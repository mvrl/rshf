import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

import rshf
from rshf.geoclip import GeoCLIP, GeoCLIPConfig

# A tiny randomly initialised CLIP image tower, so the tests run offline.
TINY_VISION = {"hidden_size": 32, "intermediate_size": 37, "num_hidden_layers": 2, "num_attention_heads": 4,
               "image_size": 28, "patch_size": 14, "projection_dim": 16}
LOCS = torch.tensor([[38.6, -90.2], [-33.9, 151.2]])


def author_release(folder, model):
    """Write `model` in the layout of the authors' Hub release (VicenteVivanco/geoclip-geolocation)."""
    weights = {f"location_encoder.{k}": v for k, v in model.state_dict().items() if k.startswith("LocEnc")}
    weights.update({k: v for k, v in model.state_dict().items() if k.startswith("image_encoder.mlp.")})
    weights["logit_scale"] = torch.tensor(3.0)
    save_file({k: v.contiguous() for k, v in weights.items()}, str(Path(folder) / "model.safetensors"))
    config = {"model_type": "geoclip-geolocation", "embedding_dim": 512, "sigma": model.config.sigma,
              "backbone": {"vision_config": TINY_VISION}}
    (Path(folder) / "config.json").write_text(json.dumps(config))


class GeoCLIPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = GeoCLIP(GeoCLIPConfig(sigma=[1, 16], image_backbone={"vision_config": TINY_VISION})).eval()

    def test_location_only_model(self):
        model = GeoCLIP(GeoCLIPConfig(sigma=[1, 16]))
        self.assertIsNone(model.image_encoder)
        self.assertEqual(model(LOCS).shape, (2, 512))
        with self.assertRaisesRegex(ValueError, "geoclip-geolocation"):
            model.encode_image(torch.zeros(1, 3, 28, 28))

    def test_location_round_trip_unchanged(self):
        # A dict config, as the Hub loader passes it (GeoCLIPConfig objects don't save their fields
        # under transformers 5; that predates the image encoder).
        model = GeoCLIP({"sigma": [1, 16], "input_size": 2, "encoded_size": 256, "dim": 512}).eval()
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            loaded = GeoCLIP.from_pretrained(folder)
        self.assertIsNone(loaded.image_encoder)
        self.assertTrue(torch.equal(loaded(LOCS), model(LOCS)))

    def test_encode_image_tensor_and_pil(self):
        with torch.no_grad():
            self.assertEqual(self.model.encode_image(torch.rand(2, 3, 28, 28)).shape, (2, 512))
            image = Image.fromarray(np.random.randint(0, 255, (40, 50, 3), dtype=np.uint8))
            from_pil = self.model.encode_image([image])
            pixels = self.model.image_encoder.processor(images=[image], return_tensors="pt")["pixel_values"]
            self.assertEqual(pixels.shape, (1, 3, 28, 28))
            self.assertTrue(torch.allclose(from_pil, self.model.encode_image(pixels)))

    def test_image_backbone_is_frozen(self):
        self.assertFalse(any(p.requires_grad for p in self.model.image_encoder.clip.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.model.image_encoder.mlp.parameters()))

    def test_loads_author_release(self):
        with tempfile.TemporaryDirectory() as folder:
            author_release(folder, self.model)
            loaded = GeoCLIP.from_pretrained(folder)
            via_registry = rshf.from_pretrained("geoclip", folder)
        pixels = torch.rand(1, 3, 28, 28)
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(LOCS), self.model(LOCS)))
            self.assertTrue(torch.equal(via_registry(LOCS), self.model(LOCS)))
            # The CLIP tower comes from its own repository, so only the MLP is compared here.
            feats = torch.rand(1, 16)
            self.assertTrue(torch.equal(loaded.image_encoder.mlp(feats), self.model.image_encoder.mlp(feats)))
            self.assertEqual(loaded.encode_image(pixels).shape, (1, 512))
        # The loaded model saves and reloads in rshf's own format.
        with tempfile.TemporaryDirectory() as folder:
            loaded.save_pretrained(folder)
            again = GeoCLIP.from_pretrained(folder)
        with torch.no_grad():
            self.assertTrue(torch.equal(again.encode_image(pixels), loaded.encode_image(pixels)))
            self.assertTrue(torch.equal(again(LOCS), loaded(LOCS)))

    def test_author_release_with_wrong_keys_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            author_release(folder, self.model)
            path = Path(folder) / "model.safetensors"
            save_file({"location_encoder.LocEnc0.capsule.1.bias": torch.zeros(1024)}, str(path))
            with self.assertRaisesRegex(RuntimeError, "missing"):
                GeoCLIP.from_pretrained(folder)


if __name__ == "__main__":
    unittest.main()
