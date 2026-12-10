import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import rshf
from rshf.satclip import CHECKPOINTS, S2_BANDS, SatClip

LOCS = torch.tensor([[-90.2, 38.6], [139.7, 35.7]]).double()


def _lightning_checkpoint(model, vision_layers, legendre_polys, path):
    """Write a state dict in the layout of Microsoft's SatCLIP .ckpt files."""
    state = {f"model.{k}": v for k, v in model.state_dict().items()}
    # The released files also hold duplicate location weights and the CLIP temperature.
    state.update({f"model.nnet.{k}": v for k, v in model.location.nnet.state_dict().items()})
    state["model.logit_scale"] = torch.tensor(2.66)
    hparams = dict(embed_dim=256, image_resolution=256, vision_layers=vision_layers, in_channels=12,
                   le_type="sphericalharmonics", pe_type="siren", legendre_polys=legendre_polys,
                   capacity=512, num_hidden_layers=2, eval_downstream=False)
    torch.save({"state_dict": state, "hyper_parameters": hparams}, path)


class SatClipTests(unittest.TestCase):
    def test_location_only_default_is_unchanged(self):
        model = SatClip().eval()
        self.assertFalse(hasattr(model, "visual"))
        self.assertTrue(all(k.startswith("location.") for k in model.state_dict()))
        with torch.no_grad():
            emb = model(LOCS)
            torch.testing.assert_close(model.encode_location(LOCS.float()), emb)
        self.assertEqual(emb.shape, (2, 256))
        self.assertEqual(emb.dtype, torch.float64)
        with self.assertRaisesRegex(RuntimeError, "no image encoder"):
            model.encode_image(torch.zeros(1, 13, 32, 32))

    def test_registry(self):
        self.assertIn("satclip", rshf.list_architectures())
        self.assertIsInstance(rshf.from_config("satclip", {}), SatClip)

    def test_checkpoint_names(self):
        self.assertEqual(len(CHECKPOINTS), 6)
        self.assertEqual(CHECKPOINTS["microsoft/SatCLIP-ViT16-L40"], "satclip-vit16-l40.ckpt")
        self.assertEqual(CHECKPOINTS["microsoft/SatCLIP-ResNet18-L10"], "satclip-resnet18-l10.ckpt")

    def test_image_encoders(self):
        for name, size in (("resnet18", 64), ("vit16", 224)):
            with self.subTest(name=name):
                model = SatClip(vision_encoder=name, legendre_polys=10).eval()
                with torch.no_grad():
                    emb = model.encode_image(torch.rand(2, 13, size, size))
                self.assertEqual(emb.shape, (2, 256))
        with self.assertRaises(ValueError):
            SatClip(vision_encoder="resnet34")

    def test_preprocess(self):
        dn = torch.arange(1, 13, dtype=torch.float32).view(1, 12, 1, 1).expand(2, 12, 3, 3) * 1000
        x = SatClip.preprocess(dn)
        self.assertEqual(x.shape, (2, 13, 3, 3))
        b10 = S2_BANDS.index("B10")
        self.assertEqual(b10, 10)
        torch.testing.assert_close(x[:, b10], torch.zeros(2, 3, 3))
        torch.testing.assert_close(x[0, :, 0, 0], torch.tensor([.1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 0., 1.1, 1.2]))
        # 13 bands: scaled, B10 zeroed, input left untouched.
        full = torch.full((1, 13, 2, 2), 5000.0)
        y = SatClip.preprocess(full)
        self.assertEqual(y[0, b10].abs().sum().item(), 0)
        self.assertEqual(y[0, 0, 0, 0].item(), 0.5)
        self.assertEqual(full[0, b10, 0, 0].item(), 5000.0)
        with self.assertRaises(ValueError):
            SatClip.preprocess(torch.zeros(1, 4, 2, 2))

    def test_loads_microsoft_checkpoint_layout(self):
        torch.manual_seed(0)
        source = SatClip(vision_encoder="resnet18", legendre_polys=10).eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "satclip-resnet18-l10.ckpt")
            _lightning_checkpoint(source, "moco_resnet18", 10, path)
            # A Hub ID resolves to the release's .ckpt file; mock the download.
            with patch("rshf.satclip.model.hf_hub_download", return_value=path) as download:
                model = SatClip.from_pretrained("microsoft/SatCLIP-ResNet18-L10")
            self.assertEqual(download.call_args.args, ("microsoft/SatCLIP-ResNet18-L10", "satclip-resnet18-l10.ckpt"))
            local = rshf.from_pretrained("satclip", path)
        x = SatClip.preprocess(torch.randint(0, 4000, (2, 12, 64, 64)))
        with torch.no_grad():
            for loaded in (model, local):
                self.assertFalse(loaded.training)
                torch.testing.assert_close(loaded.encode_image(x), source.encode_image(x))
                torch.testing.assert_close(loaded.encode_location(LOCS), source.encode_location(LOCS))

    def test_rejects_other_architectures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "other.ckpt")
            _lightning_checkpoint(SatClip(vision_encoder="resnet18"), 4, 40, path)
            with self.assertRaisesRegex(ValueError, "Unsupported SatCLIP checkpoint"):
                SatClip.from_pretrained(path)

    def test_save_pretrained_round_trip(self):
        model = SatClip(vision_encoder="resnet18", legendre_polys=10).eval()
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            loaded = SatClip.from_pretrained(tmp)
        x = torch.rand(1, 13, 32, 32)
        with torch.no_grad():
            torch.testing.assert_close(loaded.encode_image(x), model.encode_image(x))


if __name__ == "__main__":
    unittest.main()
