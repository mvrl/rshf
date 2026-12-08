import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import torch

import rshf
from rshf.prithvi2 import CHECKPOINTS, HLS_MEAN, HLS_STD, PrithviEO2

# A small model with the -TL coordinate encoders, in the official config.json layout.
SMALL = dict(
    img_size=32, num_frames=4, patch_size=[1, 16, 16], in_chans=6, embed_dim=64, depth=2,
    num_heads=4, mlp_ratio=4, coords_encoding=["time", "location"], coords_scale_learn=True,
)
TEMPORAL = [[[2018, 26], [2018, 106], [2018, 201], [2018, 266]],
            [[2020, 1], [2020, 90], [2020, 180], [2020, 365]]]
LOCATION = [[19.4, -99.1], [38.6, -90.2]]


def _official_state(model):
    """State dict as stored in the official .pt files: encoder.*, decoder.*, with pos_embed buffers."""
    state = {f"encoder.{k}": v.clone() for k, v in model.encoder.state_dict().items()}
    state["encoder.pos_embed"] = torch.randn_like(state["encoder.pos_embed"])  # must be ignored
    state["decoder.decoder_pos_embed"] = torch.zeros(1, 17, 32)
    state["decoder.mask_token"] = torch.zeros(1, 1, 32)
    return state


class PrithviEO2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = rshf.from_config("prithvi2", SMALL).eval()
        cls.x = torch.randn(2, 6, 4, 32, 32)

    def test_registry_and_checkpoints(self):
        self.assertIn("prithvi2", rshf.list_architectures())
        self.assertIsInstance(self.model, PrithviEO2)
        self.assertEqual(len(CHECKPOINTS), 6)
        self.assertEqual(CHECKPOINTS["ibm-nasa-geospatial/Prithvi-EO-2.0-600M-TL"], "Prithvi_EO_V2_600M_TL.pt")

    def test_token_shapes(self):
        with torch.no_grad():
            tokens = self.model(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION)
            layers = self.model.forward_features(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION)
        self.assertEqual(tuple(tokens.shape), (2, 1 + 4 * 2 * 2, 64))  # CLS + T * h * w
        self.assertEqual(len(layers), 2)
        torch.testing.assert_close(layers[-1], tokens)
        self.assertEqual(tuple(tokens[:, 1:].mean(dim=1).shape), (2, 64))

    def test_other_timesteps_and_single_image(self):
        with torch.no_grad():
            three = self.model(self.x[:, :, :3], temporal_coords=[t[:3] for t in TEMPORAL])
            one = self.model(self.x[:, :, 0])
        self.assertEqual(tuple(three.shape), (2, 1 + 3 * 4, 64))
        self.assertEqual(tuple(one.shape), (2, 1 + 4, 64))

    def test_coordinates_are_optional_and_used(self):
        with torch.no_grad():
            plain = self.model(self.x)
            dated = self.model(self.x, temporal_coords=TEMPORAL)
            placed = self.model(self.x, location_coords=LOCATION)
            single = self.model(self.x[:1], temporal_coords=TEMPORAL[:1], location_coords=LOCATION[:1])
            both = self.model(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION)
        self.assertFalse(torch.allclose(plain, dated))
        self.assertFalse(torch.allclose(plain, placed))
        torch.testing.assert_close(single, both[:1], atol=1e-5, rtol=1e-4)
        with self.assertRaisesRegex(ValueError, "temporal_coords"):
            self.model(self.x, temporal_coords=TEMPORAL[0])
        with self.assertRaisesRegex(ValueError, "location_coords"):
            self.model(self.x, location_coords=LOCATION[0])

    def test_coordinates_ignored_without_encoders(self):
        model = rshf.from_config("prithvi2", {**SMALL, "coords_encoding": [], "coords_scale_learn": False}).eval()
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with_coords = model(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION)
            without = model(self.x)
        torch.testing.assert_close(with_coords, without)
        self.assertEqual(len(caught), 2)

    def test_normalize(self):
        x = torch.full((1, 6, 2, 4, 4), 1000.0)
        x[0, :, 1, 0, 0] = -9999
        out = self.model.normalize(x)
        expected = (1000.0 - torch.tensor(HLS_MEAN)) / torch.tensor(HLS_STD)
        torch.testing.assert_close(out[0, :, 0, 0, 0], expected)
        torch.testing.assert_close(out[0, :, 1, 0, 0], torch.full((6,), 0.0001))
        self.assertEqual(tuple(self.model.normalize(x[:, :, 0]).shape), (1, 6, 4, 4))

    def test_official_weights_from_hub_and_local_copy(self):
        repo = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"architecture": "prithvi_eo_v2_300_tl", "pretrained_cfg": {
                **SMALL, "decoder_embed_dim": 32, "mask_ratio": 0.75, "bands": ["B02", "B03", "B04", "B05", "B06", "B07"],
                "mean": HLS_MEAN, "std": HLS_STD}}
            (d / "config.json").write_text(json.dumps(cfg))
            with patch("huggingface_hub.hf_hub_download", return_value=d / "config.json") as config_download:
                initialized = rshf.from_config("prithvi2", repo, revision="v1", depth=1)
            config_download.assert_called_once_with(repo_id=repo, filename="config.json", revision="v1")
            self.assertEqual(len(initialized.encoder.blocks), 1)
            self.assertTrue(initialized.has_temporal_encoding)
            torch.save(_official_state(self.model), d / "Prithvi_EO_V2_300M_TL.pt")
            files = {"config.json": d / "config.json", CHECKPOINTS[repo]: d / "Prithvi_EO_V2_300M_TL.pt"}
            with patch("rshf.prithvi2.model.hf_hub_download", side_effect=lambda repo_id, filename, **kw: str(files[filename])) as download:
                hub = rshf.from_pretrained("prithvi2", repo)
            self.assertEqual([c.args for c in download.call_args_list], [(repo, "config.json"), (repo, "Prithvi_EO_V2_300M_TL.pt")])
            local = PrithviEO2.from_pretrained(d)

            export = d / "export"
            hub.save_pretrained(export)
            restored = PrithviEO2.from_pretrained(export)

            with torch.no_grad():
                expected = self.model(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION)
                for model in (hub, local, restored):
                    self.assertFalse(model.training)
                    torch.testing.assert_close(model(self.x, temporal_coords=TEMPORAL, location_coords=LOCATION), expected)

            state = _official_state(self.model)
            del state["encoder.blocks.0.attn.qkv.weight"]
            torch.save(state, d / "Prithvi_EO_V2_300M_TL.pt")
            with self.assertRaisesRegex(RuntimeError, "blocks.0.attn.qkv.weight"):
                PrithviEO2.from_pretrained(d)


if __name__ == "__main__":
    unittest.main()
