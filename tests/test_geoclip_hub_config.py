import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

import rshf
from rshf.geoclip import GeoCLIP

LOCS = torch.tensor([[38.6, -90.2], [-33.9, 151.2]])


class GeoCLIPAuthorConfigTests(unittest.TestCase):
    """The authors' Hub release VicenteVivanco/geoclip-location-encoder has rshf's weight names but a
    config.json with only `sigma` and `embedding_dim`."""

    def test_loads_author_location_encoder_layout(self):
        torch.manual_seed(0)
        reference = GeoCLIP({"sigma": [1, 16, 256], "input_size": 2, "encoded_size": 256, "dim": 512}).eval()
        with tempfile.TemporaryDirectory() as folder:
            save_file({k: v.contiguous() for k, v in reference.state_dict().items()},
                      str(Path(folder) / "model.safetensors"))
            config = {"format_version": 1, "embedding_dim": 512, "sigma": [1, 16, 256],
                      "coordinate_order": ["latitude", "longitude"], "coordinate_units": "degrees",
                      "normalized_output": False, "model_type": "geoclip-location-encoder"}
            (Path(folder) / "config.json").write_text(json.dumps(config))
            loaded = GeoCLIP.from_pretrained(folder)
            via_registry = rshf.from_pretrained("geoclip", folder)
        self.assertEqual((loaded.config.input_size, loaded.config.encoded_size, loaded.config.dim), (2, 256, 512))
        with torch.no_grad():
            self.assertTrue(torch.equal(loaded(LOCS), reference(LOCS)))
            self.assertTrue(torch.equal(via_registry(LOCS), reference(LOCS)))

    def test_explicit_sizes_are_kept(self):
        model = GeoCLIP({"sigma": [1], "input_size": 2, "encoded_size": 32, "dim": 64})
        self.assertEqual((model.config.encoded_size, model.config.dim), (32, 64))
        self.assertEqual(model(LOCS).shape, (2, 64))


if __name__ == "__main__":
    unittest.main()
