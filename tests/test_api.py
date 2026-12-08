import io
import json
import ssl
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import rshf
from rshf.presto import Presto
from rshf.registry import BIOCLIP2_CHECKPOINTS, DINOV3_CHECKPOINTS, PRITHVI2_CHECKPOINTS, SIGLIP2_CHECKPOINTS, _model_class
from rshf.satmae import SatMAE, SatMAEConfig
from rshf.sinr import SINR


class DiscoveryTests(unittest.TestCase):
    def test_offline_discovery_in_fresh_interpreter(self):
        subprocess.run(
            [sys.executable, "-c", """
import ssl, sys
factory = ssl._create_default_https_context
import rshf
assert "satmae" in rshf.list_architectures()
assert all(name not in sys.modules for name in ("torch", "transformers", "huggingface_hub"))
assert ssl._create_default_https_context is factory
"""],
            check=True,
        )

    def test_all_registered_architectures_resolve(self):
        context_factory = ssl._create_default_https_context
        names = rshf.list_architectures()
        self.assertEqual(names, sorted(set(names)))
        for name in names:
            with self.subTest(name=name):
                self.assertIsInstance(_model_class(name), type)
        self.assertIs(ssl._create_default_https_context, context_factory)
        self.assertIs(_model_class("SatMAE"), SatMAE)
        self.assertIsNot(_model_class("satmae_pre_ms"), _model_class("satmae_fine_ms"))

    def test_unknown_architecture_names_choices(self):
        with self.assertRaisesRegex(ValueError, "Unknown architecture.*satmae"):
            rshf.from_pretrained("missing", "unused")

    @patch("huggingface_hub.get_collection")
    def test_collection_filter_and_legacy_print(self, get_collection):
        get_collection.return_value.items = [
            SimpleNamespace(item_id="MVRL/SatMAE", item_type="model"),
            SimpleNamespace(item_id="MVRL/satmae-images", item_type="dataset"),
            SimpleNamespace(item_id="MVRL/presto", item_type="model"),
        ]
        self.assertEqual(
            rshf.list_pretrained(),
            ["MVRL/SatMAE", "MVRL/presto", "dshatwell23/gtloc", *PRITHVI2_CHECKPOINTS,
             *DINOV3_CHECKPOINTS, *SIGLIP2_CHECKPOINTS, *BIOCLIP2_CHECKPOINTS, "MVRL/sat2sound"],
        )
        for query, count in (("dinov3", 10), ("siglip2", 17), ("bioclip-2", 2), ("sat2sound", 1)):
            with self.subTest(query=query):
                self.assertEqual(len(rshf.list_pretrained(query)), count)
        self.assertEqual(rshf.list_pretrained("prithvi-eo-2.0-300m-tl"), ["ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL"])
        self.assertEqual(rshf.list_pretrained("GTLOC"), ["dshatwell23/gtloc"])
        self.assertEqual(rshf.list_pretrained("sAtMaE"), ["MVRL/SatMAE"])
        self.assertEqual(rshf.list_pretrained("missing"), [])
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertIsNone(rshf.list_models("satmae"))
        self.assertEqual(output.getvalue(), "Available satmae pretrained models:\n\nMVRL/SatMAE\n")


class LoadingTests(unittest.TestCase):
    def test_local_pretrained_round_trip_preserves_embeddings(self):
        fields = {"num_inputs": 4, "num_filts": 8, "depth": 1, "num_classes": 0}
        model = rshf.from_config("SINR", fields).eval()
        with tempfile.TemporaryDirectory() as tmp:
            model.save_pretrained(tmp)
            restored = rshf.from_pretrained("sinr", Path(tmp), local_files_only=True).eval()
            self.assertIsInstance(restored, SINR)
            locations = torch.randn(3, 4)
            with torch.inference_mode():
                torch.testing.assert_close(restored(locations), model(locations))
            smaller = rshf.from_config(SINR, Path(tmp), num_filts=4)
            self.assertEqual(smaller(locations).shape, (3, 4))

    def test_satmae_config_transform_and_encoder(self):
        config = SatMAEConfig(
            img_size=32, patch_size=8, embed_dim=32, num_heads=4, depth=1,
            decoder_embed_dim=16, decoder_num_heads=2, decoder_depth=1,
        )
        # Exercise the documented Hub config shape and the class-based signature.
        fields = config.to_dict()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(fields))
            with patch("huggingface_hub.hf_hub_download", return_value=str(path)) as download:
                model = rshf.from_config(model_class=SatMAE, repo_id="owner/model", revision="v1")
            download.assert_called_once_with(repo_id="owner/model", filename="config.json", revision="v1")
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        with torch.inference_mode():
            batch = model.transform(image, 32).unsqueeze(0)
            tokens, _, _ = model.eval().forward_encoder(batch, mask_ratio=0)
        self.assertEqual(tokens.shape, (1, 17, 32))

    def test_keyword_constructors_and_overrides(self):
        class Model:
            def __init__(self, width, config=None):
                self.width = width

        fields = {"width": 16, "_metadata": "ignore"}
        self.assertEqual(rshf.from_config(Model, fields, width=8).width, 8)
        self.assertEqual(fields["width"], 16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(fields))
            self.assertEqual(rshf.from_config(Model, path).width, 16)

    def test_transformers_config_class(self):
        fields = {
            "vocab_size": 16, "hidden_size": 8, "intermediate_size": 16,
            "num_attention_heads": 2, "num_hidden_layers": 1, "bos_token_id": 1, "eos_token_id": 2,
        }
        model = rshf.from_config("clip_text", fields).eval()
        with torch.inference_mode():
            output = model(input_ids=torch.tensor([[1, 2]]))
        self.assertEqual(output.last_hidden_state.shape, (1, 2, 8))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({"model_type": "clip", "text_config": fields}))
            from_clip = rshf.from_config("clip_text", path, num_hidden_layers=2)
        self.assertEqual(from_clip.config.hidden_size, 8)
        self.assertEqual(from_clip.config.num_hidden_layers, 2)

    def test_presto_encoder_and_decoder(self):
        fields = dict(encoder_depth=1, decoder_depth=1, encoder_embedding_size=32, decoder_embedding_size=32)
        model = Presto.construct(**fields).eval()
        self.assertEqual(model.config.encoder_embedding_size, Presto.from_config(fields).config.encoder_embedding_size)
        x = torch.zeros(2, 3, 17)
        land_cover = torch.zeros(2, 3, dtype=torch.long)
        latlons = torch.zeros(2, 2)
        with torch.inference_mode():
            features = model.encoder(x, land_cover, latlons, month=11)
            for months in (torch.tensor([11, 11]), torch.tensor([[11, 0, 1], [11, 0, 1]])):
                torch.testing.assert_close(model.encoder(x, land_cover, latlons, month=months), features)
            observations, classes = model(x, land_cover, latlons, month=11)
        self.assertEqual(features.shape, (2, 32))
        self.assertEqual(observations.shape, x.shape)
        self.assertEqual(classes.shape, (2, 3, 9))
        self.assertTrue(torch.isfinite(observations).all())

    def test_hub_errors_keep_their_identity(self):
        error = PermissionError(13, "denied")
        with patch("huggingface_hub.hf_hub_download", side_effect=error):
            with self.assertRaises(PermissionError) as raised:
                rshf.from_config(SatMAE, "owner/private")
        self.assertIs(raised.exception, error)

    def test_config_only_architectures(self):
        for name in ("range", "taxabind"):
            with self.subTest(name=name), self.assertRaisesRegex(NotImplementedError, "config"):
                rshf.from_pretrained(name, "unused")
