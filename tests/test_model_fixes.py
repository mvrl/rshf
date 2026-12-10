import unittest
from unittest.mock import patch

import numpy as np
import torch


class ScaleMAEResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rshf.scalemae import ScaleMAE
        torch.manual_seed(0)
        cls.model = ScaleMAE().eval()
        cls.x = torch.randn(2, 3, 32, 32)

    def run_model(self, *args, **kwargs):
        with torch.no_grad():
            return self.model(self.x, *args, **kwargs)

    def test_input_res_changes_the_output(self):
        self.assertFalse(torch.allclose(self.run_model(input_res=1.0), self.run_model(input_res=10.0)))

    def test_default_matches_ten_metres_and_old_positional_call(self):
        default = self.run_model()
        self.assertTrue(torch.allclose(default, self.run_model(input_res=10.0)))
        self.assertTrue(torch.allclose(default, self.run_model(16)))  # old call: model(x, patch_size)

    def test_per_image_resolution(self):
        out = self.run_model(input_res=torch.tensor([1.0, 10.0]))
        self.assertEqual(out.shape, (2, 1 + 4, 1024))
        self.assertTrue(torch.allclose(out[1], self.run_model(input_res=10.0)[1], atol=1e-5))


class Sat2CapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import CLIPVisionConfig, CLIPVisionModel
        from rshf.sat2cap import Sat2Cap
        config = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, image_size=32, patch_size=8, projection_dim=16)
        torch.manual_seed(0)
        cls.model = Sat2Cap(config).eval()
        cls.old = CLIPVisionModel(config).eval()
        getattr(cls.old, "vision_model", cls.old).load_state_dict(cls.model.vision_model.state_dict())
        cls.x = torch.randn(2, 3, 32, 32)

    def test_projected_embedding(self):
        with torch.no_grad():
            out = self.model(pixel_values=self.x)
        self.assertEqual(out.image_embeds.shape, (2, 16))
        self.assertTrue(torch.allclose(out.image_embeds, self.model.visual_projection(out.pooler_output)))

    def test_old_fields_unchanged(self):
        with torch.no_grad():
            new, old = self.model(pixel_values=self.x), self.old(pixel_values=self.x)
            new_tuple = self.model(pixel_values=self.x, return_dict=False)
        self.assertTrue(torch.allclose(new.pooler_output, old.pooler_output))
        self.assertTrue(torch.allclose(new.last_hidden_state, old.last_hidden_state))
        torch.testing.assert_close(new_tuple, old.to_tuple())

    def test_tuple_config_and_explicit_override(self):
        with patch.object(self.model.config, "return_dict", False), torch.no_grad():
            tokens, pooled = self.model(pixel_values=self.x)
            structured = self.model(pixel_values=self.x, return_dict=True)
            with_states = self.model(pixel_values=self.x, output_hidden_states=True)
        torch.testing.assert_close(tokens, structured.last_hidden_state)
        torch.testing.assert_close(pooled, structured.pooler_output)
        self.assertEqual(structured.image_embeds.shape, (2, 16))
        self.assertEqual(len(with_states), 3)

    def test_old_attribute_names(self):
        self.assertIs(self.model.encoder, self.model.vision_model.encoder)
        self.assertIs(self.model.embeddings, self.model.vision_model.embeddings)


class FakeProcessor:
    calls = []

    @classmethod
    def from_pretrained(cls, name):
        cls.calls.append(("from_pretrained", name))
        return cls()

    def __call__(self, text=None, audio=None, **kwargs):
        FakeProcessor.calls.append(("call", audio, kwargs))
        return {"input_features": audio}


class TaxaBindAudioTests(unittest.TestCase):
    CONFIG = {"audio_processor": "laion/clap-htsat-unfused", "audio_sample_rate": 48000,
              "audio_max_length_s": 10, "audio_padding": "repeatpad", "audio_truncation": "fusion"}

    def setUp(self):
        FakeProcessor.calls = []
        patcher = patch("rshf.taxabind.model.ClapProcessor", FakeProcessor)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_hub_config_key_and_mono_resampling(self):
        from rshf.taxabind import TaxaBind
        stereo = np.random.randn(2, 16000).astype(np.float32)  # 1 s at 16 kHz
        TaxaBind(dict(self.CONFIG)).process_audio(stereo, 16000)
        self.assertEqual(FakeProcessor.calls[0], ("from_pretrained", "laion/clap-htsat-unfused"))
        _, audio, kwargs = FakeProcessor.calls[1]
        self.assertEqual(audio.shape, (48000,))
        self.assertEqual(kwargs["sampling_rate"], 48000)

    def test_old_config_key_still_works(self):
        from rshf.taxabind import TaxaBind
        config = dict(self.CONFIG)
        config["get_audio_processor"] = config.pop("audio_processor")
        TaxaBind(config).process_audio(torch.zeros(48000), 48000)
        self.assertEqual(FakeProcessor.calls[0], ("from_pretrained", "laion/clap-htsat-unfused"))


class GeoCLIPConfigSaveTests(unittest.TestCase):
    def test_config_object_round_trip(self):
        import json
        import tempfile

        from rshf.geoclip import GeoCLIP, GeoCLIPConfig

        locs = torch.tensor([[38.6, -90.2], [-33.9, 151.2]])
        for config in (GeoCLIPConfig(sigma=[1, 16], encoded_size=32, dim=64),
                       {"sigma": [1, 16], "input_size": 2, "encoded_size": 32, "dim": 64}):
            with self.subTest(config=type(config).__name__):
                model = GeoCLIP(config).eval()
                with tempfile.TemporaryDirectory() as folder:
                    model.save_pretrained(folder)
                    with open(f"{folder}/config.json") as f:
                        saved = json.load(f)
                    loaded = GeoCLIP.from_pretrained(folder)
                self.assertEqual((saved["sigma"], saved["encoded_size"], saved["dim"]), ([1, 16], 32, 64))
                with torch.no_grad():
                    self.assertTrue(torch.equal(loaded(locs), model(locs)))


if __name__ == "__main__":
    unittest.main()
