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
    def test_keeps_projection(self):
        from transformers import CLIPVisionModelWithProjection
        from rshf.sat2cap import Sat2Cap
        self.assertIs(Sat2Cap, CLIPVisionModelWithProjection)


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


if __name__ == "__main__":
    unittest.main()
