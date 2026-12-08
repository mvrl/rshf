import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import rshf
from rshf.sat2sound import CHECKPOINTS, Sat2Sound

HPARAMS = dict(sat_type="bingmap", metadata_type="latlong_month_time_asource_tsource",
               fc_dim=1024, codebook_size=64, codebook_dim=1024)


class _FakeTokenizer:
    def __call__(self, texts, **kwargs):
        lengths = [len(t.split()) for t in texts]
        T = max(lengths)
        mask = torch.tensor([[1] * n + [0] * (T - n) for n in lengths])
        return _Batch(input_ids=torch.ones_like(mask), attention_mask=mask)


class _Batch(dict):
    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})


class _FakeT5(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        g = torch.Generator().manual_seed(0)
        return (torch.randn(*input_ids.shape, 1024, generator=g),)


class Sat2SoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = Sat2Sound(**HPARAMS).eval()

    def test_registered_architecture(self):
        self.assertIn("sat2sound", rshf.list_architectures())
        self.assertEqual(len(CHECKPOINTS), 6)

    def test_image_embedding_shape_and_norm(self):
        images = [Image.fromarray(np.full((300, 300, 3), v, dtype=np.uint8)) for v in (0, 128)]
        x = self.model.preprocess(images)
        self.assertEqual(tuple(x.shape), (2, 3, 224, 224))
        with torch.no_grad():
            emb = self.model.encode_image(x, latlon=[[38.6, -90.2], [0.0, 0.0]], month=[5, 6], hour=[13, 2])
        self.assertEqual(tuple(emb.shape), (2, 1024))
        torch.testing.assert_close(emb.norm(dim=-1), torch.ones(2))

    def test_batched_images_match_single_images(self):
        # Upstream drops metadata at random when the batch has more than one image; rshf must not.
        x = torch.randn(3, 3, 224, 224)
        meta = dict(latlon=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], month=[1, 2, 3], hour=[4, 5, 6])
        with torch.no_grad():
            batch = self.model.encode_image(x, **meta)
            for i in range(3):
                one = self.model.encode_image(x[i:i + 1], latlon=[meta["latlon"][i]], month=[meta["month"][i]], hour=[meta["hour"][i]])
                torch.testing.assert_close(batch[i:i + 1], one, atol=1e-5, rtol=1e-4)

    def test_missing_metadata_is_masked(self):
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            no_meta = self.model.encode_image(x)
            with_meta = self.model.encode_image(x, latlon=[[38.6, -90.2]], month=[5], hour=[13])
        self.assertEqual(tuple(no_meta.shape), (1, 1024))
        self.assertFalse(torch.allclose(no_meta, with_meta))

    def test_audio_embedding_resamples_and_pads(self):
        with torch.no_grad():
            short = self.model.encode_audio(torch.randn(16000 * 3), sample_rate=16000)
            batch = self.model.encode_audio(torch.randn(2, 32000 * 12), sample_rate=32000)
        self.assertEqual(tuple(short.shape), (1, 1024))
        self.assertEqual(tuple(batch.shape), (2, 1024))
        torch.testing.assert_close(batch.norm(dim=-1), torch.ones(2))

    def test_text_embedding_ignores_padding(self):
        self.model._text = (_FakeTokenizer(), _FakeT5())
        try:
            with torch.no_grad():
                emb = self.model.encode_text(["birds", "waves on a beach"])
                alone = self.model.encode_text("birds")
        finally:
            self.model._text = None
        self.assertEqual(tuple(emb.shape), (2, 1024))
        torch.testing.assert_close(emb.norm(dim=-1), torch.ones(2))
        torch.testing.assert_close(emb[:1], alone)

    def test_load_lightning_checkpoint(self):
        state = {k: v.clone() for k, v in self.model.state_dict().items()}
        state["logit_scale_at"] = torch.ones([])  # training-only tensors are skipped
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bingmap_withmeta.ckpt")
            torch.save({"state_dict": state, "hyper_parameters": HPARAMS}, path)
            with patch("rshf.sat2sound.model.torch.load", wraps=torch.load) as load:
                loaded = Sat2Sound.from_pretrained(path)
            load.assert_called_once_with(path, map_location="cpu", weights_only=True)
            options = dict(revision="v1", cache_dir=d, local_files_only=True)
            with patch("rshf.sat2sound.model.hf_hub_download", return_value=path) as download:
                via_registry = rshf.from_pretrained("sat2sound", "MVRL/sat2sound", variant="bingmap_withmeta", **options)
            download.assert_called_once_with("MVRL/sat2sound", "sat2sound/bingmap_withmeta.ckpt", **options)
            with (
                patch("transformers.AutoTokenizer.from_pretrained", return_value=_FakeTokenizer()) as tokenizer,
                patch("transformers.T5EncoderModel.from_pretrained", return_value=_FakeT5()) as encoder,
            ):
                via_registry.encode_text("birds")
            for loader in (tokenizer, encoder):
                loader.assert_called_once_with("google/flan-t5-large", cache_dir=d, local_files_only=True)
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            torch.testing.assert_close(loaded.encode_image(x), self.model.encode_image(x))
            torch.testing.assert_close(via_registry.encode_image(x), self.model.encode_image(x))

    def test_incomplete_checkpoint_raises(self):
        state = {k: v for k, v in self.model.state_dict().items() if not k.startswith("fdt.")}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "broken.ckpt")
            torch.save({"state_dict": state, "hyper_parameters": HPARAMS}, path)
            with self.assertRaises(RuntimeError):
                Sat2Sound.from_pretrained(path)

    def test_unknown_checkpoint_name(self):
        with self.assertRaises(ValueError):
            Sat2Sound.from_pretrained("MVRL/sat2sound", variant="nope")


if __name__ == "__main__":
    unittest.main()
