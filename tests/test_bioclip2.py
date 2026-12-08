import unittest
from unittest.mock import MagicMock, patch

import torch

import rshf
from rshf.bioclip2 import CHECKPOINTS, BioCLIP2


class _TinyCLIP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def encode_image(self, x):
        return torch.ones(x.shape[0], 768)

    def encode_text(self, tokens):
        return torch.full((tokens.shape[0], 768), 2.0)


class BioCLIP2Tests(unittest.TestCase):
    def setUp(self):
        preprocess = MagicMock(side_effect=lambda image: torch.zeros(3, 224, 224))
        tokenizer = MagicMock(side_effect=lambda texts: torch.zeros(len(texts), 77, dtype=torch.long))
        self.create = patch("open_clip.create_model_and_transforms", return_value=(_TinyCLIP(), None, preprocess)).start()
        self.tok = patch("open_clip.get_tokenizer", return_value=tokenizer).start()
        self.addCleanup(patch.stopall)

    def test_default_checkpoint(self):
        BioCLIP2()
        self.create.assert_called_once_with("hf-hub:imageomics/bioclip-2")
        self.tok.assert_called_once_with("hf-hub:imageomics/bioclip-2")

    def test_every_checkpoint_name(self):
        self.assertEqual(len(CHECKPOINTS), 2)
        for name in CHECKPOINTS:
            BioCLIP2.from_pretrained(name)
            self.create.assert_called_with(f"hf-hub:{name}")
        BioCLIP2.from_pretrained("hf-hub:imageomics/bioclip-2")
        self.create.assert_called_with("hf-hub:imageomics/bioclip-2")

    def test_registered_architecture(self):
        self.assertIn("bioclip2", rshf.list_architectures())
        rshf.from_pretrained("bioclip2", "imageomics/bioclip-2.5-vith14")
        self.create.assert_called_with("hf-hub:imageomics/bioclip-2.5-vith14")

    def test_download_options(self):
        name = CHECKPOINTS[0]
        with self.assertRaisesRegex(TypeError, "local_files_only.*revision"):
            rshf.from_pretrained("bioclip2", name, revision="v1", local_files_only=True)
        self.create.assert_not_called()
        rshf.from_pretrained("bioclip2", name, cache_dir="cache")
        self.create.assert_called_once_with(f"hf-hub:{name}", cache_dir="cache")
        self.tok.assert_called_once_with(f"hf-hub:{name}", cache_dir="cache")

    def test_encode_helpers(self):
        model = BioCLIP2()
        self.assertEqual(tuple(model.encode_image(object()).shape), (1, 768))
        self.assertEqual(tuple(model.encode_image([object(), object()]).shape), (2, 768))
        self.assertEqual(tuple(model.encode_text("a moth").shape), (1, 768))
        self.assertEqual(tuple(model.encode_text(["a", "b", "c"]).shape), (3, 768))


if __name__ == "__main__":
    unittest.main()
