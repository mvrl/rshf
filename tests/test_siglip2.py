import unittest
from unittest.mock import MagicMock, patch

import torch

import rshf
from rshf.siglip2 import CHECKPOINTS, SigLIP2

DEFAULT = "google/siglip2-base-patch16-224"


class SigLIP2LoadingTests(unittest.TestCase):
    def setUp(self):
        model = MagicMock()
        model.get_image_features.return_value = torch.zeros(1, 768)
        model.get_text_features.return_value = MagicMock(pooler_output=torch.ones(1, 768))  # transformers 5 style
        self.model_patch = patch("rshf.siglip2.model.AutoModel.from_pretrained", return_value=model)
        self.proc_patch = patch("rshf.siglip2.model.AutoProcessor.from_pretrained", return_value=MagicMock())
        self.auto_model = self.model_patch.start()
        self.auto_proc = self.proc_patch.start()
        self.addCleanup(self.model_patch.stop)
        self.addCleanup(self.proc_patch.stop)

    def test_default_checkpoint(self):
        SigLIP2()
        self.auto_model.assert_called_once_with(DEFAULT)
        self.auto_proc.assert_called_once_with(DEFAULT)

    def test_every_checkpoint_name(self):
        self.assertEqual(len(CHECKPOINTS), 17)
        for name in CHECKPOINTS:
            self.assertEqual(SigLIP2.from_pretrained(name).config.model_name, name)

    def test_registered_architecture(self):
        self.assertIn("siglip2", rshf.list_architectures())
        rshf.from_pretrained("siglip2", "google/siglip2-so400m-patch14-384")
        self.auto_model.assert_called_with("google/siglip2-so400m-patch14-384")

    def test_processor_and_weights_use_the_same_download_options(self):
        options = dict(revision="v1", cache_dir="cache", local_files_only=True)
        rshf.from_pretrained("siglip2", DEFAULT, **options)
        self.auto_model.assert_called_once_with(DEFAULT, **options)
        self.auto_proc.assert_called_once_with(DEFAULT, **options)

    def test_features_from_tensor_or_output_object(self):
        model = SigLIP2()
        self.assertEqual(model.encode_image([object()]).shape, (1, 768))
        self.assertTrue(torch.equal(model.encode_text(["x"]), torch.ones(1, 768)))
        _, kwargs = model.processor.call_args
        self.assertEqual((kwargs["padding"], kwargs["max_length"]), ("max_length", 64))


if __name__ == "__main__":
    unittest.main()
