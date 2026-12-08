import unittest
from unittest.mock import patch

import torch.nn as nn

import rshf
from rshf.dinov3 import CHECKPOINTS, DINOv3

DEFAULT = "facebook/dinov3-vitl16-pretrain-lvd1689m"


class DINOv3LoadingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("rshf.dinov3.model.AutoModel.from_pretrained", return_value=nn.Identity())
        self.auto_model = patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_is_vitl16(self):
        DINOv3()
        self.auto_model.assert_called_once_with(DEFAULT)

    def test_every_checkpoint_loads_from_meta(self):
        self.assertEqual(len(CHECKPOINTS), 10)
        for name in CHECKPOINTS:
            self.auto_model.reset_mock()
            model = DINOv3.from_pretrained(name)
            self.auto_model.assert_called_once_with(name)
            self.assertEqual(model.config.model_name, name)

    def test_registered_architecture(self):
        self.assertIn("dinov3", rshf.list_architectures())
        rshf.from_pretrained("dinov3", "facebook/dinov3-vits16-pretrain-lvd1689m")
        self.auto_model.assert_called_once_with("facebook/dinov3-vits16-pretrain-lvd1689m")

    def test_gated_error_explains_how_to_get_access(self):
        self.auto_model.side_effect = OSError("You are trying to access a gated repo.")
        with self.assertRaisesRegex(OSError, "Request access at https://huggingface.co/" + DEFAULT):
            DINOv3()

    def test_download_options_are_forwarded_and_excluded_from_config(self):
        options = dict(revision="v1", local_files_only=True, token="test-token")
        model = rshf.from_pretrained("dinov3", DEFAULT, **options)
        self.auto_model.assert_called_once_with(DEFAULT, **options)
        self.assertNotIn("test-token", repr(model._hub_mixin_config))


if __name__ == "__main__":
    unittest.main()
