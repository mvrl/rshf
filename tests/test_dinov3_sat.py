import unittest
import warnings
from unittest.mock import patch

import torch.nn as nn

from rshf.dinov3_sat import Dinov3_Sat

META_REPO = "facebook/dinov3-vitl16-pretrain-sat493m"


class Dinov3SatLoadingTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("rshf.dinov3_sat.model.AutoModel.from_pretrained", return_value=nn.Identity())
        self.auto_model = patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_loads_meta_weights(self):
        model = Dinov3_Sat()
        self.auto_model.assert_called_once_with(META_REPO)
        self.assertEqual(model.config.img_mean, [0.430, 0.411, 0.296])

    def test_from_pretrained_without_argument(self):
        Dinov3_Sat.from_pretrained()
        self.auto_model.assert_called_once_with(META_REPO)

    def test_retired_mvrl_repo_redirects_with_warning(self):
        for repo in ("MVRL/dinov3-vitl16-pretrain-sat493m", "MVRL/dinov3_vitl16_sat"):
            self.auto_model.reset_mock()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                Dinov3_Sat.from_pretrained(repo)
            self.auto_model.assert_called_once_with(META_REPO)
            self.assertTrue(any(issubclass(w.category, FutureWarning) for w in caught))

    def test_dict_config_overrides_model_name(self):
        Dinov3_Sat({"model_name": "facebook/other", "img_mean": [0, 0, 0], "img_std": [1, 1, 1]})
        self.auto_model.assert_called_once_with("facebook/other")


if __name__ == "__main__":
    unittest.main()
