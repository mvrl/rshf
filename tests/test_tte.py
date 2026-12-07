import unittest

import torch

import rshf
from rshf.tte import TTE


class TTETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = TTE(n_sites=64, site_embed_dim=32, output_dim=16, hidden_dim=32, n_registers=4).eval()

    def test_embeds_lat_lon(self):
        emb = self.model(torch.tensor([[38.6, -90.2], [-3.1, 60.0]]))
        self.assertEqual(emb.shape, (2, 16))
        self.assertTrue(torch.allclose(emb.norm(dim=-1), torch.ones(2), atol=1e-5))

    def test_encode_matches_forward_without_grad(self):
        x = torch.tensor([[0.0, 0.0]])
        self.assertTrue(torch.allclose(self.model.encode(x), self.model(x)))
        self.assertFalse(self.model.encode(x).requires_grad)

    def test_registered_and_config_round_trip(self):
        self.assertIn("tte", rshf.list_architectures())
        model = rshf.from_config("tte", {"n_sites": 32, "site_embed_dim": 16, "output_dim": 8,
                                         "hidden_dim": 16, "n_registers": 2})
        self.assertEqual(model(torch.zeros(1, 2)).shape, (1, 8))


if __name__ == "__main__":
    unittest.main()
