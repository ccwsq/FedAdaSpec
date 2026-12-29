# -*- coding: utf-8 -*-
import math
import unittest
import torch
import torch.nn as nn
from mt_fedspa.models import MatrixModuleAdapter
from mt_fedspa.aggregation import (
    MTFedSPAConfig, aggregate_fedavg, aggregate_fedspa_baseline, aggregate_mt_fedspa,
    choose_svd_rank, make_client_payload, spectral_features_from_s,
)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.norm = nn.GroupNorm(2, 4)
        self.fc = nn.Linear(4, 10)
    def forward(self, x):
        x = torch.relu(self.norm(self.conv(x)))
        x = x.mean(dim=(2, 3))
        return self.fc(x)


class TestAggregation(unittest.TestCase):
    def test_spectral_features_and_rank(self):
        s = torch.tensor([5.0, 3.0, 1.0, 0.5])
        f = spectral_features_from_s(s)
        self.assertEqual(len(f), 5)
        self.assertGreater(f[0], 0.0)
        r = choose_svd_rank(s, energy=0.9)
        self.assertGreaterEqual(r, 1)
        self.assertLessEqual(r, 4)

    def test_mt_fedspa_end_to_end_cpu(self):
        torch.manual_seed(0)
        model = TinyModel()
        adapter = MatrixModuleAdapter(model, exclude_names=("fc",))
        cfg = MTFedSPAConfig(n_clusters=2, svd_energy=0.95, tucker_energy=0.9, tucker_max_rank=4)
        payloads = []
        for k in range(4):
            m = TinyModel()
            m.load_state_dict(model.state_dict())
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(0.01 * (k + 1) * torch.randn_like(p))
            ad = MatrixModuleAdapter(m, exclude_names=("fc",))
            payloads.append(make_client_payload(m, ad, n_samples=100 + 10 * k, cfg=cfg, noise_multiplier=0.001 * (k + 1)))
        diag = aggregate_mt_fedspa(model, adapter, payloads, cfg, torch.device("cpu"))
        w = diag["w_g"]
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertEqual(sum(diag["cluster_sizes"]), 4)
        self.assertEqual(len(diag["cluster_assign"]), 4)
        self.assertTrue(all(math.isfinite(x) for x in w))
        # Baseline should also run and produce valid weights.
        m2 = TinyModel()
        ad2 = MatrixModuleAdapter(m2, exclude_names=("fc",))
        d2 = aggregate_fedavg(m2, ad2, payloads, cfg, torch.device("cpu"))
        self.assertAlmostEqual(sum(d2["client_effective_weights"]), 1.0, places=6)
        m3 = TinyModel()
        ad3 = MatrixModuleAdapter(m3, exclude_names=("fc",))
        d3 = aggregate_fedspa_baseline(m3, ad3, payloads, cfg, torch.device("cpu"))
        self.assertAlmostEqual(sum(d3["w_g"]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
