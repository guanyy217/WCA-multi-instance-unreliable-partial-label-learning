"""CPU tests with small artificial training sets. No study data are needed."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

import wca


class TestSelection(unittest.TestCase):
    def test_grid(self):
        grid = wca.paper_grid()
        names = [item.name for item in grid]
        self.assertEqual(len(grid), 380)
        self.assertEqual(len(set(names)), 380)
        self.assertEqual(names[0], "graph_k2_T0.25_D1")
        self.assertEqual(names[359], "graph_k64_T3_D6")
        self.assertEqual(names[360], "encoder_T1_E20_LR0.001")
        self.assertEqual(names[363], "encoder_T1_E80_LR0.001")
        self.assertEqual(names[379], "encoder_T1_E80_LR0.003")
        for family in ("MNIST", "FMNIST", "Birdsong", "SIVAL", "CRC"):
            old = wca.paper_grid(family)
            self.assertEqual(len(old), 13)
            self.assertEqual(old[-1].name, "encoder_T1_E80")
            self.assertEqual(len(wca.paper_grid(family, True)), 15)

    def test_scores_use_only_equal_width_peers_in_the_same_fold(self):
        rng = np.random.default_rng(101)
        n = 40
        settings = wca.paper_grid()
        y = np.eye(4, dtype=int)[rng.integers(4, size=n)]
        folds = np.array_split(np.random.default_rng(0).permutation(n), 4)
        for group in folds:
            y[group[0]] = 1  # Unique width, so the centered contribution is zero.
            y[group[1:4]] = [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1]]
        pred = rng.integers(4, size=(len(settings), n))
        hits = y[np.arange(n), pred]
        centered = np.zeros_like(pred, dtype=float)
        for group in folds:
            for i in group:
                rest = [j for j in group if i != j and y[i].sum() == y[j].sum()]
                if rest:
                    centered[:, i] = hits[:, i] - y[rest][:, pred[:, i]].mean(axis=0)
        choices = wca.select_oof(pred, y, settings)
        self.assertEqual(list(choices), ["coverage", "centered", "path", "full"])
        for rule in choices:
            score = hits if rule in ("coverage", "path") else centered
            actual = choices[rule]
            np.testing.assert_allclose(actual["training_mean_utility"],
                                       score.mean(axis=1), rtol=0, atol=1e-14)
            if rule in ("coverage", "centered"):
                self.assertEqual(actual["leader"], actual["selected"])

    def test_priority_on_ties(self):
        settings = [wca.EncoderSetting(), wca.GraphSetting(2, 1.0, 6),
                    wca.GraphSetting(3, 1.0, 1), wca.GraphSetting(4, 1.0, 1)]
        y = np.eye(2, dtype=int)[np.arange(20) % 2]
        pred = np.zeros((4, 20), dtype=int)
        got = wca.select_oof(pred, y, settings)
        for rule in ("coverage", "centered"):
            self.assertEqual(got[rule]["selected"], settings[0].name)
        for rule in ("path", "full"):
            self.assertEqual(got[rule]["selected"], settings[2].name)

    def test_bad_inputs(self):
        g = [wca.GraphSetting(2, 1., 2)]
        y = np.ones((8, 3), dtype=int)
        p = np.zeros((1, len(y)), dtype=int)
        for bad in (p - 1, p + 3, p.astype(float), p[:, :4]):
            with self.assertRaises(ValueError):
                wca.select_oof(bad, y, g)
        with self.assertRaises(ValueError):
            wca.select_oof(p, y * 0, g)
        with self.assertRaises(ValueError):
            wca.select_oof(p, y, g + g)
        with self.assertRaisesRegex(ValueError, "too small"):
            wca.fit_predict_all([None] * 8, y, [None], g, normalize=False, device="cpu")

    def test_epochs_share_a_trajectory(self):
        calls = []

        def train(*args, base_lr):
            epochs = args[-1]
            calls.append((base_lr, epochs))
            return {e: torch.eye(2)[[e // 20 % 2, 0]] for e in epochs}, {}

        with patch.object(wca, "fit_encoder", train):
            out = wca.predict_configs((None,) * 4, None, None, wca.paper_grid()[360:])
        self.assertEqual(tuple(out.shape), (20, 2))
        self.assertEqual(out[:, 0].tolist(), [1, 0, 1, 0] * 5)
        self.assertEqual([lr for lr, _ in calls], [.001, .0003, .00055, .0017, .003])
        self.assertTrue(all(e == (20, 40, 60, 80) for _, e in calls))

    def test_graph_end_to_end(self):
        rng = np.random.default_rng(8)
        bags = [rng.normal(size=(2 + j % 3, 5)) for j in range(24)]
        y = np.eye(3, dtype=int)[np.arange(21) % 3]
        settings = [wca.GraphSetting(2, 1.0, 1), wca.GraphSetting(2, 1.0, 2)]
        args = bags[:21], y, bags[21:], settings
        opts = dict(normalize=True, device="cpu")
        with patch.object(wca, "predict_configs", wraps=wca.predict_configs) as predict:
            out = wca.fit_predict_all(*args, **opts)
            self.assertEqual(predict.call_count, 5)
            kept = {record["selected"] for _, record in out.values()}
            self.assertEqual(len(kept), len(predict.call_args.args[-1]))
        labels, details = wca.fit_predict(*args, **opts)
        np.testing.assert_array_equal(labels, out["full"][0])
        self.assertEqual(details, out["full"][1])
        self.assertEqual(len(labels), 3)


if __name__ == "__main__":
    unittest.main()
