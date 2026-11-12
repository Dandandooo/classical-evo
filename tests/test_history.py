import unittest

import torch

from egg.es import HistoryMomentum, SGDUpdate


def total_movement(normalize, window=4, generations=12):
    torch.manual_seed(0)
    layer = torch.nn.Linear(6, 5, bias=False)
    plain = torch.nn.Linear(6, 5, bias=False)
    plain.load_state_dict(layer.state_dict())
    start = layer.weight.detach().clone()
    momentum, sgd = HistoryMomentum(SGDUpdate(1e-2, 1), 0.9, window, normalize), SGDUpdate(1e-2, 1)
    A, B, f = torch.randn(8, 5, 1), torch.randn(8, 6, 1), torch.randn(8)
    for _ in range(generations):  # the same generation every time, so its copies add up coherently
        momentum({layer: (A, B)}, f)
        sgd({plain: (A, B)}, f)
    return ((layer.weight - start).norm() / (plain.weight - start).norm()).item()


class HistoryMomentumTest(unittest.TestCase):
    def test_normalized_moves_as_far_as_plain_sgd(self):
        self.assertAlmostEqual(total_movement(True), 1, delta=0.15)  # short only by the warm-up of the window

    def test_unnormalized_multiplies_the_learning_rate(self):
        self.assertAlmostEqual(total_movement(False), 3.439, delta=0.5)


if __name__ == "__main__":
    unittest.main()
