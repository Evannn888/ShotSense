import unittest
import numpy as np
import torch
from model import ActionModel, choose_actions, training_stats, ridge_predict


class ModelContract(unittest.TestCase):
    def test_train_only_stats_and_constant_columns(self):
        x = np.zeros((3, 51), np.float32); x[:, 0] = [1, 2, 3]
        mean, scale = training_stats(x)
        self.assertEqual(float(mean[0]), 2.)
        self.assertTrue(np.all(scale[1:] == 1))

    def test_identity_and_margin(self):
        legal = np.ones((3, 9), bool)
        delta = np.zeros((3, 8)); delta[1, 3] = -.004; delta[2, 3] = -.006
        self.assertEqual(choose_actions(delta, legal).tolist(), [0, 0, 4])

    def test_illegal_best_is_never_selected(self):
        delta = np.array([[-.8, -.04, 0, 0, 0, 0, 0, 0]])
        legal = np.ones((1, 9), bool); legal[0, 1] = False
        self.assertEqual(choose_actions(delta, legal).tolist(), [2])

    def test_missing_identity_or_nonfinite_rejected(self):
        for delta, legal in [(np.full((1, 8), np.nan), np.ones((1, 9), bool)),
                             (np.zeros((1, 8)), np.zeros((1, 9), bool))]:
            with self.assertRaises(ValueError): choose_actions(delta, legal)

    def test_initial_model_matches_constant_and_roundtrip(self):
        torch.manual_seed(42)
        mean, scale = np.zeros(51), np.ones(51)
        model = ActionModel(mean, scale, np.arange(8) / 100.)
        x = torch.rand(5, 51)
        y = model(x)
        self.assertTrue(torch.allclose(y, torch.tensor(np.arange(8)/100., dtype=torch.float32).expand(5, -1)))
        other = ActionModel(mean, scale, np.zeros(8)); other.load_state_dict(model.state_dict())
        self.assertTrue(torch.equal(other(x), y))

    def test_finite_gradients_and_feature_clamp(self):
        model = ActionModel(np.zeros(51), np.ones(51), np.zeros(8))
        x = torch.full((2, 51), 1e9)
        loss = model(x).square().sum() + (model(x)-1).square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
        self.assertTrue(torch.equal(model(x), model(torch.full_like(x, 5.))))

    def test_ridge_constant_fit_and_shape(self):
        x = np.zeros((8, 51)); y = np.tile(np.arange(8)/100., (8, 1))
        mean, scale = training_stats(x)
        prediction, weights = ridge_predict(x, y, x[:2], mean, scale)
        self.assertEqual(weights.shape, (52, 8))
        self.assertTrue(np.allclose(prediction, y[:2]))


if __name__ == '__main__': unittest.main()
