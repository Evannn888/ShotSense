import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import train_model as training
from model import ActionModel


class TrainingContract(unittest.TestCase):
    def test_exact_membership_order_and_split_mismatch_rejected(self):
        rows = [{'source_id': 'a', 'group': 'g1', 'split': 'train'}, {'source_id': 'b', 'group': 'g2', 'split': 'val'}]
        data = {'ids': np.array(['a', 'b']), 'groups': np.array(['g1', 'g2']), 'splits': np.array(['train', 'val'])}
        training.validate_membership(data, rows)
        for key in data:
            wrong = dict(data); wrong[key] = data[key][::-1]
            with self.assertRaises(ValueError): training.validate_membership(wrong, rows)

    def test_pilot_requires_both_matched_baselines(self):
        for a in (False, True):
            for b in (False, True):
                self.assertEqual(training.should_confirm({'better_than_constant': a, 'better_than_rule': b}), a and b)

    def test_group_bootstrap_known_effect_and_reproducibility(self):
        control = np.array([.1, .2, .3, .4]); candidate = control * .8
        groups = np.array(['a', 'a', 'b', 'c'])
        with patch.dict(training.CONFIG, bootstrap_samples=200):
            a = training.bootstrap(control, candidate, groups)
            b = training.bootstrap(control, candidate, groups)
        self.assertEqual(a, b)
        self.assertTrue(np.allclose(a['interval95'], [.2, .2]))
        self.assertEqual(a['groups'], 3)

    def test_epoch_zero_can_remain_best(self):
        x = np.zeros((28, 51), np.float32); delta = np.zeros((28, 8), np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(training, 'HERE', Path(tmp)), patch.dict(training.CONFIG, epochs=8, patience=2):
            (Path(tmp)/'fit').mkdir()
            pred, report = training.train_one(42, x, delta, np.arange(20), np.arange(20, 28), np.zeros(51), np.ones(51))
            self.assertEqual(report['best_epoch'], 0)
            self.assertTrue(np.array_equal(pred, np.zeros((8, 8), np.float32)))
            self.assertEqual(report['epochs_run'], 2)

    def test_checkpoint_replays_selected_prediction_and_beats_constant_on_synthetic_relation(self):
        x = np.zeros((28, 51), np.float32); x[:, 0] = np.tile([-1, 1], 14)
        delta = np.tile((x[:, :1]*.02), (1, 8)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp, patch.object(training, 'HERE', Path(tmp)), patch.dict(training.CONFIG, epochs=50, patience=10):
            (Path(tmp)/'fit').mkdir()
            pred, report = training.train_one(42, x, delta, np.arange(20), np.arange(20, 28), np.zeros(51), np.ones(51))
            checkpoint = torch.load(Path(tmp)/'fit/seed42/best.pt', weights_only=False)
            model = ActionModel(np.zeros(51), np.ones(51), np.zeros(8)); model.load_state_dict(checkpoint['state_dict']); model.eval()
            with torch.no_grad(): replay = model(torch.from_numpy(x[20:])).numpy()
            self.assertTrue(np.array_equal(pred, replay))
            self.assertLess(report['best_validation_delta_mse'], .0004)
            self.assertGreater(report['best_epoch'], 0)
            self.assertLess(report['best_validation_delta_mse'], json.loads((Path(tmp)/'fit/seed42/history.json').read_text())[0]['validation_delta_mse'])


if __name__ == '__main__': unittest.main()
