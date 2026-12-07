import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from fedlearn.algorithm.FedFACT_In import Server as InServer
from fedlearn.algorithm.FedFACT_Post import Server as PostServer
from fedlearn.utils.data_utils import Fair_Dataset, get_data_info
from fedlearn.utils.fairness import confusion_fairness, finite_mean, merge_confusions
from options import arg_parser


class MissingGroupTest(unittest.TestCase):
    def test_binary_global_pool_keeps_samples_from_single_group_clients(self):
        clients = [
            {0: {0: {0: 3, 1: 1}}},
            {1: {0: {0: 1, 1: 3}}},
        ]
        for client in clients:
            metrics, _ = confusion_fairness(client, 'binary', [0, 1], [0, 1])
            self.assertTrue(math.isnan(metrics['DP']))
            self.assertTrue(math.isnan(metrics['EO']))
        pooled, disparities = confusion_fairness(
            merge_confusions(clients), 'binary', [0, 1], [0, 1])
        self.assertEqual(pooled, {'DP': 0.5, 'EO': 0.5})
        self.assertTrue(math.isnan(disparities['EO'][0]))
        self.assertEqual(finite_mean([float('nan'), pooled['DP']]), 0.5)

    def test_multiclass_keeps_observed_groups_and_supported_label_comparisons(self):
        confusion = {
            0: {0: {0: 4}, 1: {1: 1}},
            1: {0: {2: 4}},
        }
        metrics, disparities = confusion_fairness(
            confusion, 'multiclass', [0, 1, 2], [0, 1, 2])
        self.assertAlmostEqual(metrics['multi_DP'], 5 / 9)
        self.assertEqual(metrics['multi_EOP'], 0.5)
        self.assertTrue(math.isnan(disparities['DP'][2][0]))
        self.assertTrue(math.isnan(disparities['EOP'][0][1]))

    def test_in_and_post_training_on_sparse_binary_splits(self):
        # First client has only A=0. The second has both groups but no (A=1,Y=1).
        # Both splits retain every sample for accuracy, model fitting and pooling.
        specs = [[(0, 0), (1, 0), (0, 0), (1, 0)],
                 [(0, 0), (1, 0), (0, 1), (0, 1)],
                 [(1, 1), (1, 1), (0, 1), (0, 1)]]
        users = [str(i) for i in range(len(specs))]
        data = []
        for _ in ('train', 'val', 'test'):
            datasets = {}
            for client, rows in zip(users, specs):
                y, a = np.asarray(rows, dtype=np.float32).T.reshape(2, -1, 1)
                features = np.hstack([y, a, np.ones_like(y)])
                datasets[client] = Fair_Dataset(features, y, a)
            data.append({'users': users, 'user_data': datasets,
                         'num_samples': {c: len(ds) for c, ds in datasets.items()}})

        for algorithm, server_class in [('fedfactin', InServer), ('fedfactpost', PostServer)]:
            for measure in ('DP', 'EO'):
                with self.subTest(algorithm=algorithm, measure=measure), TemporaryDirectory() as temp:
                    with patch('sys.argv', ['test', '--algorithm', algorithm, '--num_users', '3',
                                            '--fairness_constraints', measure, '--num_round', '1',
                                            '--num_local_round', '1', '--post_round', '1',
                                            '--post_local_round_mu', '2']):
                        options = vars(arg_parser())
                    options.update(device=torch.device('cpu'), gpu=False, sensitive_attr=True,
                                   data_info=get_data_info(*data), num_shape=(3,),
                                   data_save_path=str(Path(temp) / 'scratch') + '/',
                                   generate=True)
                    Path(options['data_save_path']).mkdir()
                    with patch(server_class.__module__ + '.Metrics'), patch('builtins.print'):
                        server = server_class(data, options)
                        with patch.object(server, 'print_result'), patch.object(
                            server, 'post_print_result', create=True
                        ):
                            server.train()
                    self.assertTrue(torch.isfinite(server.latest_model).all())
                    self.assertTrue(torch.isfinite(server.global_lamb).all())
                    self.assertTrue(math.isfinite(server.stats['test_fairness'][measure]))
                    self.assertTrue(math.isnan(
                        server.clients[0].local_eval()['test']['local_fair_measure'][measure]))


if __name__ == '__main__':
    unittest.main()
