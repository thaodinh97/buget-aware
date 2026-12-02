"""scripts/fu_v3_log1p end to end on synthetic data: one chain of every policy, then the tables.

Trains small models: run it when no timing experiment is running on the machine.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from test_shard_exact import TRAIN_CFG, TorchCase, config, synthetic


class RunSeedTests(TorchCase):
    def test_chain_exactness_thresholds_and_tables(self):
        import scripts.fu_v3_log1p.run_fu_v3_log1p as run
        from scripts.fu_v3_log1p.make_tables import main as make_tables
        from scripts.fu_table.run_fu_table import quality, threshold
        from src.data.federated import partition
        from src.fu.shard_exact import ShardedUnlearner
        data = synthetic(800)
        parts = partition(data['train']['y'], 3, 5., 8)
        assignment = [[0, 1, 2, 3], [4, 5, 6, 7]]
        shard_of = {c: j for j, a in enumerate(assignment) for c in a}
        requests = [dict(step=i, time=t, client=c, shard=shard_of[c], requested=3, rows=3, kind='sample',
                         forget_request_hash=f'h{i}', f=np.asarray(parts[c][:3]))
                    for i, (t, c) in enumerate([(.4, 0), (1.3, 1), (1.7, 5), (3.1, 0)], 1)]
        requests[3]['f'] = np.asarray(parts[0][3:6])
        with contextlib.redirect_stdout(io.StringIO()):
            rows, checks, info = run.run_seed(data, parts, assignment, requests, config(), 11, 'spread', 'youden',
                                              reference_steps=(2, 4))
        steps, exact = pd.DataFrame(rows), pd.DataFrame(checks)
        self.assertTrue(info['reproducible'])
        self.assertEqual(sorted(steps.policy.unique()), sorted(run.POLICIES + ('full_retrain_single',)))
        # every policy that unlearns is exact at every operation and bit-exact at the end; batches equal shard_full
        ops = steps[steps.policy.isin(['shard_full', 'shard_fixed', 'utility_stop']) |
                    ((steps.kind == 'batch_end') & steps.policy.str.startswith('batch'))]
        self.assertTrue(ops.exact.astype(bool).all() and ops.structure_ok.astype(bool).all())
        self.assertTrue(exact.bit_exact.all() and exact.structure_ok_end.all())
        self.assertTrue(exact[exact.policy.str.startswith('batch')].batch_matches_shard_full.astype(bool).all())
        self.assertEqual(len(steps[steps.policy == 'full_retrain_single']), 2)
        # W = 2 windows: requests 1 (t = .4) and 2, 3 (t = 1.3, 1.7) end at 2, request 4 at 4
        b2 = steps[(steps.policy == 'batch_full_2') & (steps.kind == 'request')]
        self.assertEqual(b2.processed_at.tolist(), [2., 2., 2., 4.])
        self.assertAlmostEqual(b2.latency.iloc[0], 1.6)
        # the threshold and metrics equal those of the FU table pipeline on the same model
        base = ShardedUnlearner(data['train'], data['validation'], parts, assignment, 11, 'shard_full', config())
        base.fit()
        t = threshold(base, 'youden')
        ref = quality(data['calibration']['y'], base.margin(data['calibration']['X']), t)
        first = steps[(steps.policy == 'none')].iloc[0]
        self.assertEqual(first.threshold, t)
        self.assertEqual(first.cal_macro_f1, ref['macro_f1'])
        self.assertEqual(first.cal_fpr_t0, ref['fpr_default_threshold'])
        self.assertEqual(first.cal_roc_auc, ref['roc_auc'])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = dict(families=['spread'], seeds=[11], shards=2, train_config='test', paired_run='missing',
                       analysis=dict(bootstrap_resamples=200, bootstrap_seed=1))
            (out/'protocol_lock.json').write_text(json.dumps(dict(config=cfg)))
            d = out/'stream_spread'
            d.mkdir()
            steps.to_csv(d/'steps.csv', index=False)
            exact.to_csv(d/'exactness.csv', index=False)
            (d/'stream.json').write_text(json.dumps(dict(
                requests=[{k: v for k, v in r.items() if k != 'f'} for r in requests],
                client_rows=[len(p) for p in parts])))
            (d/'run.json').write_text(json.dumps(dict(train_config=TRAIN_CFG)))
            with contextlib.redirect_stdout(io.StringIO()):
                make_tables([str(out)])
            final = pd.read_csv(out/'final_states.csv')
            costs = pd.read_csv(out/'costs.csv').set_index('policy')
            checks_out = json.loads((out/'checks.json').read_text(encoding='utf-8'))
            tex = (out/'chapter4_fu.tex').read_text(encoding='utf-8')
            md = (out/'tables.md').read_text(encoding='utf-8')
        # final state of a batch policy: after its last window, equal to shard_full
        self.assertTrue(checks_out['batch_full_2_final_quality_equals_shard_full'])
        self.assertEqual({r['policy']: r['failures'] for r in checks_out['exactness']},
                         dict.fromkeys(['shard_full', 'shard_fixed', 'utility_stop', 'batch_full_2', 'batch_full_5'], 0))
        self.assertEqual(len(final), 7)
        # the cost of the chain relative to the single model retrained after every request
        N, R = sum(len(p) for p in parts), TRAIN_CFG['fl']['rounds']
        single = sum(R*(N - 3*k) for k in range(1, 5))
        full_end = steps[(steps.policy == 'shard_full') & (steps.step == 4)].rows_x_rounds.iloc[0]
        self.assertAlmostEqual(costs.loc['shard_full', 'mean'], 100*full_end/single)
        self.assertLess(costs.loc['batch_full_5', 'mean'], costs.loc['shard_full', 'mean'])
        for label in ('tab:fu-exactness', 'tab:fu-f1', 'tab:fu-fpr', 'tab:fu-threshold-free', 'tab:fu-cost', 'tab:fu-delay'):
            self.assertIn(label, tex)
        self.assertNotIn('tab:fu-zscore-log1p', tex)      # no paired run available
        self.assertIn('Không phụ thuộc ngưỡng', md)


if __name__ == '__main__':
    unittest.main()
