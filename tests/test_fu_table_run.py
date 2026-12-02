"""scripts/fu_table/run_fu_table.py end to end on synthetic data: one unit, then the tables.

Trains small models: run it when no timing experiment is running on the machine.
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from test_shard_exact import TorchCase, config, synthetic


class RunUnitTests(TorchCase):
    def test_unit_rows_exactness_and_tables(self):
        import scripts.fu_table.run_fu_table as fu
        from scripts.fu_table.make_fu_table import main as make_table
        from src.data.federated import partition
        data = synthetic(800)
        data['test'] = synthetic(800, seed=1)['calibration']
        parts = partition(data['train']['y'], 3, 5., 8)
        cfg = dict(eval_splits=['calibration', 'test'], threshold_rule='youden', measure_payload=True, shards=2, requests=3,
                   stream_seed_base=1, calibration_max_round_seconds=60., seeds=[1], families=['spread'], smoke=True,
                   fifo_loads=[0.2, 1.0], analysis=dict(bootstrap_resamples=100, bootstrap_seed=1, latency_quantile=.95))

        def stream(base, family, scfg):
            out = []
            for step, client in enumerate([0, 1, 2], 1):
                out.append(dict(step=step, time=float(step), client=client, rows=3, f=np.asarray(parts[client][:3])))
            return out

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(fu, 'stream_requests', stream), \
                contextlib.redirect_stdout(io.StringIO()):
            run = Path(tmp)
            (run/'protocol_lock.json').write_text(json.dumps(dict(config=cfg)))
            fu.run_unit(data, parts, config(), cfg, 11, 0, 'spread', 0, run/'units'/'r0_spread')
            both = pd.read_csv(run/'units'/'r0_spread'/'models.csv')
            timing = pd.read_csv(run/'units'/'r0_spread'/'timing.csv')
            make_table([str(run)])
            table = (run/'table.md').read_text(encoding='utf-8')
        self.assertEqual(len(both), 2*len(fu.ENSEMBLE + fu.SINGLE))
        cal, test = (both[both.split == s].set_index('model') for s in ('calibration', 'test'))
        self.assertTrue((cal.agree_forget == test.agree_forget).all())      # split-independent columns agree
        self.assertFalse(np.allclose(cal.macro_f1, test.macro_f1))           # utility is per split
        self.assertIn('Utility trên test', table)
        models = cal
        self.assertEqual(sorted(models.index), sorted(fu.ENSEMBLE + fu.SINGLE))
        # exact unlearning with R_base rounds equals retraining from scratch, bit for bit
        self.assertTrue(models.loc['shard_full', 'bit_exact_vs_reference'])
        self.assertEqual(models.loc['shard_full', 'agree_eval'], 1.)
        self.assertEqual(models.loc['shard_full', 'mae_prob_forget'], 0.)
        # fewer rounds or the deleted rows: not the retrain model
        self.assertFalse(models.loc['shard_fixed', 'bit_exact_vs_reference'])
        self.assertFalse(models.loc['original', 'bit_exact_vs_reference'])
        self.assertTrue(models.loc['shard_fixed', 'bit_exact_own_schedule'])
        self.assertEqual(len(timing), 3*3+1)
        self.assertEqual(set(timing[timing.model == 'retrain'].rows_x_rounds),
                         {int(np.sum([4*len(p) for p in parts]) - 4*3*k) for k in (1, 2, 3)})
        self.assertIn('Retrain từ đầu', table)


if __name__ == '__main__':
    unittest.main()
