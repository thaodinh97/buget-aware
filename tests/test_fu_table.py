"""scripts/fu_table/make_fu_table.py: FIFO latency and bootstrap helpers (numpy only, no training)."""
import unittest

import numpy as np

from scripts.fu_table.make_fu_table import boot_mean, boot_quantile, fifo_latency


class FifoTests(unittest.TestCase):
    def test_idle_worker_latency_equals_service(self):
        np.testing.assert_allclose(fifo_latency([0., 10., 20.], [2., 3., 4.]), [2., 3., 4.])

    def test_backlog_accumulates_waiting(self):
        # finish: 5, 10, 15 -> latency 5, 9, 13
        np.testing.assert_allclose(fifo_latency([0., 1., 2.], [5., 5., 5.]), [5., 9., 13.])

    def test_arrival_after_idle_restarts_clock(self):
        np.testing.assert_allclose(fifo_latency([0., 1., 30.], [5., 5., 1.]), [5., 9., 1.])


class BootstrapTests(unittest.TestCase):
    def test_constant_values_have_degenerate_interval(self):
        self.assertEqual(boot_mean([2., 2., 2.], 200, 1), (2., 2., 2.))

    def test_nan_units_are_dropped(self):
        self.assertEqual(boot_mean([1., np.nan, 3.], 200, 1)[0], 2.)

    def test_pooled_quantile_and_unit_resampling(self):
        point, lo, hi = boot_quantile([np.arange(10.), np.arange(10.) + 100], .5, 500, 1)
        self.assertAlmostEqual(point, np.quantile(np.r_[np.arange(10.), np.arange(10.) + 100], .5))
        self.assertLessEqual(lo, point)
        self.assertGreaterEqual(hi, point)


if __name__ == '__main__':
    unittest.main()
