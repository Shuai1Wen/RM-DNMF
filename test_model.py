"""Small regression checks run with python -m unittest."""

import unittest
import numpy as np
from rm_dnmf import fit
from run import example


class ModelTests(unittest.TestCase):
    def test_reference(self):
        # Matched against the dense reference implementation on synthetic data.
        rng = np.random.default_rng(50)
        x = rng.uniform(0.01, 1.3, (19, 47))
        xy = rng.random((19, 2)) * 3
        z, v, history = fit(x, xy, ranks=(9, 4))
        self.assertEqual(z.shape, (19, 4))
        self.assertEqual(v.shape, (4, 47))
        self.assertEqual(len(history), 37)
        for factor in (z, v):
            self.assertTrue(np.isfinite(factor).all() and (factor >= 0).all())
        np.testing.assert_allclose(
            [z.sum(), v.sum(), history[-1]],
            [607.8257696513035, 3.660330017680762, 168.29895565074713],
            rtol=1e-7,
        )

    def test_repeatable(self):
        x, xy = example()
        opts = dict(ranks=(8, 3), pretrain_iter=10, max_iter=5)
        for a, b in zip(fit(x, xy, **opts), fit(x, xy, **opts)):
            np.testing.assert_allclose(a, b)

    def test_invalid_input(self):
        x, xy = example()
        for bad_x, bad_xy in [(-x, xy), (x, xy[:-1]), (x * 0, xy)]:
            with self.assertRaises(ValueError):
                fit(bad_x, bad_xy, ranks=(8, 3))
        with self.assertRaises(ValueError):
            fit(x, xy, ranks=(8, 3), renyi_alpha=1)


if __name__ == "__main__":
    unittest.main()
