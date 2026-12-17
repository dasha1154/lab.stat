"""Запуск из ktvd: python -m unittest -v test_study."""
import unittest
import numpy as np
from scipy import stats
import study as lab


class StudyTests(unittest.TestCase):
    def test_source_rows(self):
        air = lab.load_air()
        self.assertEqual(len(air), 9357)
        self.assertEqual(air.isna().sum().tolist(), [1683, 1642])
        self.assertEqual(len(air.dropna()), 7258)
        self.assertTrue((air.dropna() > 0).all().all())
        self.assertEqual(len(lab.paired_samples()["pH"]), 1105)

    def test_rank_correlation(self):
        x = lab.load_air().dropna()
        self.assertAlmostEqual(stats.spearmanr(x.CO, x.NO2).statistic, .734537, places=5)

    def test_all_combinations(self):
        for key, x in lab.paired_samples().items():
            for method in lab.METHODS.values():
                with self.subTest(key=key, method=method):
                    y = lab.simulate(x, key, method, 1001, 42)
                    self.assertEqual(y.shape, (1001,))
                    self.assertTrue(np.isfinite(y).all())
                    self.assertTrue((y > 0).all())
                    np.testing.assert_array_equal(y, lab.simulate(x, key, method, 1001, 42))
                    self.assertFalse(np.array_equal(y, lab.simulate(x, key, method, 1001, 43)))
                    if method == "empirical":
                        self.assertTrue(np.isin(y, x).all())

    def test_standard_normal(self):
        for method in ["polar", "box_muller", "inv_cdf"]:
            with self.subTest(method=method):
                z = lab.standard_normal(20000, method, np.random.default_rng(42))
                self.assertLess(abs(z.mean()), .04)
                self.assertLess(abs(z.std()-1), .04)
                self.assertLess(stats.kstest(z, "norm").statistic, .02)

    def test_invalid_input(self):
        for data, method in [([1, 0], "polar"), ([1, np.nan], "empirical"), ([1, 2], "other")]:
            with self.assertRaises(ValueError):
                lab.simulate(data, "CO", method, 10, 0)


if __name__ == "__main__":
    unittest.main()
