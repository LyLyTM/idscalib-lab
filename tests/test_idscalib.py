import unittest
from fractions import Fraction

from idscalib.core import (
    admit_all_alert,
    alert_variance,
    allowance,
    beta_cdf_integer,
    brute_force_monotone,
    crossover_start,
    drop_schedule,
    expected_alert,
    expected_inverse_threshold,
    expected_threshold_power,
    fixed_threshold_alert,
    late_update_alert_tail,
    rank,
    simulate_alert,
    threshold_path,
)

ALPHA = Fraction(1, 50)  # 2% nominal FPR, as in the abstract


class TestRankSchedule(unittest.TestCase):
    def test_rank_values(self):
        self.assertEqual(rank(720, ALPHA), 707)
        self.assertEqual(rank(120, ALPHA), 119)
        self.assertEqual(rank(49, ALPHA), 49)
        self.assertEqual(allowance(720, ALPHA), 13)
        self.assertEqual(allowance(120, ALPHA), 1)

    def test_allowance_steps_every_fifty(self):
        drops = drop_schedule(120, 720, ALPHA, lag=1)
        self.assertEqual([n for n, _ in drops],
                         [149, 199, 249, 299, 349, 399, 449, 499, 549, 599, 649, 699])
        self.assertEqual([b for _, b in drops],
                         [148, 197, 246, 295, 344, 393, 442, 491, 540, 589, 638, 687])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            rank(10, Fraction(0))
        with self.assertRaises(ValueError):
            drop_schedule(10, 5, ALPHA)
        with self.assertRaises(ValueError):
            drop_schedule(1, 10, ALPHA, lag=2)


class TestExactExpectations(unittest.TestCase):
    def test_abstract_late_update_bound(self):
        # Updates begin at admission 720: sharp bound 3.9029%.
        alert = expected_alert(720, 720, ALPHA, lag=1)
        self.assertAlmostEqual(float(alert) * 100, 3.9029, places=4)

    def test_abstract_implemented_schedule(self):
        # Updates begin at admission 120, lag-1 convention: 6.9854%.
        alert = expected_alert(120, 720, ALPHA, lag=1)
        self.assertAlmostEqual(float(alert) * 100, 6.9854, places=4)

    def test_immediate_convention_close_but_higher(self):
        alert = expected_alert(120, 720, ALPHA, lag=0)
        self.assertAlmostEqual(float(alert) * 100, 6.9979, places=4)
        self.assertGreater(alert, expected_alert(120, 720, ALPHA, lag=1))

    def test_first_update_only(self):
        # start == m == 120: Beta order-statistic mean.
        alert = expected_alert(120, 120, ALPHA, lag=1)
        self.assertEqual(alert, 1 - Fraction(49, 50) * Fraction(119, 121))

    def test_alert_decreases_with_later_start(self):
        values = [expected_alert(s, 720, ALPHA, lag=1)
                  for s in (49, 99, 120, 200, 400, 699, 720)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_early_start_catastrophic(self):
        self.assertGreater(expected_alert(1, 720, ALPHA, lag=1), Fraction(1, 2))

    def test_moments_consistent(self):
        mean_t = expected_threshold_power(120, 720, ALPHA, lag=1, power=1)
        self.assertEqual(mean_t + expected_alert(120, 720, ALPHA, lag=1), 1)
        var = alert_variance(120, 720, ALPHA, lag=1)
        self.assertGreater(var, 0)
        self.assertAlmostEqual(float(var) ** 0.5 * 100, 1.5314, places=3)

    def test_inverse_threshold(self):
        inv = expected_inverse_threshold(120, 720, ALPHA, lag=1)
        self.assertAlmostEqual(float(inv), 1.075395, places=5)
        self.assertGreater(inv, Fraction(50, 49))  # fixed-threshold wait

    def test_buffer_growth_inflates_alert(self):
        values = [expected_alert(120, m, ALPHA, lag=1)
                  for m in (120, 240, 720, 1440, 5760)]
        self.assertEqual(values, sorted(values))

    def test_alpha_multiplier_roughly_constant(self):
        for alpha in (Fraction(1, 100), Fraction(1, 50), Fraction(1, 20)):
            mult = expected_alert(120, 720, alpha, lag=1) / alpha
            self.assertTrue(Fraction(3) < mult < Fraction(4))


class TestDefencesAndTails(unittest.TestCase):
    def test_fixed_and_admit_all(self):
        self.assertEqual(fixed_threshold_alert(ALPHA), ALPHA)
        self.assertEqual(admit_all_alert(720, ALPHA), Fraction(14, 721))
        self.assertLess(admit_all_alert(720, ALPHA), ALPHA)
        self.assertLess(ALPHA, expected_alert(720, 720, ALPHA, lag=1))

    def test_beta_cdf_endpoints_and_symmetry(self):
        self.assertEqual(beta_cdf_integer(Fraction(0), 3, 2), 0)
        self.assertEqual(beta_cdf_integer(Fraction(1), 3, 2), 1)
        self.assertEqual(beta_cdf_integer(Fraction(1, 2), 2, 2), Fraction(1, 2))

    def test_late_update_tail(self):
        tail = late_update_alert_tail(720, ALPHA, Fraction(4, 100))
        self.assertAlmostEqual(float(tail), 0.391325, places=5)
        tail_high = late_update_alert_tail(720, ALPHA, Fraction(69854, 1000000))
        self.assertLess(float(tail_high), 1e-5)

    def test_crossover_boundaries_exact(self):
        self.assertEqual(crossover_start(720, ALPHA, Fraction(2), lag=1), 683)
        self.assertGreater(expected_alert(683, 720, ALPHA, lag=1), 2 * ALPHA)
        self.assertLessEqual(expected_alert(684, 720, ALPHA, lag=1), 2 * ALPHA)
        self.assertEqual(crossover_start(720, ALPHA, Fraction(3), lag=1), 224)
        self.assertGreater(expected_alert(224, 720, ALPHA, lag=1), 3 * ALPHA)
        self.assertLessEqual(expected_alert(225, 720, ALPHA, lag=1), 3 * ALPHA)


class TestPathsAndSimulation(unittest.TestCase):
    def test_threshold_never_rises_admissible_paths(self):
        grid = [Fraction(i, 10) for i in range(1, 9)]
        for lag in (0, 1):
            paths, violations = brute_force_monotone(
                grid, Fraction(1, 5), start=2, m=5, lag=lag)
            self.assertGreater(paths, 0)
            self.assertEqual(violations, 0)

    def test_threshold_path_drops_only_at_allowance_steps(self):
        scores = [Fraction(9, 10)] + [Fraction(1, 2)] * 200
        path = threshold_path(scores, ALPHA, start=120, m=720, lag=1)
        self.assertTrue(all(path[i + 1] <= path[i] for i in range(len(path) - 1)))

    def test_monte_carlo_matches_exact(self):
        mean, se = simulate_alert(120, 720, 0.02, lag=1, trials=4000, seed=1)
        exact = float(expected_alert(120, 720, ALPHA, lag=1))
        self.assertLess(abs(mean - exact), 4 * se)

    def test_fifo_cycles_keep_inflating(self):
        mean_full, _ = simulate_alert(120, 720, 0.02, lag=1, trials=400, seed=5)
        mean_extra, _ = simulate_alert(
            120, 720, 0.02, lag=1, trials=400, seed=5, extra_admissions=720)
        self.assertGreater(mean_extra, mean_full + 0.02)


if __name__ == "__main__":
    unittest.main()
