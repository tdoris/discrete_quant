import os
import random
import tempfile
import unittest

from discrete import Moments, Rational, StrictTypeError, common_denominator
from discrete.moments import RationalMoments
from discrete.realdata import build_series, load_universe, validate

R = Rational


def series(prices, actions):
    dates = [f"2024-01-{d:02d}" for d in range(1, len(prices) + 1)]
    units = [int(round(p * 10000)) for p in prices]
    return build_series("T", dates, units, actions)


class CommonDenominatorTests(unittest.TestCase):
    def test_round_trip(self):
        rng = random.Random(31)
        rs = [R(rng.randint(-999, 999), rng.randint(1, 999)) for _ in range(50)]
        ints, scale = common_denominator(rs)
        self.assertEqual([R(n, scale) for n in ints], rs)
        self.assertEqual(common_denominator([]), ([], 1))
        with self.assertRaises(StrictTypeError):
            common_denominator([R(1, 2), 0.5])

    def test_integer_moments_at_common_scale_equal_rational_moments(self):
        rng = random.Random(32)
        xs = [R(rng.randint(-500, 500), rng.randint(1, 300)) for _ in range(40)]
        ys = [R(rng.randint(-500, 500), rng.randint(1, 300)) for _ in range(40)]
        truth = RationalMoments.from_pairs(xs, ys)
        (ix, sx), (iy, sy) = common_denominator(xs), common_denominator(ys)
        m = Moments.from_pairs(ix, iy)
        self.assertEqual(m.variance_x(sx), truth.variance_x())
        self.assertEqual(m.variance_y(sy), truth.variance_y())
        self.assertEqual(m.covariance(sx, sy), truth.covariance())
        self.assertEqual(m.correlation(), truth.correlation())


class AdjustedReturnTests(unittest.TestCase):
    def test_no_actions_is_the_plain_price_ratio(self):
        s = series([100.0, 101.0, 99.99], [])
        self.assertEqual(s.gross, [R(101, 100), R(9999, 10100)])
        self.assertEqual(s.action_dates, [])

    def test_split(self):
        # 10-for-1 on day 2: 1000 -> 101 is a +1% day
        s = series([1000.0, 101.0], [("2024-01-02", "Stock Split", R(10))])
        self.assertEqual(s.gross, [R(101, 100)])
        self.assertEqual(s.split, [R(10)])

    def test_cash_dividend(self):
        # 0.50 ex-dividend: 100 -> 99.50 is flat on the adjusted series
        s = series([100.0, 99.5], [("2024-01-02", "Regular Cash", R(1, 2))])
        self.assertEqual(s.gross, [R(1)])
        self.assertEqual(s.dividend, [R(1, 2)])

    def test_dividend_is_restated_for_later_splits(self):
        # the dividend is reported as 0.05 after a later 10-for-1; 0.50 was paid
        actions = [("2024-01-02", "Regular Cash", R(1, 20)),
                   ("2024-01-03", "Stock Split", R(10)),
                   ("2023-06-01", "Stock Split", R(2))]  # earlier split: no effect
        s = series([100.0, 99.5, 9.95], actions)
        self.assertEqual(s.gross, [R(1), R(1)])
        self.assertEqual(s.action_dates, ["2024-01-02", "2024-01-03"])

    def test_special_and_regular_dividends_add(self):
        actions = [("2024-01-02", "Regular Cash", R(1, 4)),
                   ("2024-01-02", "Special Cash", R(3, 4))]
        s = series([100.0, 99.0], actions)
        self.assertEqual(s.gross, [R(1)])

    def test_returns_compound_to_the_adjusted_price_ratio(self):
        actions = [("2024-01-03", "Stock Split", R(3, 2)),
                   ("2024-01-05", "Regular Cash", R(1, 5))]
        s = series([30.0, 30.6, 20.5, 20.7, 20.1, 20.4], actions)
        total = R(1)
        for g in s.gross:
            total = total * g
        expected = (R(306, 300) * R(3, 2) * R(205, 306) * R(207, 205)
                    * R(201, 207 - 2) * R(204, 201))
        self.assertEqual(total, expected)

    def test_unmodelled_and_off_calendar_actions_are_reported(self):
        actions = [("2024-01-02", "Spinoff", None),
                   ("2024-01-02", "Omitted", None),          # not a price event
                   ("2023-01-02", "Spinoff", None),          # outside the window
                   ("2024-01-01", "Regular Cash", R(1)),     # first date: no return
                   ("2024-02-15", "Regular Cash", R(1))]     # outside the window
        s = series([100.0, 101.0, 102.0], actions)
        self.assertEqual(s.unhandled, [("2024-01-02", "Spinoff")])
        self.assertEqual(s.action_dates, [])


class ValidationAndLoadingTests(unittest.TestCase):
    def test_validate_flags_a_missing_action(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
        adjusted = dict(zip(dates, [99.0, 99.5, 100.495]))  # prior close scaled by 1 - 1/100
        ok = series([100.0, 99.5, 100.495], [("2024-01-02", "Regular Cash", R(1))])
        self.assertEqual(validate(ok, adjusted), [])
        missed = series([100.0, 99.5, 100.495], [])
        bad = validate(missed, adjusted)
        self.assertEqual([d for d, _, _ in bad], ["2024-01-02"])
        self.assertEqual(len(validate(ok, {})), 2)  # no adjusted data at all

    def test_load_universe_from_csv(self):
        with tempfile.TemporaryDirectory() as d:
            def write(name, text):
                with open(os.path.join(d, name), "w") as fh:
                    fh.write(text)
            write("unadjusted.csv", "ticker,date,close\n"
                  "B,2024-01-02,50.0000\nA,2024-01-02,99.5000\nA,2024-01-01,100.0000\n"
                  "B,2024-01-01,50.0000\n")
            write("adjusted.csv", "ticker,date,close\n"
                  "A,2024-01-01,99.5\nA,2024-01-02,99.5\nB,2024-01-01,50\nB,2024-01-02,51\n")
            write("actions.csv", '"ticker","ex_date","type","amount"\n'
                  '"A","2024-01-02","Regular Cash","0.5"\n'
                  '"A","2024-01-02","Discontinued","-0.00000000000002"\n')
            universe, failures = load_universe(d)
            self.assertEqual(sorted(universe), ["A", "B"])
            self.assertEqual(universe["A"].dates, ["2024-01-01", "2024-01-02"])
            self.assertEqual(universe["A"].gross, [R(1)])
            self.assertEqual(sorted(failures), ["B"])  # adjusted series disagrees
            write("unadjusted.csv", "ticker,date,close\nA,2024-01-01,100.00005\n")
            with self.assertRaises(ValueError):
                load_universe(d)


if __name__ == "__main__":
    unittest.main()
