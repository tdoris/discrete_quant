import os
import random
import tempfile
import unittest

from discrete import Moments, Rational, StrictTypeError, common_denominator
from discrete.moments import RationalMoments
from discrete.realdata import (
    AdjustedQuote, aligned_universe, build_series, load_adjusted, load_universe,
    unconfirmed_actions, validate,
)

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

    def test_ex_date_inside_the_window_but_not_a_trading_day(self):
        dates = ["2024-01-01", "2024-01-03"]
        s = build_series("T", dates, [1000000, 1010000], [("2024-01-02", "Regular Cash", R(1))])
        self.assertEqual(s.unhandled, [("2024-01-02", "ex-date is not a trading day in the series")])

    def test_split_and_dividend_on_one_ex_date_is_flagged(self):
        actions = [("2024-01-02", "Stock Split", R(2)), ("2024-01-02", "Regular Cash", R(1))]
        s = series([100.0, 50.0], actions)
        self.assertEqual(s.unhandled,
                         [("2024-01-02", "split and cash dividend on the same ex-date")])

    def test_later_split_outside_the_price_window_still_restates(self):
        # reported 0.05; a 10-for-1 after the window means 0.50 was paid
        actions = [("2024-01-02", "Regular Cash", R(1, 20)), ("2025-06-01", "Stock Split", R(10))]
        s = series([100.0, 99.5], actions)
        self.assertEqual(s.gross, [R(1)])

    def test_dividend_must_be_below_the_prior_close(self):
        for amount in (R(100), R(150)):
            with self.assertRaises(ValueError):
                series([100.0, 1.0], [("2024-01-02", "Regular Cash", amount)])


def quotes(dates, values, decimals=3):
    half = R(1, 2 * 10**decimals)
    return {d: AdjustedQuote(R.from_decimal_str(v), half) for d, v in zip(dates, values)}


class ValidationAndLoadingTests(unittest.TestCase):
    DATES = ["2024-01-01", "2024-01-02", "2024-01-03"]

    def test_validate_flags_a_missing_action(self):
        adjusted = quotes(self.DATES, ["99.000", "99.500", "100.495"])  # prior close * (1 - 1/100)
        ok = series([100.0, 99.5, 100.495], [("2024-01-02", "Regular Cash", R(1))])
        self.assertEqual(validate(ok, adjusted), [])
        missed = series([100.0, 99.5, 100.495], [])
        self.assertEqual([d for d, _, _ in validate(missed, adjusted)], ["2024-01-02"])
        self.assertEqual(len(validate(ok, {})), 2)  # no adjusted data at all

    def test_rounding_interval_endpoints_are_exact(self):
        dates = self.DATES[:2]
        adjusted = quotes(dates, ["100.000", "100.000"])
        top = R(1000005, 999995)        # (100 + 0.0005) / (100 - 0.0005)
        bottom = R(999995, 1000005)

        def check(gross):
            s = build_series("T", dates, [1000000, 1000000], [])._replace(gross=[gross])
            return validate(s, adjusted)

        self.assertEqual(check(top), [])
        self.assertEqual(check(bottom), [])
        self.assertEqual(len(check(top + R(1, 10**15))), 1)
        self.assertEqual(len(check(bottom - R(1, 10**15))), 1)
        # the case from review: 1.000012 against two quotes of 100.000 must fail
        s = build_series("T", dates, [1000000, 1000012], [])
        self.assertEqual(len(validate(s, adjusted)), 1)

    def test_factor_allowance_applies_only_on_action_dates(self):
        dates = self.DATES[:2]
        adjusted = quotes(dates, ["100.0000", "100.0000"], decimals=4)
        top = R(10000005, 9999995)
        just_over = top * (1 + R(1, 4 * 10**6))    # inside the default factor allowance
        plain = build_series("T", dates, [1000000, 1000000], [])._replace(gross=[just_over])
        self.assertEqual(len(validate(plain, adjusted)), 1)
        action = plain._replace(action_dates=[dates[1]])
        self.assertEqual(validate(action, adjusted), [])
        self.assertEqual(len(validate(action, adjusted, R(0))), 1)
        way_over = action._replace(gross=[top * (1 + R(1, 10**6))])
        self.assertEqual(len(validate(way_over, adjusted)), 1)
        with self.assertRaises(ValueError):
            validate(action, adjusted, R(-1))

    def _write(self, d, name, text):
        with open(os.path.join(d, name), "w") as fh:
            fh.write(text)

    def test_adjusted_quotes_keep_their_own_precision_and_must_be_valid(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "adjusted.csv")
            self._write(d, "adjusted.csv", "ticker,date,close\n"
                        "A,2024-01-01,53.702300000000001\nA,2024-01-02,360.048\nA,2024-01-03,27\n")
            q = load_adjusted(path)["A"]
            self.assertEqual(q["2024-01-01"], (R(537023, 10000), R(1, 20000)))
            self.assertEqual(q["2024-01-02"], (R(360048, 1000), R(1, 2000)))
            self.assertEqual(q["2024-01-03"], (R(27), R(1, 2)))
            for bad in ("nan", "inf", "0", "-5.25"):
                self._write(d, "adjusted.csv", f"ticker,date,close\nA,2024-01-01,{bad}\n")
                with self.assertRaises(ValueError):
                    load_adjusted(path)

    def test_load_universe_from_csv(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "unadjusted.csv", "ticker,date,close\n"
                        "B,2024-01-02,50.0000\nA,2024-01-02,99.5000\nA,2024-01-01,100.0000\n"
                        "B,2024-01-01,50.0000\n")
            self._write(d, "adjusted.csv", "ticker,date,close\n"
                        "A,2024-01-01,99.5\nA,2024-01-02,99.5\nB,2024-01-01,50.25\nB,2024-01-02,51.25\n")
            self._write(d, "actions.csv", '"ticker","ex_date","type","amount"\n'
                        '"A","2024-01-02","Regular Cash","0.5"\n'
                        '"A","2024-01-02","Discontinued","-0.00000000000002"\n')
            universe, failures = load_universe(d)
            self.assertEqual(sorted(universe), ["A", "B"])
            self.assertEqual(universe["A"].dates, ["2024-01-01", "2024-01-02"])
            self.assertEqual(universe["A"].gross, [R(1)])
            self.assertEqual(sorted(failures), ["B"])  # adjusted series disagrees
            self.assertEqual(unconfirmed_actions(d), (1, []))
            # a whole-number quote is too coarse to confirm a small dividend
            self._write(d, "adjusted.csv", "ticker,date,close\n"
                        "A,2024-01-01,100\nA,2024-01-02,100\nB,2024-01-01,50.25\nB,2024-01-02,51.25\n")
            self.assertEqual(unconfirmed_actions(d), (1, [("A", "2024-01-02")]))
            self._write(d, "adjusted.csv", "ticker,date,close\n"
                        "A,2024-01-01,99.5\nA,2024-01-02,99.5\nB,2024-01-01,50.25\nB,2024-01-02,51.25\n")
            series_, dates, failed, partial = aligned_universe(d)
            self.assertEqual((sorted(series_), dates, sorted(failed), partial),
                             (["A"], ["2024-01-01", "2024-01-02"], ["B"], []))
            self._write(d, "unadjusted.csv", "ticker,date,close\nA,2024-01-01,100.00005\n")
            with self.assertRaises(ValueError):
                load_universe(d)

    def test_panel_keeps_only_instruments_on_the_reference_calendar(self):
        with tempfile.TemporaryDirectory() as d:
            rows = ["ticker,date,close"]
            full = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            calendars = {"A": full, "B": full, "C": full[:3],                # C stops early
                         "D": [full[0], full[1], full[3], "2024-01-05"]}     # same length, other dates
            for t, dates in calendars.items():
                rows += [f"{t},{day},{100 + i}.0000" for i, day in enumerate(dates)]
            self._write(d, "unadjusted.csv", "\n".join(rows) + "\n")
            self._write(d, "adjusted.csv", "\n".join(
                ["ticker,date,close"] + [f"{t},{day},{100 + i}.0001"
                                         for t, dates in calendars.items()
                                         for i, day in enumerate(dates)]) + "\n")
            self._write(d, "actions.csv", '"ticker","ex_date","type","amount"\n')
            universe, failures = load_universe(d)
            self.assertEqual(len(universe["A"].gross), len(universe["D"].gross))
            series_, dates, failed, partial = aligned_universe(d)
            self.assertEqual(dates, full)
            self.assertEqual(sorted(series_), ["A", "B"])   # D is never paired by position
            self.assertEqual(partial, ["C", "D"])
            self.assertEqual(failed, {})


if __name__ == "__main__":
    unittest.main()
