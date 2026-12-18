import os
import random
import tempfile
import unittest

from discrete_quant.discrete import Moments, Rational, StrictTypeError, common_denominator
from discrete_quant.discrete.moments import RationalMoments
from discrete_quant.discrete.realdata import Factor, load_factors, multi_dividend_dates, point_in_time_panel  # noqa: E402
from discrete_quant.discrete.realdata import (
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


class CorporateActionModelTests(unittest.TestCase):
    DATES = ["2024-01-01", "2024-01-02", "2024-01-03"]

    def series(self, actions, factors=(), compound=(), units=(1000000, 990000, 995000)):
        return build_series("X", self.DATES, list(units), actions, factors, compound)

    def test_two_dividends_on_one_date_sum_by_default_and_compound_on_request(self):
        acts = [("2024-01-02", "Regular Cash", R(1)), ("2024-01-02", "Special Cash", R(4))]
        summed = self.series(acts)
        self.assertEqual(summed.gross[0], R(99) / (R(100) - 5))
        self.assertEqual(summed.compounded, ())
        comp = self.series(acts, compound={"2024-01-02"})
        self.assertEqual(comp.gross[0], R(99) / (R(100) * R(99, 100) * R(96, 100)))
        self.assertEqual(comp.dividend[0], R(100) - R(100) * R(99, 100) * R(96, 100))
        self.assertEqual(comp.compounded, ("2024-01-02",))
        self.assertNotEqual(summed.gross[0], comp.gross[0])
        # a single dividend is the same under either form
        one = [("2024-01-02", "Regular Cash", R(1))]
        self.assertEqual(self.series(one).gross, self.series(one, compound={"2024-01-02"}).gross)
        # two equal payments are two payments
        twice = [("2024-01-02", "Regular Cash", R(1)), ("2024-01-02", "Regular Cash", R(1))]
        self.assertEqual(self.series(twice).dividend[0], R(2))
        self.assertEqual(multi_dividend_dates(twice, self.DATES), {"2024-01-02"})
        self.assertEqual(multi_dividend_dates(one, self.DATES), set())

    def test_interim_and_final_are_cash(self):
        s = self.series([("2024-01-02", "Interim", R(1)), ("2024-01-03", "Final", R(2))])
        self.assertEqual(s.unhandled, [])
        self.assertEqual(s.dividend, [R(1), R(2)])

    def test_vendor_factor_covers_an_unmodelled_action(self):
        spin = [("2024-01-02", "Spinoff", None)]
        self.assertEqual(self.series(spin).unhandled, [("2024-01-02", "Spinoff")])
        f = [Factor("2024-01-02", R(4, 5), False)]
        s = self.series(spin, f, units=(1000000, 800000, 800000))
        self.assertEqual(s.unhandled, [])
        self.assertEqual(s.gross, [R(1), R(1)])              # 80 after a 0.8 factor on 100: unchanged
        self.assertEqual(s.vendor, [R(4, 5), R(1)])
        self.assertEqual(s.action_dates, ["2024-01-02"])
        # a factor with no action record still applies
        self.assertEqual(self.series([], f, units=(1000000, 800000, 800000)).gross[0], R(1))

    def test_share_change_factors(self):
        # a share-change factor on a modelled split date is the same event: not applied twice
        split = [("2024-01-02", "Stock Split", R(2))]
        dup = [Factor("2024-01-02", R(1, 2), True)]
        a = self.series(split, units=(1000000, 500000, 500000))
        b = self.series(split, dup, units=(1000000, 500000, 500000))
        self.assertEqual(a.gross, b.gross)
        self.assertEqual(b.vendor, [R(1), R(1)])
        # a spin-off on the same date as a split is a separate event and does apply
        both = dup + [Factor("2024-01-02", R(9, 10), False)]
        c = self.series(split, both, units=(1000000, 450000, 450000))
        self.assertEqual(c.gross[0], R(1))
        # a stock dividend known only from the factor table still restates earlier dividends
        acts = [("2024-01-02", "Regular Cash", R(1))]
        later = [Factor("2024-01-03", R(2, 3), True)]            # 3-for-2 on the next day
        d = self.series(acts, later, units=(1000000, 985000, 660000))
        self.assertEqual(d.dividend[0], R(3, 2))                 # reported per new share
        self.assertEqual(d.vendor[1], R(2, 3))

    def test_unresolvable_combinations_are_flagged(self):
        acts = [("2024-01-02", "Regular Cash", R(1))]
        s = self.series(acts, [Factor("2024-01-02", R(9, 10), False)])
        self.assertIn(("2024-01-02", "vendor factor and cash dividend on the same date"), s.unhandled)
        t = self.series([], [Factor("2024-01-06", R(9, 10), False)])
        self.assertEqual(t.unhandled, [])                        # outside the series: ignored
        with self.assertRaises(ValueError):
            self.series([("2024-01-02", "Regular Cash", R(100)), ("2024-01-02", "Special Cash", R(50))])

    def test_factor_file_and_point_in_time_panel(self):
        with tempfile.TemporaryDirectory() as d:
            full = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
            cal = {"A": full, "B": full[1:], "C": [full[0], full[2], full[3]], "D": full[:2]}
            rows = ["ticker,date,close"]
            adj = ["ticker,date,close"]
            for t, dates in cal.items():
                rows += [f"{t},{day},{100 + i}.0000" for i, day in enumerate(dates)]
                adj += [f"{t},{day},{100 + i}.0001" for i, day in enumerate(dates)]
            def w(name, text):
                with open(os.path.join(d, name), "w") as fh:
                    fh.write(text)
            w("unadjusted.csv", "\n".join(rows) + "\n")
            w("adjusted.csv", "\n".join(adj) + "\n")
            w("actions.csv", '"ticker","ex_date","type","amount"\n')
            w("factors.csv", '"ticker","date","factor","operator","flag"\n'
                             '"A","2020-05-05","2",1,3\n"A","2021-05-05","0.9",2,1\n')
            w("universe.csv", '"ticker","first_seen","last_seen","snapshots"\n'
                              '"A","2024-01-01","2024-01-03",2\n"B","2024-01-03","2024-01-03",1\n'
                              '"D","2024-01-01","2024-01-01",1\n')
            f = load_factors(os.path.join(d, "factors.csv"))["A"]
            self.assertEqual(f, [Factor("2020-05-05", R(1, 2), True), Factor("2021-05-05", R(9, 10), False)])
            self.assertEqual(load_factors(os.path.join(d, "missing.csv")), {})
            panel = point_in_time_panel(d)
            self.assertEqual(panel.dates, full)
            self.assertEqual(sorted(panel.series), ["A", "B", "D"])
            self.assertIn("gap", panel.excluded["C"])            # one close, then a gap
            self.assertEqual((panel.start["A"], panel.start["B"], panel.start["D"]), (0, 1, 0))
            self.assertTrue(panel.available("A", 0, 3))
            self.assertFalse(panel.available("B", 0, 2))
            self.assertTrue(panel.available("B", 1, 3))
            self.assertFalse(panel.available("D", 0, 2))          # stopped trading
            self.assertEqual(panel.snapshots, ["2024-01-01", "2024-01-03"])
            self.assertTrue(panel.member("A", "2024-01-02"))
            self.assertFalse(panel.member("B", "2024-01-02"))     # not yet known to be a member
            self.assertTrue(panel.member("B", "2024-01-03"))
            self.assertTrue(panel.member("D", "2024-01-02"))      # last known snapshot still lists it
            self.assertFalse(panel.member("D", "2024-01-04"))
            self.assertFalse(panel.member("A", "2023-12-31"))
            self.assertFalse(panel.member("Z", "2024-01-02"))

    def _panel_dir(self, d, adjusted_last="103.0001", gap=False, membership=None):
        full = ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]
        def w(name, text):
            with open(os.path.join(d, name), "w") as fh:
                fh.write(text)
        rows, adj = ["ticker,date,close"], ["ticker,date,close"]
        for t in ("A", "B"):
            for i, day in enumerate(full):
                if gap and t == "A" and i == 4:
                    continue
                rows.append(f"{t},{day},{100 + i}.0000")
                last = t == "A" and i == 5
                adj.append(f"{t},{day},{adjusted_last if last else f'{100 + i}.0001'}")
        w("unadjusted.csv", "\n".join(rows) + "\n")
        w("adjusted.csv", "\n".join(adj) + "\n")
        w("actions.csv", '"ticker","ex_date","type","amount"\n')
        w("universe.csv", '"ticker","first_seen","last_seen","snapshots"\n'
                          '"A","2024-01-01","2024-01-05",2\n"B","2024-01-01","2024-01-05",3\n')
        if membership:
            w("membership.csv", '"ticker","snapshot"\n' + "".join(f'"{t}","{s}"\n' for t, s in membership))
        return full

    def test_a_later_failure_or_gap_does_not_remove_earlier_dates(self):
        with tempfile.TemporaryDirectory() as d:
            self._panel_dir(d, adjusted_last="150.0000")          # A's last return will not reconcile
            p = point_in_time_panel(d)
            self.assertEqual(sorted(p.series), ["A", "B"])
            self.assertEqual(p.invalid, {"A": (4,)})
            self.assertTrue(p.available("A", 0, 4))               # earlier windows untouched
            self.assertFalse(p.available("A", 2, 5))
            self.assertTrue(p.available("B", 2, 5))
        with tempfile.TemporaryDirectory() as d:
            self._panel_dir(d, adjusted_last="105.0001", gap=True)
            p = point_in_time_panel(d)
            self.assertEqual(len(p.series["A"].dates), 4)         # kept up to the gap
            self.assertEqual(len(p.series["A"].gross), 3)
            self.assertTrue(p.available("A", 0, 3))
            self.assertFalse(p.available("A", 0, 4))

    def test_membership_gaps_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            self._panel_dir(d, adjusted_last="105.0001", membership=[
                ("A", "2024-01-01"), ("A", "2024-01-05"),         # A is out at the middle snapshot
                ("B", "2024-01-01"), ("B", "2024-01-03"), ("B", "2024-01-05")])
            p = point_in_time_panel(d)
            self.assertEqual(p.snapshots, ["2024-01-01", "2024-01-03", "2024-01-05"])
            self.assertTrue(p.member("A", "2024-01-02"))
            self.assertFalse(p.member("A", "2024-01-03"))
            self.assertFalse(p.member("A", "2024-01-04"))
            self.assertTrue(p.member("A", "2024-01-08"))
            self.assertTrue(p.member("B", "2024-01-04"))

    def test_a_sum_above_the_prior_close_falls_back_to_the_per_payment_form(self):
        acts = [("2024-01-02", "Regular Cash", R(60)), ("2024-01-02", "Special Cash", R(60))]
        s = build_series("X", ["2024-01-01", "2024-01-02"], [1000000, 160000], acts)
        self.assertEqual(s.gross, [R(1)])                         # 100 * 0.4 * 0.4 = 16
        self.assertEqual(s.compounded, ("2024-01-02",))
        with self.assertRaises(ValueError):
            build_series("X", ["2024-01-01", "2024-01-02"], [1000000, 160000],
                         [("2024-01-02", "Regular Cash", R(100))])


if __name__ == "__main__":
    unittest.main()
