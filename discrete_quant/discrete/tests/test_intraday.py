"""Intraday loader and the intraday experiment's bucket features, on a small
synthetic tape."""

import gzip
import os
import tempfile
import unittest

try:
    import numpy as np
    import pandas as pd
    from discrete_quant.discrete.experiments import intraday_design as I
    from discrete_quant.discrete.experiments.intraday_run import bucket_features, design_rows
    from discrete_quant.discrete.intraday import (
        load_quotes, load_session, session_files, tick_path, us_equity_registry,
    )
    READY = True
except ImportError:
    READY = False

DAY = "2026-11-18"


def _write(folder, ticker, rows, quotes):
    with gzip.open(os.path.join(folder, f"trades_{ticker}_{DAY}.csv.gz"), "wt") as fh:
        fh.write("time,price,size,cond\n" + "".join(f"{t},{p},{n},{c}\n" for t, p, n, c in rows))
    with gzip.open(os.path.join(folder, f"quotes_{ticker}_{DAY}.csv.gz"), "wt") as fh:
        fh.write("time,bid,ask\n" + "".join(f"{t},{b},{a}\n" for t, b, a in quotes))


@unittest.skipUnless(READY, "needs numpy and pandas")
class IntradayTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.open = int(pd.Timestamp(f"{DAY} 09:30", tz="America/New_York").timestamp())
        o = self.open
        rows = [(o, "10.0000", 100, ""), (o + 5, "10.0100", 100, "R6"), (o + 9, "10.0050", 50, ""),
                (o + 10, "10.5000", 1, "R6 OL"),              # odd lot: not eligible
                (o + 70, "10.0300", 100, ""), (o + 130, "10.0200", 100, ""),
                (o + 190, "10.0200", 100, ""), (o + 1900, "10.0400", 100, ""),
                (o + 1960, "10.0500", 100, "")]
        quotes = [(o + 60 * k, "10.0000", "10.0100") for k in range(40)]
        _write(self.dir.name, "X", rows, quotes)
        self.path = session_files(self.dir.name)["X", DAY]

    def tearDown(self):
        self.dir.cleanup()

    def test_loader_keeps_exact_units_and_separates_sub_penny_prints(self):
        s = load_session(self.path, "X", DAY)
        self.assertEqual((s.prints, s.eligible, s.open_time), (9, 8, self.open))
        self.assertEqual(s.units.tolist(), [100000, 100100, 100050, 100300, 100200, 100200, 100400, 100500])
        self.assertEqual(s.on_ladder.tolist(), [True, True, False, True, True, True, True, True])
        times, ticks = tick_path(s)
        self.assertEqual(len(ticks), 7)
        self.assertEqual((ticks - ticks[0]).tolist(), [0, 1, 3, 2, 2, 4, 5])      # one cent per tick
        registry = us_equity_registry(DAY)
        self.assertEqual(tick_path(s, registry)[1].tolist(), ticks.tolist())

    def test_prices_must_be_four_place_decimal_strings(self):
        bad = os.path.join(self.dir.name, f"trades_Y_{DAY}.csv.gz")
        with gzip.open(bad, "wt") as fh:
            fh.write("time,price,size,cond\n1,10.01,100,\n")
        with self.assertRaises(ValueError):
            load_session(bad, "Y", DAY)
        back = os.path.join(self.dir.name, f"trades_Z_{DAY}.csv.gz")
        with gzip.open(back, "wt") as fh:
            fh.write("time,price,size,cond\n5,10.0100,100,\n4,10.0100,100,\n")
        with self.assertRaises(ValueError):
            load_session(back, "Z", DAY)

    def test_bucket_features(self):
        registry = us_equity_registry(DAY)
        s = load_session(self.path, "X", DAY, registry)
        rows = bucket_features(s, load_quotes(self.path.replace("trades_", "quotes_")), registry)
        self.assertEqual(len(rows), I.BUCKETS)
        first, second, third = rows[0], rows[1], rows[2]
        self.assertAlmostEqual(first["log_prints"], np.log(6))
        # on-ladder path in the first bucket, in ticks from its start: 0 1 3 2 2
        self.assertAlmostEqual(first["log_v1"], np.log(4))
        self.assertAlmostEqual(first["log_v2"], np.log(1 + 4 + 1))
        self.assertAlmostEqual(first["zero_move_share"], 0.25)
        self.assertAlmostEqual(first["reversal_rate"], 0.5)           # up up down: one reversal of two
        self.assertAlmostEqual(first["log_displacement_events_2"], np.log1p(1))
        self.assertAlmostEqual(first["log_spread"], np.log(0.01 / 10.005))
        # one-minute closes: 10.00 (first print), 10.005, 10.03, 10.02, 10.02, ...
        closes = np.log([10.0, 10.005, 10.03, 10.02, 10.02])
        self.assertAlmostEqual(first["log_rv_1min"], 0.5 * np.log((np.diff(closes) ** 2).sum()))
        self.assertTrue(np.isfinite(second["log_v1"]))
        self.assertTrue(np.isnan(third["log_rv_1min"]) and np.isnan(third["log_v1"]))

    def test_design_rows_use_earlier_days_only(self):
        tickers, days = I.TICKERS, ["d1", "d2", "d3"]
        def day_rows(level):
            return [{**{f: 1.0 for f in I.BASELINE + I.DISCRETE}, "log_price": 2.0,
                     "log_rv_1min": level + b} for b in range(I.BUCKETS)]
        buckets = {(t, d): day_rows(10.0 * (j + 1)) for t in tickers for j, d in enumerate(days)}
        rows = design_rows(buckets, days[1:])
        base, disc, ctrl, y, ok = rows["d2"]
        self.assertEqual(len(y), len(tickers) * (I.BUCKETS - 1))
        self.assertEqual(ctrl[0, 0], 11.0)                 # d1's value for the label bucket
        self.assertEqual(y[0], 21.0)
        self.assertEqual(rows["d3"][2][0, 0], (11.0 + 21.0) / 2)
        changed = dict(buckets)
        changed.update({(t, "d3"): day_rows(999.0) for t in tickers})
        again = design_rows(changed, ["d2"])["d2"]
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(again, rows["d2"])))
        self.assertEqual(I.partitions([f"{k:02d}" for k in range(20)])["holdout"],
                         ["15", "16", "17", "18", "19"])
        with self.assertRaises(ValueError):
            I.partitions(["a"])


@unittest.skipUnless(READY, "needs numpy and pandas")
class SessionBoundaryTests(unittest.TestCase):
    def test_early_close_ends_the_session(self):
        from discrete_quant.discrete.intraday import session_bounds
        day = "2026-11-27"                                   # closes at 13:00 New York
        o, c = session_bounds(day)
        self.assertEqual(c - o, 3 * 3600 + 1800)
        self.assertEqual(session_bounds("2026-11-18")[1] - session_bounds("2026-11-18")[0], 23400)
        with tempfile.TemporaryDirectory() as d:
            rows = [(o - 5, "10.0000", 100, ""), (o, "10.0000", 100, ""), (o + 60, "10.0100", 100, ""),
                    (c - 1, "10.0200", 100, ""), (c, "10.0300", 100, ""), (c + 4000, "10.0900", 100, ""),
                    (c + 4100, "10.0500", 100, "")]
            quotes = [(o + 60 * k, "10.0000", "10.0100") for k in range(390)]
            with gzip.open(os.path.join(d, f"trades_X_{day}.csv.gz"), "wt") as fh:
                fh.write("time,price,size,cond\n" + "".join(f"{t},{p},{n},{k}\n" for t, p, n, k in rows))
            with gzip.open(os.path.join(d, f"quotes_X_{day}.csv.gz"), "wt") as fh:
                fh.write("time,bid,ask\n" + "".join(f"{t},{b},{a}\n" for t, b, a in quotes))
            path = session_files(d)["X", day]
            registry = us_equity_registry(day)
            s = load_session(path, "X", day, registry)
            self.assertEqual((s.prints, s.eligible, s.close_time), (3, 3, c))
            self.assertEqual(s.units.tolist(), [100000, 100100, 100200])
            q = load_quotes(path.replace("trades_", "quotes_"), day)
            self.assertEqual(len(q[0]), 210)
            buckets = bucket_features(s, q, registry)
            self.assertTrue(np.isfinite(buckets[0]["log_rv_1min"]))
            for b in buckets[7:]:                            # 13:00 onwards: no session, no features
                self.assertTrue(all(np.isnan(v) for v in b.values()))

    def test_markov_orders_are_scored_on_the_same_moves(self):
        from discrete_quant.discrete.real_intraday import ORDERS, direction_counts
        moves = np.array([1, -1, 0, 1, 1, -1, 1, -1, -1, 1])
        totals = {order: int(direction_counts(moves, order).sum()) for order in ORDERS}
        self.assertEqual(set(totals.values()), {9 - max(ORDERS)})
        # order 1 by hand on the scored suffix: directions 1 0 1 1 0 1 0 0 1, targets from index 3
        self.assertEqual(direction_counts(moves, 1).tolist(), [[1, 2], [2, 1]])
        self.assertEqual(len(direction_counts(np.array([1, -1]), 2)), 0)


if __name__ == "__main__":
    unittest.main()
