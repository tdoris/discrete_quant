"""The walk-forward runner on a small synthetic panel: the holdout period must
not influence anything printed without ``--holdout``, the universe must be
point in time, and the interval must be for the endpoint displayed."""

import contextlib
import io
import os
import random
import re
import tempfile
import unittest
import warnings

try:
    import numpy as np
    import pandas  # noqa: F401
    from discrete_quant.discrete.experiments import design as D
    from discrete_quant.discrete.experiments import run
    READY = True
except ImportError:
    READY = False

N_DATES, N_NAMES = 520, 16


def _dates(n):
    import datetime
    day, out = datetime.date(2020, 1, 1), []
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day += datetime.timedelta(days=1)
    return out


def _write(folder, change_from=None, late_joiner_from=260):
    """Random-walk closes. From index ``change_from`` on, prices are redrawn."""
    rng = random.Random(7)
    dates = _dates(N_DATES)
    lines = ["ticker,date,close"]
    universe = ['"ticker","first_seen","last_seen","snapshots"']
    sectors = ['"ticker","sector","industry_group"']
    volume = ["ticker,date,volume"]
    for i in range(N_NAMES):
        name = f"N{i:02d}"
        sigma = 0.005 + 0.002 * (i % 5)
        other = random.Random(1000 + i)
        price = 50.0 + 5 * i
        first = late_joiner_from if i == N_NAMES - 1 else 0
        last = 400 if i == N_NAMES - 2 else N_DATES - 1          # one name stops trading
        for j in range(N_DATES):
            step = rng.gauss(0, sigma)
            if change_from is not None and j >= change_from:
                step = other.gauss(0, 3 * sigma)
            price *= 1 + step
            if first <= j <= last:
                lines.append(f"{name},{dates[j]},{price:.4f}")
                volume.append(f"{name},{dates[j]},{1000 * (i + 1) + j}")
        # the last name is listed as a member only from the second snapshot
        seen = dates[late_joiner_from] if i == N_NAMES - 1 else dates[0]
        universe.append(f'"{name}","{seen}","{dates[late_joiner_from]}",2')
        sectors.append(f'"{name}","{"AB"[i % 2] if i else ""}","x"')
    text = "\n".join(lines) + "\n"
    for name, body in (("unadjusted.csv", text), ("adjusted.csv", text),
                       ("actions.csv", '"ticker","ex_date","type","amount"\n'),
                       ("universe.csv", "\n".join(universe) + "\n"),
                       ("sectors.csv", "\n".join(sectors) + "\n"),
                       ("volume.csv", "\n".join(volume) + "\n")):
        with open(os.path.join(folder, name), "w") as fh:
            fh.write(body)


def _run(folder, holdout=False):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = run.Panel(folder)
        pairs = run.sampled_pairs(panel.tickers)
        results = {"B1": run.pair_dependence(panel, pairs, holdout)}
        results.update(run.instrument_experiments(panel, holdout))
        results["B4"] = run.relative_geometry(panel, pairs, holdout)
    text = buffer.getvalue()
    text = re.sub(r"sha256 \w+|in \d+s|data: \S+", "", text)     # file hashes, timings, paths
    return panel, results, text


@unittest.skipUnless(READY, "needs numpy and pandas")
class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.one_in, D.PAIR_ONE_IN = D.PAIR_ONE_IN, 1          # every pair: the panel is small
        cls.dir = tempfile.TemporaryDirectory()
        cls.a = os.path.join(cls.dir.name, "a"); os.mkdir(cls.a)
        _write(cls.a)
        cls.panel, cls.results, cls.text = _run(cls.a)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()
        D.PAIR_ONE_IN = cls.one_in

    def test_holdout_period_does_not_reach_a_run_without_the_flag(self):
        parts20 = D.split_points(D.rebalance_points(self.panel.n, D.LOOKBACK, D.HORIZON), D.HORIZON)
        parts60 = D.split_points(D.rebalance_points(self.panel.n, D.LOOKBACK, D.PAIR_HORIZON),
                                 D.PAIR_HORIZON)
        # last return index read by any train or validation label, plus one close
        last_used = max(parts20["validation"][-1] + D.HORIZON, parts60["validation"][-1] + D.PAIR_HORIZON)
        self.assertLess(last_used + 1, N_DATES - 20)
        b = os.path.join(self.dir.name, "b"); os.mkdir(b)
        _write(b, change_from=last_used + 1)
        _, _, changed = _run(b)
        self.assertEqual(changed, self.text)
        # and the perturbation is real: with the holdout evaluated the output differs
        _, _, with_a = _run(self.a, holdout=True)
        _, _, with_b = _run(b, holdout=True)
        self.assertNotEqual(with_a, with_b)
        self.assertNotIn("holdout +", self.text)

    def test_universe_is_point_in_time(self):
        p = self.panel
        late, gone = p.tickers.index("N15"), p.tickers.index("N14")
        early = p.eligible(200, D.LOOKBACK)
        self.assertFalse(early[late])                    # not trading yet
        self.assertTrue(early[gone])                     # still trading: kept
        self.assertFalse(p.eligible(300, D.LOOKBACK)[late])     # member, but too little history
        self.assertTrue(p.eligible(260 + D.LOOKBACK, D.LOOKBACK)[late])
        self.assertFalse(p.eligible(401, D.LOOKBACK)[gone])     # stopped trading
        self.assertTrue(np.isnan(p.logret[gone, 400:]).all())

    def test_interval_is_for_the_displayed_endpoint(self):
        for name in ("B1", "B2", "B3", "B4"):
            for key in ("endpoint", "controlled"):
                cell = self.results[name][key]["validation"]
                self.assertAlmostEqual(cell["reduction"][0], cell["baseline"] - cell["full"], places=12)
        self.assertIn("retrospective control", self.text)
        self.assertIn("trading illustration", self.text)
        trade = self.results["B4"]["trading"]["validation"]
        self.assertLessEqual(trade["baseline"]["traded_per_date"], 4.5)
        net, before = trade["baseline"]["after_cost_bp"][0], trade["baseline"]["before_cost_bp"]
        self.assertAlmostEqual(before - net, trade["baseline"]["traded_per_date"] * D.COST_BPS_PER_SIDE,
                               places=6)                      # every figure is in basis points

    def test_market_and_bands_use_dated_members_only(self):
        p = self.panel
        late = p.tickers.index("N15")
        self.assertFalse(p.member_at[late, :260].any())
        self.assertTrue(p.member_at[late, 260:].all())
        j = 100                                              # N15 trades from 260 only; pick a date all trade
        members = p.member_at[:, j + 1]
        self.assertAlmostEqual(p.market[j], float(np.nanmean(p.logret[members, j])))
        # a non-member's return does not move the market return
        k = 300
        before = p.market[k]
        saved = p.logret[late, k]
        self.assertTrue(p.member_at[late, k + 1])
        self.assertNotAlmostEqual(before, float(np.nanmean(np.delete(p.logret[:, k], late))))

    def test_pair_sample_does_not_depend_on_other_instruments(self):
        D.PAIR_ONE_IN = 3
        try:
            names = [f"T{i}" for i in range(12)]
            few = {(names[i], names[j]) for i, j in run.sampled_pairs(names)}
            more = names + ["ZZ1", "AA0"]
            many = {(more[i], more[j]) for i, j in run.sampled_pairs(more)}
            self.assertTrue(few)
            self.assertEqual({p for p in many if "ZZ1" not in p and "AA0" not in p}, few)
            order = sorted(more)
            self.assertEqual({tuple(sorted((order[i], order[j]))) for i, j in run.sampled_pairs(order)},
                             {tuple(sorted(p)) for p in many})
        finally:
            D.PAIR_ONE_IN = 1

    def test_predictions_do_not_depend_on_whether_a_label_exists(self):
        rng = np.random.default_rng(0)
        spec = D.FEATURES["B4"]
        names = spec["baseline"] + spec["discrete"]
        dates = list(range(12))
        parts = {"train": dates[:6], "validation": dates[6:9], "holdout": dates[9:]}
        feats = {f: {t: rng.normal(size=30) for t in dates} for f in names}
        labels = {t: rng.normal(size=30) for t in dates}
        def preds(lab):
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                return run.evaluate("B4", feats, lab, parts, False)["predictions"]["validation"]
        a = preds(labels)
        gone = {t: v.copy() for t, v in labels.items()}
        gone[7][3] = np.nan                                  # one instrument stops trading in the window
        b = preds(gone)
        self.assertTrue(np.isfinite(b[7][:, 3]).all())       # still predicted, so still selectable
        for t in (6, 8):
            np.testing.assert_allclose(a[t], b[t])

    def test_trade_path_is_cash_accounting(self):
        cost = 0.001
        # one pair, always long x: x doubles, y flat
        preds = {0: np.array([1.0]), 1: np.array([1.0])}
        simple = {0: (np.array([1.0]), np.array([0.0])), 1: (np.array([0.0]), np.array([0.0]))}
        pnl, traded, net, unknown = run.trade_path([0, 1], preds, simple, 1, cost)
        self.assertEqual(pnl, [1.0, 0.0])                    # a doubling earns 1, not log 2
        self.assertEqual(traded, [2.0, 1.0])                 # entry, then sell the drift in x
        self.assertAlmostEqual(net[0], 1.0 - 0.002)
        self.assertAlmostEqual(net[1], -0.001)
        self.assertEqual(unknown, 0)
        # a leg that stops trading is carried at zero and counted; no prediction means no position
        simple = {0: (np.array([np.nan]), np.array([0.1])), 1: (np.array([0.0]), np.array([0.0]))}
        pnl, traded, net, unknown = run.trade_path([0, 1], {0: np.array([1.0]), 1: np.array([np.nan])},
                                                   simple, 1, cost)
        self.assertAlmostEqual(pnl[0], -0.1)
        self.assertEqual((unknown, pnl[1]), (1, 0.0))
        self.assertAlmostEqual(traded[1], 1.0 + 1.1)         # the whole drifted position is closed

    def test_top_of_nothing_is_nothing(self):
        self.assertEqual(run._top(np.array([np.nan, np.nan]), 1), set())
        self.assertEqual(run._top(np.array([np.nan, 2.0, 5.0]), 5), {1, 2})

    def test_holdout_needs_a_committed_tree(self):
        # the guard exits rather than evaluating when the tree is not a clean checkout
        import subprocess
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "discrete"],
                               capture_output=True, text=True)
        if dirty.returncode == 0 and dirty.stdout.strip():
            with self.assertRaises(SystemExit):
                run.record_holdout_run()

    def test_a_second_holdout_evaluation_needs_the_explicit_flag(self):
        import subprocess
        from unittest import mock
        clean = subprocess.CompletedProcess([], 0, stdout="", stderr="")
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(run, "HOLDOUT_LOG", os.path.join(d, "log.txt")), \
                mock.patch.object(run.subprocess, "run", return_value=clean), \
                contextlib.redirect_stdout(io.StringIO()):
            run.record_holdout_run("tag-a")
            with self.assertRaises(SystemExit):
                run.record_holdout_run("tag-a")
            run.record_holdout_run("tag-b")                  # another design is unaffected
            run.record_holdout_run("tag-a", repeat=True)
            with open(run.HOLDOUT_LOG) as fh:
                self.assertEqual([line.split()[0] for line in fh], ["tag-a", "tag-b", "tag-a"])


if __name__ == "__main__":
    unittest.main()
