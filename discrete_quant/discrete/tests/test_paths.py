import random
import unittest

from discrete_quant.discrete import (
    DIRECTIONAL, DISPLACEMENT, VIRTUAL, ClockSpec, DirectionalChangeClock,
    DisplacementClock, JointDisplacementClock, Ladder, LadderVersionError, Money,
    PathStats, Rational, StrictTypeError, UndefinedError, VirtualCrossingClock,
    event_spectrum, event_stream, log_coordinates, make_clock, money_coordinates,
    tick_coordinates,
)

R = Rational

# Section 06, Figure 1: three synthetic paths
PATH_A = list(range(9))                         # eight one-tick steps up
PATH_B = [0, 2, 0, 2, 0, 2, 0, 2, 0]            # eight two-tick moves, alternating
PATH_C = [0, 8]                                 # one eight-tick jump


def brute(path):
    """Path statistics straight from the definitions."""
    d = [b - a for a, b in zip(path, path[1:])]
    nz = [x for x in d if x]
    signs = [1 if x > 0 else -1 for x in nz]
    dd = ru = 0
    for i in range(len(path)):
        for j in range(i + 1, len(path)):
            dd = max(dd, path[i] - path[j])
            ru = max(ru, path[j] - path[i])
    return {
        "v1": sum(abs(x) for x in d), "v2": sum(x * x for x in d),
        "reversals": sum(a != b for a, b in zip(signs, signs[1:])),
        "nonzero": len(nz), "max_jump": max((abs(x) for x in d), default=0),
        "drawdown": dd, "runup": ru,
    }


class DocumentExampleTests(unittest.TestCase):
    def check(self, path, net, v1, v2, eff, rev, max_jump):
        s = PathStats.from_path(path)
        self.assertEqual((s.net_displacement, s.v1, s.v2, s.efficiency(), s.reversals, s.max_jump),
                         (net, v1, v2, eff, rev, max_jump))
        return s

    def test_figure_one_table(self):
        self.check(PATH_A, 8, 8, 8, 1, 0, 1)
        b = self.check(PATH_B, 0, 16, 32, 0, 7, 2)
        self.check(PATH_C, 8, 8, 64, 1, 0, 8)
        self.assertEqual(b.reversal_rate(), 1)
        self.assertEqual(PathStats.from_path(PATH_A).reversal_rate(), 0)

    def test_a_jump_is_not_a_run_of_single_ticks(self):
        a, c = PathStats.from_path(PATH_A), PathStats.from_path(PATH_C)
        self.assertEqual((a.net_displacement, a.v1), (c.net_displacement, c.v1))
        self.assertNotEqual(a.v2, c.v2)
        self.assertEqual(a.jump_histogram(), {1: 8})
        self.assertEqual(c.jump_histogram(), {8: 1})
        self.assertEqual(a.mean_square_jump(), 1)
        self.assertEqual(c.mean_square_jump(), 8)
        self.assertEqual((a.moves, c.moves), (8, 1))


class PathStatsTests(unittest.TestCase):
    def test_matches_definitions(self):
        rng = random.Random(71)
        for _ in range(300):
            n = rng.randint(1, 40)
            path = [rng.randint(-6, 6)]
            for _ in range(n - 1):
                path.append(path[-1] + rng.choice((0, 0, 1, -1, 2, -3, 7)))
            s, want = PathStats.from_path(path), brute(path)
            self.assertEqual((s.v1, s.v2, s.reversals, s.nonzero_moves, s.max_jump,
                              s.max_drawdown, s.max_runup),
                             (want["v1"], want["v2"], want["reversals"], want["nonzero"],
                              want["max_jump"], want["drawdown"], want["runup"]))
            self.assertEqual(s.up_moves + s.down_moves + s.zero_moves, n - 1)
            self.assertEqual(sum(s.visits.values()), n)
            self.assertEqual((s.peak, s.trough), (max(path), min(path)))
            self.assertEqual(sum(d * c for d, c in s.jumps.items()), s.net_displacement)
            if s.v1:
                self.assertTrue(0 <= s.efficiency() <= 1)
                self.assertTrue(s.v1 <= s.v2 <= s.max_jump * s.v1)

    def test_zero_moves_do_not_break_or_fake_reversals(self):
        s = PathStats.from_path([5, 6, 6, 6, 5, 5, 6])
        self.assertEqual((s.reversals, s.nonzero_moves, s.zero_moves), (2, 3, 3))
        self.assertEqual(s.reversal_rate(), 1)
        flat = PathStats.from_path([3, 3, 3])
        self.assertEqual((flat.v1, flat.zero_moves, flat.net_displacement), (0, 2, 0))
        for f in (flat.efficiency, flat.reversal_rate, flat.mean_square_jump):
            with self.assertRaises(UndefinedError):
                f()
        one_move = PathStats.from_path([1, 4])
        self.assertEqual(one_move.efficiency(), 1)
        with self.assertRaises(UndefinedError):
            one_move.reversal_rate()
        with self.assertRaises(UndefinedError):
            PathStats().net_displacement

    def test_concat_equals_single_pass_at_every_split(self):
        rng = random.Random(72)
        for _ in range(60):
            path = [0]
            for _ in range(rng.randint(1, 30)):
                path.append(path[-1] + rng.choice((0, 1, -1, 3, -2)))
            times = [0]
            for _ in path[1:]:
                times.append(times[-1] + rng.choice((0, 1, 5)))
            whole = PathStats.from_path(path, times)
            for cut in range(len(path) + 1):
                left = PathStats.from_path(path[:cut], times[:cut])
                right = PathStats.from_path(path[cut:], times[cut:])
                self.assertEqual(left.concat(right), whole, (path, cut))
            # three-way, associativity
            a, b = sorted(rng.sample(range(len(path) + 1), 2)) if len(path) > 1 else (0, 1)
            parts = [PathStats.from_path(path[i:j], times[i:j])
                     for i, j in ((0, a), (a, b), (b, len(path)))]
            self.assertEqual(parts[0].concat(parts[1]).concat(parts[2]), whole)
            self.assertEqual(parts[0].concat(parts[1].concat(parts[2])), whole)

    def test_dwell_time_is_attributed_to_the_state_being_left(self):
        s = PathStats.from_path([10, 11, 11, 10], [0, 4, 9, 10])
        self.assertEqual(dict(s.dwell), {10: 4, 11: 6})
        self.assertEqual(dict(s.visits), {10: 2, 11: 2})
        repeated = PathStats.from_path([1, 2, 3], [7, 7, 7])     # repeated timestamps
        self.assertEqual(sum(repeated.dwell.values()), 0)
        self.assertEqual(repeated.v1, 2)
        with self.assertRaises(ValueError):
            PathStats.from_path([1, 2], [5, 4])
        mixed = PathStats.from_path([1], [0])
        with self.assertRaises(ValueError):
            mixed.update(2)
        with self.assertRaises(ValueError):
            PathStats.from_path([1, 2], [0])

    def test_strict_inputs(self):
        for bad in (1.0, True, "1", R(1)):
            with self.assertRaises(StrictTypeError):
                PathStats().update(bad)
        with self.assertRaises(StrictTypeError):
            PathStats().update(1, 0.5)
        with self.assertRaises(StrictTypeError):
            PathStats().concat([1, 2])


class CoordinateTests(unittest.TestCase):
    def ladder(self, version="v1"):
        return Ladder(version, R(1, 100), "USD", [(1, 1), (100, 5)], base_index=1)

    def test_tick_and_money_paths_differ_across_a_band_boundary(self):
        lad = self.ladder()
        states = [lad.encode(Money.parse(p, R(1, 100), "USD"))
                  for p in ("0.98", "0.99", "1.00", "1.05", "1.10", "1.05")]
        ticks, money = tick_coordinates(states), money_coordinates(states)
        self.assertEqual(ticks, [98, 99, 100, 101, 102, 101])
        self.assertEqual(money, [98, 99, 100, 105, 110, 105])
        t, m = PathStats.from_path(ticks), PathStats.from_path(money)
        self.assertEqual((t.v1, t.v2, t.max_jump), (5, 5, 1))
        self.assertEqual((m.v1, m.v2, m.max_jump), (17, 77, 5))
        self.assertEqual(t.reversals, m.reversals)

    def test_a_ladder_change_is_not_a_move(self):
        a, b = self.ladder("v1"), self.ladder("v2")
        usd = lambda p: Money.parse(p, R(1, 100), "USD")
        with self.assertRaises(LadderVersionError):
            tick_coordinates([a.encode(usd("1.00")), b.encode(usd("1.05"))])
        with self.assertRaises(LadderVersionError):
            money_coordinates([a.encode(usd("1.00")), b.encode(usd("1.05"))])
        with self.assertRaises(StrictTypeError):
            tick_coordinates([100, 101])
        self.assertEqual(tick_coordinates([]), [])
        states = [a.encode(usd("1.00")), a.encode(usd("1.05"))]
        self.assertEqual(money_coordinates(iter(states)), [100, 105])     # iterators are not drained
        self.assertEqual(tick_coordinates(iter(states)), [100, 101])

    def test_log_coordinates_are_anchored(self):
        q = R(101, 100)
        prices = [R(100), R(101), R(10201, 100), R(100), R(99), R(50)]
        k = log_coordinates(prices, q)
        self.assertEqual(k[:5], [0, 1, 2, 0, -2])
        self.assertTrue(q ** k[5] <= R(1, 2) < q ** (k[5] + 1))
        self.assertEqual(log_coordinates([], q), [])
        for bad in ([R(0)], [R(-1)], [100], [1.0]):
            with self.assertRaises(StrictTypeError):
                log_coordinates(bad, q)


def run(clock, path, times=None):
    times = range(len(path)) if times is None else times
    out = []
    for t, k in zip(times, path):
        out.extend(clock.update(t, k))
    return out


class DisplacementClockTests(unittest.TestCase):
    def test_one_event_per_crossing_observation_with_full_size(self):
        events = run(DisplacementClock(3), [0, 1, 2, 3, 3, 1, -4, 20])
        self.assertEqual([(e.index, e.sign, e.size, e.elapsed) for e in events],
                         [(3, 1, 3, 3), (6, -1, -7, 3), (7, 1, 24, 1)])
        # a jump of many thresholds is still a single observed event
        self.assertEqual(len(run(DisplacementClock(1), PATH_C)), 1)
        self.assertEqual(len(run(DisplacementClock(1), PATH_A)), 8)

    def test_virtual_clock_emits_every_crossing_and_carries_the_residual(self):
        events = run(VirtualCrossingClock(3), [0, 1, 2, 3, 3, 1, -4, 20])
        self.assertEqual([(e.index, e.size) for e in events],
                         [(3, 3), (6, -3), (6, -3)] + [(7, 3)] * 7)
        self.assertEqual([e.elapsed for e in events][:4], [3, 3, 0, 1])
        self.assertEqual(len(run(VirtualCrossingClock(1), PATH_C)), 8)
        c = VirtualCrossingClock(5)
        self.assertEqual(len(run(c, [0, 7])), 1)
        self.assertEqual(c.open_displacement, 2)            # residual carried, anchor at 5
        self.assertEqual([e.size for e in c.update(2, 10)], [5])
        self.assertEqual(c.open_displacement, 0)

    def test_event_sizes_reconstruct_the_path(self):
        rng = random.Random(73)
        for kind, cls in ((DISPLACEMENT, DisplacementClock), (VIRTUAL, VirtualCrossingClock)):
            for _ in range(100):
                path = [rng.randint(-5, 5)]
                for _ in range(rng.randint(0, 60)):
                    path.append(path[-1] + rng.choice((0, 1, -1, 4, -6)))
                h = rng.randint(1, 5)
                clock = cls(h)
                events = run(clock, path)
                self.assertEqual(sum(e.size for e in events) + clock.open_displacement,
                                 path[-1] - path[0])
                self.assertLess(abs(clock.open_displacement), h)
                self.assertTrue(all(abs(e.size) >= h and e.sign * e.size > 0 for e in events))
                self.assertEqual(clock.events, len(events))
                self.assertEqual(clock.observations, len(path))
                self.assertEqual(events, list(event_stream(enumerate(path), ClockSpec(kind, h))))
                if kind == VIRTUAL:
                    self.assertTrue(all(abs(e.size) == h for e in events))

    def test_zero_moves_gaps_and_repeated_timestamps(self):
        flat = DisplacementClock(1)
        self.assertEqual(run(flat, [4, 4, 4, 4]), [])
        self.assertEqual((flat.observations, flat.events), (4, 0))
        gap = run(DisplacementClock(2), [0, 1, 3], times=[0, 10, 10**9])
        self.assertEqual([(e.time, e.elapsed) for e in gap], [(10**9, 10**9)])
        same = run(DisplacementClock(1), [0, 1, 2, 3], times=[5, 5, 5, 5])
        self.assertEqual([(e.index, e.elapsed) for e in same], [(1, 0), (2, 0), (3, 0)])
        with self.assertRaises(ValueError):
            run(DisplacementClock(1), [0, 1], times=[5, 4])

    def test_reset_does_not_emit_and_records_censoring(self):
        c = DisplacementClock(5)
        run(c, [0, 2, 4])
        self.assertEqual(c.open_displacement, 4)
        c.reset()
        self.assertEqual((c.resets, c.censored, c.open_displacement), (1, [4], 0))
        self.assertEqual(c.update(3, 104), [])        # an overnight gap is not an event
        self.assertEqual([e.size for e in c.update(4, 110)], [6])

    def test_sessions_in_event_stream(self):
        path = [(0, 100, "mon"), (1, 103, "mon"), (2, 200, "tue"), (3, 201, "tue"), (4, 204, "tue")]
        events = list(event_stream(path, ClockSpec(DISPLACEMENT, 3)))
        self.assertEqual([(e.index, e.size) for e in events], [(1, 3), (4, 4)])
        unsessioned = list(event_stream([(t, k) for t, k, _ in path], ClockSpec(DISPLACEMENT, 3)))
        self.assertEqual([e.size for e in unsessioned], [3, 97, 4])

    def test_invalid_specs_and_inputs(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                DisplacementClock(bad)
        with self.assertRaises(StrictTypeError):
            DisplacementClock(1.5)
        with self.assertRaises(StrictTypeError):
            DisplacementClock(1).update(0, 1.0)
        with self.assertRaises(StrictTypeError):
            DisplacementClock(1).update(0.0, 1)
        with self.assertRaises(ValueError):
            make_clock(ClockSpec("volume", 3))
        self.assertIsInstance(make_clock(ClockSpec(DIRECTIONAL, 2)), DirectionalChangeClock)


class DirectionalChangeTests(unittest.TestCase):
    def test_reversal_is_confirmed_late_and_stamped_at_confirmation(self):
        #        0   1   2   3   4   5   6   7   8
        path = [10, 12, 15, 14, 13, 12, 11, 16, 13]
        events = run(DirectionalChangeClock(3), path)
        first, second, third, fourth = events
        # the first trend is confirmed up once 3 above the low of 10
        self.assertEqual((first.index, first.sign, first.extreme, first.extreme_index, first.value),
                         (2, 1, 10, 0, 15))
        # the high of 15 (index 2) is only confirmed as a top at index 5
        self.assertEqual((second.index, second.sign, second.extreme, second.extreme_index,
                          second.value, second.excess),
                         (5, -1, 15, 2, 12, 0))
        self.assertGreater(second.time, second.extreme_time)
        # low of 11 (index 6), then a jump to 16 confirms with 2 to spare
        self.assertEqual((third.index, third.sign, third.extreme, third.extreme_index,
                          third.value, third.excess),
                         (7, 1, 11, 6, 16, 2))
        self.assertEqual(second.overshoot, 0)     # the up-trend topped at its own confirmation
        self.assertEqual(third.overshoot, 1)      # the down-trend ran 12 -> 11 after confirming
        # 16 -> 13 retraces exactly the threshold: the high of 16 is confirmed one step later
        self.assertEqual((fourth.index, fourth.sign, fourth.extreme, fourth.extreme_index,
                          fourth.excess, fourth.overshoot),
                         (8, -1, 16, 7, 0, 0))
        self.assertEqual([e.elapsed for e in events], [2, 3, 2, 1])

    def test_extreme_is_the_first_time_a_level_was_reached(self):
        events = run(DirectionalChangeClock(2), [0, 5, 5, 5, 3])
        self.assertEqual((events[-1].extreme, events[-1].extreme_index), (5, 1))

    def test_events_alternate_and_never_look_ahead(self):
        rng = random.Random(74)
        for _ in range(150):
            path = [0]
            for _ in range(rng.randint(1, 80)):
                path.append(path[-1] + rng.choice((1, -1, 0, 3, -4)))
            h = rng.randint(1, 6)
            events = run(DirectionalChangeClock(h), path)
            self.assertTrue(all(a.sign == -b.sign for a, b in zip(events, events[1:])))
            for e in events:
                self.assertLessEqual(e.extreme_index, e.index)
                self.assertEqual(path[e.index], e.value)
                self.assertEqual(path[e.extreme_index], e.extreme)
                self.assertEqual(e.sign * (e.value - e.extreme), h + e.excess)
                self.assertGreaterEqual(e.excess, 0)
            # causality: the events from any prefix are a prefix of the events
            for cut in (len(path) // 3, len(path) // 2):
                partial = run(DirectionalChangeClock(h), path[:cut])
                self.assertEqual(partial, events[:len(partial)])
            # between confirmations, the extreme really is the extreme of that stretch
            for prev, e in zip(events, events[1:]):
                stretch = path[prev.index:e.index + 1]
                self.assertEqual(e.extreme, max(stretch) if e.sign < 0 else min(stretch))

    def test_flat_path_and_reset(self):
        c = DirectionalChangeClock(2)
        self.assertEqual(run(c, [7, 7, 7, 8, 7, 8]), [])
        self.assertEqual(c.direction, 0)
        run(c, [10], times=[6])
        self.assertEqual(c.direction, 1)
        c.update(7, 9)
        self.assertEqual(c.open_displacement, -1)
        c.reset()
        self.assertEqual((c.direction, c.censored, c.open_displacement), (0, [-1], 0))
        self.assertEqual(c.update(8, 500), [])


class SpectrumAndJointTests(unittest.TestCase):
    def test_spectrum_counts_fall_with_threshold(self):
        rng = random.Random(75)
        k, path = 0, []
        for t in range(200_000):
            k += rng.choice((-1, 1))
            path.append((t, k))
        spectrum = event_spectrum(path, [1, 2, 4, 8, 16, 32])
        self.assertEqual(spectrum[1], len(path) - 1)
        counts = list(spectrum.values())
        self.assertTrue(all(a > b for a, b in zip(counts, counts[1:])))
        # diffusion benchmark: doubling the threshold roughly quarters the count
        for h in (2, 4, 8, 16):
            self.assertAlmostEqual(spectrum[h] / spectrum[2 * h], 4.0, delta=0.5)
        directional = event_spectrum(path, [2, 4, 8], DIRECTIONAL)
        self.assertTrue(directional[2] > directional[4] > directional[8] > 0)

    def test_joint_clock_reports_both_legs_over_one_interval(self):
        c = JointDisplacementClock(3, 10)
        xs = [0, 1, 3, 3, 4, 4, 5]
        ys = [0, 2, 5, 9, 12, 25, 26]
        events = []
        for t, (x, y) in enumerate(zip(xs, ys)):
            events.extend(c.update(t, x, y))
        self.assertEqual([(e.index, e.dx, e.dy, e.x_triggered, e.y_triggered) for e in events],
                         [(2, 3, 5, True, False), (5, 1, 20, False, True)])
        self.assertEqual(sum(e.dx for e in events) + c.open_displacement[0], xs[-1] - xs[0])
        self.assertEqual(sum(e.dy for e in events) + c.open_displacement[1], ys[-1] - ys[0])
        c.reset()
        self.assertEqual((c.censored, c.open_displacement), ([(1, 1)], (0, 0)))
        self.assertEqual(c.update(7, 900, 900), [])
        both = JointDisplacementClock(1, 1)
        both.update(0, 0, 0)
        (e,) = both.update(1, 2, -2)
        self.assertTrue(e.x_triggered and e.y_triggered)
        with self.assertRaises(StrictTypeError):
            both.update(2, 1.0, 0)
        with self.assertRaises(ValueError):
            both.update(0, 1, 1)
        with self.assertRaises(ValueError):
            JointDisplacementClock(0, 1)


class IncrementalLogStateTests(unittest.TestCase):
    def test_matches_the_direct_definition(self):
        import random
        from discrete_quant.discrete import Rational, log_coordinates, log_coordinates_from_returns, StrictTypeError
        rng = random.Random(3)
        for q in (Rational(1001, 1000), Rational(10001, 10000), Rational(3, 2)):
            for _ in range(4):
                gross = [Rational(rng.randint(900, 1100), rng.randint(900, 1100)) for _ in range(25)]
                gross += [Rational(1), q, Rational(1) / q, q * q, Rational(1, 3), Rational(7)]
                rng.shuffle(gross)
                level, levels = Rational(1), [Rational(1)]
                for g in gross:
                    level = level * g
                    levels.append(level)
                self.assertEqual(log_coordinates_from_returns(gross, q), log_coordinates(levels, q))
        q = Rational(11, 10)
        # exact grid points belong to the state they start: q^k is state k, on the way up and down
        self.assertEqual(log_coordinates_from_returns([q, q, Rational(1) / q, Rational(1) / (q * q * q)], q),
                         [0, 1, 2, 1, -2])
        self.assertEqual(log_coordinates_from_returns([], q), [0])
        # a grid so fine that the float logarithm of q cancels, and one beyond float range
        fine = Rational(2**60 + 1, 2**60)
        self.assertEqual(log_coordinates_from_returns([fine, fine, Rational(1) / fine], fine), [0, 1, 2, 1])
        finer = Rational(2**2000 + 1, 2**2000)
        self.assertEqual(log_coordinates_from_returns([finer], finer), [0, 1])
        huge = Rational(10**400, 1)
        self.assertEqual(log_coordinates_from_returns([huge], Rational(10)), [0, 400])
        with self.assertRaises(StrictTypeError):
            log_coordinates_from_returns([1.01], q)
        with self.assertRaises(StrictTypeError):
            log_coordinates_from_returns([Rational(0)], q)
        with self.assertRaises(ValueError):
            log_coordinates_from_returns([q], Rational(1))


if __name__ == "__main__":
    unittest.main()
