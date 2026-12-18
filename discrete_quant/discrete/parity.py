"""A1 arithmetic parity: float64 baselines against the exact core.

Two separate questions, kept separate:

1. Arithmetic error. Feed the SAME integer observations to the exact
   accumulator and to each float64 algorithm. Any difference is roundoff.
   (``compare_on_integers``)

2. Representation error. Start from integer prices. The truth is the exact
   moments of the exact rational returns. Compare against (a) float64 returns
   through a stable float algorithm and (b) integer moments of returns
   quantised at scale S. (``returns_study``)

3. Order dependence. Fix the data and change only the order of work: row
   order, partitioning and merge order. (``reordering_study``)

Errors are measured exactly: a float is converted to the rational it actually
represents and subtracted from the exact value (or from a certified bracket
when the exact value is irrational). Only the final error magnitudes are
turned into floats, for display.

Run ``python3 -m discrete_quant.discrete.parity`` from the repository root for the report.
"""

import random
import time
from fractions import Fraction
from math import isfinite
from typing import NamedTuple

from . import baselines
from .moments import Moments, RationalMoments, correlation_above
from .rational import Rational
from .returns import quantise_return

BRACKET = 10**40
THRESHOLDS = tuple(Rational(a, 100) for a in (-90, -50, 0, 25, 50, 70, 80, 90, 95, 99))


# -- exact error measurement -------------------------------------------------

def _abs_err(value, exact):
    """|value - exact| as a float; inf if the float value is nan/inf."""
    if not isfinite(value):
        return float("inf")
    return float(abs(Fraction(value) - exact.as_fraction()))


def _rel_err(value, exact):
    if not isfinite(value):
        return float("inf")
    diff = abs(Fraction(value) - exact.as_fraction())
    return float(diff / abs(exact.as_fraction())) if exact != 0 else float(diff)


def _radical_err(value, radical):
    """|value - radical| to within 1/BRACKET, via a certified bracket."""
    if not isfinite(value):
        return float("inf")
    lo, _ = radical.bracket(BRACKET)
    return float(abs(Fraction(value) - lo.as_fraction()))


def _radical_rel_err(value, radical):
    if not isfinite(value):
        return float("inf")
    lo, _ = radical.bracket(BRACKET)
    return float(abs(Fraction(value) - lo.as_fraction()) / lo.as_fraction())


# -- 1. arithmetic error on identical integer inputs -------------------------

class IntegerParity(NamedTuple):
    var_rel_err: float        # worse of x and y
    cov_rel_err: float
    corr_abs_err: float
    disagreements: int        # threshold decisions differing from exact
    decisions: int


def compare_on_integers(xs, ys, thresholds=THRESHOLDS):
    """Per-algorithm error against exact ``Moments`` on the same integers.

    Inputs must satisfy |x| < 2**53 so that int -> float64 is itself exact and
    the comparison isolates the arithmetic.
    """
    if any(abs(v) >= 2**53 for v in xs) or any(abs(v) >= 2**53 for v in ys):
        raise ValueError("inputs must be exactly representable in float64")
    m = Moments.from_pairs(xs, ys)
    rho = m.correlation()
    exact_decisions = [correlation_above(m, t) for t in thresholds]
    out = {}
    for name, algo in baselines.ALGORITHMS.items():
        f = algo(xs, ys)
        float_decisions = [f.corr > t.to_float() for t in thresholds]
        out[name] = IntegerParity(
            var_rel_err=max(_rel_err(f.var_x, m.variance_x()),
                            _rel_err(f.var_y, m.variance_y())),
            cov_rel_err=_rel_err(f.cov, m.covariance()),
            corr_abs_err=_radical_err(f.corr, rho),
            disagreements=sum(a != b for a, b in zip(exact_decisions, float_decisions)),
            decisions=len(thresholds),
        )
    return out


# -- 2. representation error starting from integer prices --------------------

class ReturnsParity(NamedTuple):
    vol_rel_err: float        # worse of x and y
    corr_abs_err: float


def returns_study(px, py, scales=(10**4, 10**6, 10**8)):
    """Float64 returns and quantised integer returns against exact rational
    returns, from integer price series ``px``, ``py`` (quantum units).

    Float returns are formed two ways, because the choice matters: ``b/a - 1``
    cancels after rounding the ratio, ``(b - a)/a`` subtracts first, which is
    exact for integer prices below 2**53. A variant whose correlation is
    undefined (quantisation can round every return to the same value) is
    reported as ``None``.
    """
    rx = [Rational(b - a, a) for a, b in zip(px, px[1:])]
    ry = [Rational(b - a, a) for a, b in zip(py, py[1:])]
    truth = RationalMoments.from_pairs(rx, ry)
    vol_x, vol_y, rho = truth.volatility_x(), truth.volatility_y(), truth.correlation()

    out = {}
    forms = {
        "b/a-1": lambda p: [b / a - 1.0 for a, b in zip(p, p[1:])],
        "(b-a)/a": lambda p: [(float(b) - float(a)) / float(a) for a, b in zip(p, p[1:])],
    }
    for form, make in forms.items():
        fx, fy = make(px), make(py)
        for name in baselines.STABLE:
            f = baselines.ALGORITHMS[name](fx, fy)
            out[f"float64 {name} {form}"] = ReturnsParity(
                max(_radical_rel_err(f.var_x ** 0.5, vol_x), _radical_rel_err(f.var_y ** 0.5, vol_y)),
                _radical_err(f.corr, rho),
            )
    tlo_x, _ = vol_x.bracket(BRACKET)
    tlo_y, _ = vol_y.bracket(BRACKET)
    trho, _ = rho.bracket(BRACKET)
    for s in scales:
        label = f"quantised S=1e{len(str(s)) - 1}"
        m = Moments.from_pairs([quantise_return(r, s).value for r in rx],
                               [quantise_return(r, s).value for r in ry])
        if not m.correlation_defined:
            out[label] = None
            continue
        # the quantised result is itself exact; its distance from truth is pure
        # quantisation error, measured through certified brackets
        qlo_x, _ = m.volatility_x(s).bracket(BRACKET)
        qlo_y, _ = m.volatility_y(s).bracket(BRACKET)
        qrho, _ = m.correlation().bracket(BRACKET)
        out[label] = ReturnsParity(
            max(abs(qlo_x - tlo_x) / tlo_x, abs(qlo_y - tlo_y) / tlo_y).to_float(),
            abs(qrho - trho).to_float(),
        )
    return out


# -- synthetic stress scenarios (integer generators, seeded) -----------------

def scenario_daily_returns(rng, n=250):
    """Correlated daily returns at scale 1e6 (units of 0.01bp)."""
    xs, ys = [], []
    for _ in range(n):
        common = rng.randint(-15000, 15000)
        xs.append(common + rng.randint(-10000, 10000))
        ys.append(common + rng.randint(-10000, 10000))
    return xs, ys


def scenario_large_offset(rng, n=250):
    """Price levels: mean ~1e9 quantum units, moves of a few hundred."""
    x = y = 10**9
    xs, ys = [], []
    for _ in range(n):
        common = rng.randint(-300, 300)
        x += common + rng.randint(-200, 200)
        y += common + rng.randint(-200, 200)
        xs.append(x)
        ys.append(y)
    return xs, ys


def scenario_extreme_offset(rng, n=250):
    """Mean ~1e15 with single-digit variation: at the edge of float64."""
    xs = [10**15 + rng.randint(-4, 4) for _ in range(n)]
    ys = [x + rng.randint(-2, 2) for x in xs]
    return xs, ys


def scenario_sparse_ticks(rng, n=250):
    """Low-activity instrument: mostly unchanged, occasional one-tick moves."""
    xs = [rng.choice((0,) * 8 + (-1, 1)) for _ in range(n)]
    ys = [x if rng.random() < 0.7 else rng.choice((0,) * 8 + (-1, 1)) for x in xs]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        xs[0], ys[0], xs[1], ys[1] = 1, 1, -1, -1
    return xs, ys


def scenario_near_perfect(rng, n=250):
    """Two share classes: y tracks x with tiny noise, rho just below 1."""
    xs = [rng.randint(-30000, 30000) for _ in range(n)]
    ys = [x + rng.randint(-3, 3) for x in xs]
    return xs, ys


def scenario_knife_edge(rng, n=252):
    """Correlation is EXACTLY 4/5 by construction, with random scale and
    offset. The strict predicate rho > 4/5 is false; a float result can land
    on either side."""
    u = (1, -1, 1, -1)
    v = (1, 1, -1, -1)
    a, b = rng.randint(1, 10**6), rng.randint(1, 10**6)
    cx, cy = rng.randint(-10**9, 10**9), rng.randint(-10**9, 10**9)
    xs, ys = [], []
    for _ in range(n // 4):
        for ui, vi in zip(u, v):
            xs.append(a * ui + cx)
            ys.append(b * (4 * ui + 3 * vi) + cy)
    return xs, ys


SCENARIOS = {
    "daily returns": scenario_daily_returns,
    "large offset (1e9)": scenario_large_offset,
    "extreme offset (1e15)": scenario_extreme_offset,
    "sparse ticks": scenario_sparse_ticks,
    "near-perfect corr": scenario_near_perfect,
    "knife edge rho=4/5": scenario_knife_edge,
}


def synthetic_price_pair(rng, n=253, start=(10000, 4000)):
    """Two correlated integer price paths (quantum units), strictly positive."""
    px, py = [start[0]], [start[1]]
    for _ in range(n - 1):
        common = rng.randint(-150, 150)  # basis points
        px.append(max(100, px[-1] + px[-1] * (common + rng.randint(-120, 120)) // 10000))
        py.append(max(100, py[-1] + py[-1] * (common + rng.randint(-120, 120)) // 10000))
    return px, py


# -- 3. order dependence ------------------------------------------------------

class OrderSensitivity(NamedTuple):
    distinct: int             # distinct correlation results (bit patterns)
    runs: int
    corr_spread: float        # max - min correlation across runs
    var_rel_spread: float     # (max - min) / min of var_x across runs
    decision_flips: int       # thresholds whose decision is not unanimous


def reordering_study(xs, ys, rng, runs=50, thresholds=THRESHOLDS):
    """How much each computation moves when only the ORDER of work changes.

    The data set is fixed. Each run either permutes the rows (single-pass
    algorithms) or picks a new partition and block order (``partitioned``, a
    float map-reduce; and the exact accumulator merged the same way). The
    mathematical answer is identical in every run.
    """
    n = len(xs)
    rows = list(zip(xs, ys))
    corr = {name: [] for name in (*baselines.ALGORITHMS, "partitioned")}
    var = {name: [] for name in corr}
    exact = set()
    for _ in range(runs):
        rng.shuffle(rows)
        px, py = zip(*rows)
        for name, algo in baselines.ALGORITHMS.items():
            f = algo(px, py)
            corr[name].append(f.corr)
            var[name].append(f.var_x)
        cuts = sorted(rng.sample(range(1, n), min(n - 1, rng.randint(1, 16))))
        order = list(range(len(cuts) + 1))
        rng.shuffle(order)
        f = baselines.partitioned(xs, ys, cuts, order)
        corr["partitioned"].append(f.corr)
        var["partitioned"].append(f.var_x)
        bounds = list(zip([0, *cuts], [*cuts, n]))
        merged = Moments()
        for i in order:
            a, b = bounds[i]
            merged.merge(Moments.from_pairs(xs[a:b], ys[a:b]))
        shuffled = Moments.from_pairs(px, py)
        exact.add(merged._key())
        exact.add(shuffled._key())
    out = {}
    for name in corr:
        cs, vs = corr[name], var[name]
        finite = all(isfinite(c) for c in cs) and all(isfinite(v) and v > 0 for v in vs)
        flips = sum(len({c > t.to_float() for c in cs}) > 1 for t in thresholds)
        out[f"float64 {name}"] = OrderSensitivity(
            distinct=len({repr(c) for c in cs}),
            runs=runs,
            corr_spread=max(cs) - min(cs) if finite else float("inf"),
            var_rel_spread=(max(vs) - min(vs)) / min(vs) if finite else float("inf"),
            decision_flips=flips,
        )
    # every reordered and repartitioned state is compared with the reference
    # computed once in natural order; the spreads below are zero only if all
    # of them are identical to it
    exact.add(Moments.from_pairs(xs, ys)._key())
    if len(exact) == 1:
        out["exact Moments"] = OrderSensitivity(1, runs, 0.0, 0.0, 0)
    else:  # would be a defect in the exact core
        out["exact Moments"] = OrderSensitivity(len(exact), runs, float("nan"), float("nan"), -1)
    return out


def run_reordering(seed=20261219, runs=50):
    out = {}
    for i, label in enumerate(("daily returns", "large offset (1e9)", "knife edge rho=4/5")):
        rng = random.Random(seed + i)
        xs, ys = SCENARIOS[label](rng)
        out[label] = reordering_study(xs, ys, rng, runs)
    return out


# -- report ------------------------------------------------------------------

def run_scenarios(trials=200, seed=20261217):
    """Worst-case error and total threshold disagreements per scenario."""
    results = {}
    for s_index, (label, gen) in enumerate(SCENARIOS.items()):
        rng = random.Random(seed + s_index)
        agg = {name: [0.0, 0.0, 0.0, 0, 0] for name in baselines.ALGORITHMS}
        for _ in range(trials):
            xs, ys = gen(rng)
            for name, p in compare_on_integers(xs, ys).items():
                a = agg[name]
                a[0] = max(a[0], p.var_rel_err)
                a[1] = max(a[1], p.cov_rel_err)
                a[2] = max(a[2], p.corr_abs_err)
                a[3] += p.disagreements
                a[4] += p.decisions
        results[label] = {name: IntegerParity(*a) for name, a in agg.items()}
    return results


def run_returns_study(trials=50, seed=20261218):
    rng = random.Random(seed)
    worst, undefined = {}, {}
    for _ in range(trials):
        px, py = synthetic_price_pair(rng)
        for name, p in returns_study(px, py).items():
            if p is None:
                undefined[name] = undefined.get(name, 0) + 1
                continue
            w = worst.get(name, ReturnsParity(0.0, 0.0))
            worst[name] = ReturnsParity(max(w.vol_rel_err, p.vol_rel_err),
                                        max(w.corr_abs_err, p.corr_abs_err))
    return worst, undefined


def run_timing(n=100_000, seed=7):
    rng = random.Random(seed)
    xs = [rng.randint(-2 * 10**6, 2 * 10**6) for _ in range(n)]
    ys = [x // 2 + rng.randint(-10**6, 10**6) for x in xs]
    out = {}
    t0 = time.perf_counter()
    m = Moments.from_pairs(xs, ys)
    m.correlation()
    out["exact Moments"] = time.perf_counter() - t0
    for name, algo in baselines.ALGORITHMS.items():
        t0 = time.perf_counter()
        algo(xs, ys)
        out[f"float64 {name}"] = time.perf_counter() - t0
    bits = max(v.bit_length() for v in (m.A, m.B, abs(m.C)))
    return out, bits, (m.C * m.C).bit_length()


def _fmt(e):
    return "   inf  " if e == float("inf") else ("   0    " if e == 0 else f"{e:8.1e}")


def main():
    print("A1 ARITHMETIC PARITY  (synthetic data; float64 vs exact integer core)")
    print("\n1. Same integer inputs: worst error over 200 series per scenario")
    print(f"   {'scenario':<22}{'algorithm':<10}{'var rel':>9}{'cov rel':>9}"
          f"{'corr abs':>9}  threshold disagreements")
    for label, by_algo in run_scenarios().items():
        for name, p in by_algo.items():
            print(f"   {label:<22}{name:<10}{_fmt(p.var_rel_err):>9}{_fmt(p.cov_rel_err):>9}"
                  f"{_fmt(p.corr_abs_err):>9}  {p.disagreements} / {p.decisions}")
            label = ""
    print("\n2. From integer prices: worst error vs exact rational returns, 50 pairs x 252 days")
    print(f"   {'variant':<28}{'vol rel':>9}{'corr abs':>9}")
    worst, undefined = run_returns_study()
    for name, p in worst.items():
        print(f"   {name:<28}{_fmt(p.vol_rel_err):>9}{_fmt(p.corr_abs_err):>9}")
    for name, count in undefined.items():
        print(f"   {name}: correlation undefined after quantisation in {count} pairs")
    print("\n3. Order dependence: one fixed data set, 50 reorderings / repartitionings")
    print(f"   {'scenario':<22}{'computation':<22}{'distinct':>9}{'corr spread':>12}"
          f"{'var spread':>11}  decision flips")
    for label, by_name in run_reordering().items():
        for name, p in by_name.items():
            print(f"   {label:<22}{name:<22}{p.distinct:>4} / {p.runs:<3}{_fmt(p.corr_spread):>11}"
                  f"{_fmt(p.var_rel_spread):>11}  {p.decision_flips} / {len(THRESHOLDS)}")
            label = ""
    timing, bits, pred_bits = run_timing()
    print("\n4. Runtime, n = 100,000 pairs, |x| <= 2e6 (pure Python, single run)")
    base = timing["float64 welford"]
    for name, t in timing.items():
        print(f"   {name:<22}{t * 1e3:8.1f} ms   {t / base:5.2f}x welford")
    print(f"   accumulator width: A, B, C need {bits} bits; C^2 needs {pred_bits} bits")


if __name__ == "__main__":
    main()
