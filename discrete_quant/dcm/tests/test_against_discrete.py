"""Cross-checks against the independently written finance package.

The two packages share no code, so agreement here is evidence about both.
Skipped when the finance package is not importable.
"""

import random
import unittest
from fractions import Fraction as F

from discrete_quant.dcm.operators import linalg
from discrete_quant.dcm.scalar import semiring as SR
from discrete_quant.dcm.stats import rank
from discrete_quant.dcm.structure.graph import Graph, laplacian

try:
    from discrete_quant.discrete import dependence, dynamics, risk
    from discrete_quant.discrete.rational import Rational
    HAVE = True
except Exception:   # pragma: no cover - optional dependency
    HAVE = False


def frac(x):
    return F(x.num, x.den) if not isinstance(x, int) else F(x)


@unittest.skipUnless(HAVE, "finance package not available")
class AgainstDiscrete(unittest.TestCase):
    def test_psd_and_rank(self):
        rng = random.Random(1)
        for _ in range(60):
            n, k = rng.randint(1, 6), rng.randint(1, 7)
            b = [[rng.randint(-4, 4) for _ in range(n)] for _ in range(k)]
            g = [[sum(b[r][i] * b[r][j] for r in range(k)) for j in range(n)] for i in range(n)]
            if rng.random() < 0.4:
                i = rng.randrange(n)
                g[i][i] -= rng.randint(1, 30)
            ours, theirs = linalg.psd_check(g), risk.psd_check(g)
            self.assertEqual((ours.is_psd, ours.is_pd), (theirs.is_psd, theirs.is_pd))
            if ours.is_psd:
                self.assertEqual(ours.rank, theirs.rank)

    def test_solve(self):
        rng = random.Random(2)
        for _ in range(40):
            n = rng.randint(1, 6)
            a = [[rng.randint(-9, 9) for _ in range(n)] for _ in range(n)]
            h = [rng.randint(-9, 9) for _ in range(n)]
            ours = linalg.solve(a, h)
            if isinstance(ours, linalg.Unique):
                self.assertEqual(list(ours.solution), [frac(x) for x in risk.solve_exact(a, h)])
            else:
                with self.assertRaises(Exception):
                    risk.solve_exact(a, h)

    def test_kendall(self):
        rng = random.Random(3)
        for _ in range(40):
            n = rng.randint(2, 30)
            xs = [rng.randint(0, 6) for _ in range(n)]
            ys = [rng.randint(0, 6) for _ in range(n)]
            ours, theirs = rank.kendall(xs, ys), dependence.kendall_counts(xs, ys)
            self.assertEqual((ours.concordant, ours.discordant, ours.ties_x, ours.ties_y, ours.ties_both),
                             (theirs.concordant, theirs.discordant, theirs.ties_x, theirs.ties_y,
                              theirs.ties_both))

    def test_graph_operators(self):
        rng = random.Random(4)
        n = 6
        edges = {}
        for _ in range(9):
            i, j = rng.sample(range(n), 2)
            edges[(min(i, j), max(i, j))] = rng.randint(1, 5)
        g = Graph(range(n), [(i, j, w) for (i, j), w in edges.items()], directed=False)
        self.assertEqual(laplacian(g), dynamics.weighted_laplacian(n, edges))
        adj = g.adjacency(SR.COUNTING, weight=lambda w: 1)
        for length in range(5):
            self.assertEqual(linalg.matpow(adj, length, SR.COUNTING), dynamics.walk_counts(adj, length))


if __name__ == "__main__":
    unittest.main()
