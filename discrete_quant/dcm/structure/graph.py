"""Graphs with explicit edge identity.

A ``Graph`` is a list of nodes and a list of edges ``(key, tail, head,
weight)``. Parallel edges are distinct objects with distinct keys. The class
states whether it is directed and whether loops are allowed.

Two matrix views are provided, and they preserve different things:

* the incidence matrix keeps one column per edge, so edge identity and
  multiplicity survive;
* the adjacency matrix sums the weights of parallel edges, so identity is
  lost and only total weight between two nodes survives.
"""

from fractions import Fraction

from ..core import DimensionError, DomainError, Q
from ..scalar import semiring as sr_mod


class Graph:
    def __init__(self, nodes, edges=(), directed=True, allow_loops=False):
        self.nodes = list(nodes)
        if len(set(self.nodes)) != len(self.nodes):
            raise DomainError("duplicate node")
        self._index = {n: i for i, n in enumerate(self.nodes)}
        self.directed = bool(directed)
        self.allow_loops = bool(allow_loops)
        self.edges = []
        self._keys = set()
        for e in edges:
            self.add_edge(*e)

    def add_edge(self, tail, head, weight=1, key=None):
        if tail not in self._index or head not in self._index:
            raise DomainError(f"edge ({tail!r}, {head!r}) uses an unknown node")
        if tail == head and not self.allow_loops:
            raise DomainError("loops are not allowed in this graph")
        if key is None:
            key = len(self.edges)
            while key in self._keys:
                key += 1
        if key in self._keys:
            raise DomainError(f"duplicate edge key {key!r}")
        self._keys.add(key)
        self.edges.append((key, tail, head, weight))
        return key

    def index(self, node):
        return self._index[node]

    @property
    def order(self):
        return len(self.nodes)

    def successors(self, node):
        out = [(h, w, k) for k, t, h, w in self.edges if t == node]
        if not self.directed:
            out += [(t, w, k) for k, t, h, w in self.edges if h == node and t != node]
        return out

    def degree(self, node):
        """Number of edge ends at the node (a loop counts twice). For a
        directed graph this is in-degree plus out-degree."""
        return sum((t == node) + (h == node) for _, t, h, _ in self.edges)

    def adjacency(self, sr=sr_mod.RATIONAL, weight=None):
        """Adjacency matrix in a semiring; parallel edges are combined with
        the semiring's addition. ``weight`` maps an edge weight to a semiring
        element (default: the weight itself)."""
        n = self.order
        a = [[sr.zero] * n for _ in range(n)]
        for _, t, h, w in self.edges:
            v = sr.check(weight(w) if weight else w)
            i, j = self._index[t], self._index[h]
            a[i][j] = sr.add(a[i][j], v)
            if not self.directed and i != j:
                a[j][i] = sr.add(a[j][i], v)
        return a

    def incidence(self):
        """Signed incidence matrix with one row per edge and one column per
        node: row e has -1 at the tail and +1 at the head. For an undirected graph the stored
        tail-to-head order is the chosen orientation. Loops give a zero row."""
        rows = []
        for _, t, h, _ in self.edges:
            row = [0] * self.order
            row[self._index[t]] -= 1
            row[self._index[h]] += 1
            rows.append(row)
        return rows

    def weights(self):
        return [w for _, _, _, w in self.edges]

    @classmethod
    def from_adjacency(cls, nodes, matrix, directed=True, zero=0):
        """One edge per non-zero entry. Multiplicity cannot be recovered:
        an entry 3 becomes one edge of weight 3, not three edges."""
        nodes = list(nodes)
        n = len(nodes)
        if len(matrix) != n or any(len(r) != n for r in matrix):
            raise DimensionError("adjacency matrix does not match the nodes")
        g = cls(nodes, directed=directed, allow_loops=True)
        for i in range(n):
            for j in range(n if directed else i + 1):
                w = matrix[i][j]
                if not directed and matrix[j][i] != w:
                    raise DomainError("undirected adjacency must be symmetric")
                if w != zero:
                    g.add_edge(nodes[i], nodes[j], w)
        return g

    def reachable(self, source):
        seen, stack = {source}, [source]
        while stack:
            u = stack.pop()
            for v, _, _ in self.successors(u):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    def components(self):
        """Connected components, ignoring direction."""
        und = Graph(self.nodes, [(t, h, w) for _, t, h, w in self.edges], directed=False,
                    allow_loops=True)
        left, out = list(self.nodes), []
        seen = set()
        for n in left:
            if n not in seen:
                comp = und.reachable(n)
                seen |= comp
                out.append([m for m in self.nodes if m in comp])
        return out

    def topological_order(self):
        """An order with every edge pointing forward, or None if cyclic."""
        if not self.directed:
            raise DomainError("topological order needs a directed graph")
        indeg = {n: 0 for n in self.nodes}
        for _, _, h, _ in self.edges:
            indeg[h] += 1
        ready = [n for n in self.nodes if indeg[n] == 0]
        out = []
        while ready:
            u = ready.pop(0)
            out.append(u)
            for v, _, _ in self.successors(u):
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
        return out if len(out) == self.order else None


def laplacian(graph):
    """Weighted Laplacian L = B^t W B of an undirected or oriented graph,
    with rational edge weights. It is positive semidefinite when the weights
    are non-negative, and L applied to a constant vector is zero."""
    b = graph.incidence()
    w = [Q(x) for x in graph.weights()]
    n = graph.order
    lap = [[Fraction(0)] * n for _ in range(n)]
    for row, weight in zip(b, w):
        nz = [(i, x) for i, x in enumerate(row) if x]
        for i, x in nz:
            for j, y in nz:
                lap[i][j] += weight * x * y
    return lap


def gradient(graph, f):
    """Edge differences: (B f)[e] = f(head) - f(tail)."""
    if len(f) != graph.order:
        raise DimensionError("one value per node is required")
    return [f[graph.index(h)] - f[graph.index(t)] for _, t, h, _ in graph.edges]


def divergence(graph, flow):
    """Net inflow at each node: (B^t g)[v] = inflow - outflow."""
    if len(flow) != len(graph.edges):
        raise DimensionError("one value per edge is required")
    out = [0] * graph.order
    for (_, t, h, _), g in zip(graph.edges, flow):
        out[graph.index(h)] += g
        out[graph.index(t)] -= g
    return out


def energy(graph, f):
    """Weighted Dirichlet energy: sum of w_e (f(head) - f(tail))^2."""
    return sum((Q(w) * d * d for d, w in zip(gradient(graph, f), graph.weights())), Fraction(0))
