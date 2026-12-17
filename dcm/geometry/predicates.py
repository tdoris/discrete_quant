"""Exact geometric predicates and constructions on rational points.

Every predicate returns a definite answer, including the degenerate ones:
collinear points, a point on an edge, segments that touch or overlap. With
floating-point coordinates those are exactly the cases where a computed
sign is unreliable; here they are ordinary outcomes.
"""

from enum import Enum
from fractions import Fraction
from math import gcd

from ..core import DimensionError, DomainError, Q


def point(*coords):
    return tuple(Q(c) for c in coords)


def _pts(points):
    out = [point(*p) for p in points]
    if out and any(len(p) != len(out[0]) for p in out):
        raise DimensionError("points differ in dimension")
    return out


def orient2d(a, b, c):
    """+1 if a, b, c turn counter-clockwise, -1 clockwise, 0 if collinear."""
    a, b, c = _pts([a, b, c])
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)


def orient3d(a, b, c, d):
    """Sign of the signed volume of the tetrahedron a, b, c, d."""
    a, b, c, d = _pts([a, b, c, d])
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    w = [d[i] - a[i] for i in range(3)]
    det = (u[0] * (v[1] * w[2] - v[2] * w[1]) - u[1] * (v[0] * w[2] - v[2] * w[0])
           + u[2] * (v[0] * w[1] - v[1] * w[0]))
    return (det > 0) - (det < 0)


def incircle(a, b, c, d):
    """+1 if d is inside the circle through a, b, c, -1 outside, 0 on it.
    The triangle a, b, c may have either orientation; it must not be
    degenerate."""
    a, b, c, d = _pts([a, b, c, d])
    o = orient2d(a, b, c)
    if o == 0:
        raise DomainError("incircle needs three non-collinear points")
    rows = []
    for p in (a, b, c):
        x, y = p[0] - d[0], p[1] - d[1]
        rows.append((x, y, x * x + y * y))
    det = (rows[0][0] * (rows[1][1] * rows[2][2] - rows[1][2] * rows[2][1])
           - rows[0][1] * (rows[1][0] * rows[2][2] - rows[1][2] * rows[2][0])
           + rows[0][2] * (rows[1][0] * rows[2][1] - rows[1][1] * rows[2][0]))
    return o * ((det > 0) - (det < 0))


def squared_distance(a, b):
    a, b = _pts([a, b])
    return sum(((x - y) ** 2 for x, y in zip(a, b)), Fraction(0))


def l1_distance(a, b):
    a, b = _pts([a, b])
    return sum((abs(x - y) for x, y in zip(a, b)), Fraction(0))


def linf_distance(a, b):
    a, b = _pts([a, b])
    return max(abs(x - y) for x, y in zip(a, b))


def on_segment(p, a, b):
    """True when p lies on the closed segment a b."""
    p, a, b = _pts([p, a, b])
    if orient2d(a, b, p) != 0:
        return False
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


class Crossing(Enum):
    NONE = "none"
    POINT = "point"        # exactly one common point (crossing or touching)
    OVERLAP = "overlap"    # a common sub-segment of positive length


def segment_intersection(a, b, c, d):
    """(Crossing, detail): the common point for POINT, the two endpoints of
    the shared part for OVERLAP, None otherwise."""
    a, b, c, d = _pts([a, b, c, d])
    o1, o2 = orient2d(a, b, c), orient2d(a, b, d)
    o3, o4 = orient2d(c, d, a), orient2d(c, d, b)
    if o1 == o2 == o3 == o4 == 0:
        if a == b and c == d:
            return (Crossing.POINT, a) if a == c else (Crossing.NONE, None)
        # collinear: project on the dominant axis
        axis = 0 if (a[0] != b[0] or c[0] != d[0]) else 1
        s1, s2 = sorted((a, b), key=lambda p: p[axis]), sorted((c, d), key=lambda p: p[axis])
        lo = max(s1[0], s2[0], key=lambda p: p[axis])
        hi = min(s1[1], s2[1], key=lambda p: p[axis])
        if lo[axis] > hi[axis]:
            return Crossing.NONE, None
        if lo[axis] == hi[axis]:
            return Crossing.POINT, lo
        return Crossing.OVERLAP, (lo, hi)
    if o1 * o2 > 0 or o3 * o4 > 0:
        return Crossing.NONE, None
    # one common point: solve a + t (b - a) = c + s (d - c)
    rx, ry = b[0] - a[0], b[1] - a[1]
    sx, sy = d[0] - c[0], d[1] - c[1]
    denom = rx * sy - ry * sx
    t = ((c[0] - a[0]) * sy - (c[1] - a[1]) * sx) / denom
    return Crossing.POINT, (a[0] + t * rx, a[1] + t * ry)


def convex_hull(points, keep_collinear=False):
    """Convex hull in counter-clockwise order, starting from the lowest
    point in lexicographic order (Andrew's monotone chain). Points on the
    boundary but not at a corner are dropped unless ``keep_collinear``."""
    pts = sorted(set(_pts(points)))
    if len(pts) <= 2:
        return pts

    def turn_ok(o):
        return o > 0 or (keep_collinear and o == 0)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and not turn_ok(orient2d(out[-2], out[-1], p)):
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(reversed(pts))
    hull = lower[:-1] + upper[:-1]
    if keep_collinear and len(set(hull)) != len(hull):
        # all points collinear: the chain walks out and back
        return pts
    return hull


def polygon_area(vertices):
    """Signed area (positive for counter-clockwise order), exactly."""
    v = _pts(vertices)
    if len(v) < 3:
        raise DomainError("a polygon needs at least three vertices")
    twice = sum((v[i][0] * v[(i + 1) % len(v)][1] - v[(i + 1) % len(v)][0] * v[i][1]
                 for i in range(len(v))), Fraction(0))
    return twice / 2


class Location(Enum):
    INSIDE = "inside"
    BOUNDARY = "boundary"
    OUTSIDE = "outside"


def point_in_polygon(p, vertices):
    """Location of p relative to a simple polygon, by exact ray crossing."""
    p = point(*p)
    v = _pts(vertices)
    if len(v) < 3:
        raise DomainError("a polygon needs at least three vertices")
    inside = False
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        if on_segment(p, a, b):
            return Location.BOUNDARY
        if (a[1] > p[1]) != (b[1] > p[1]):
            # x coordinate where the edge crosses the horizontal through p
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x > p[0]:
                inside = not inside
    return Location.INSIDE if inside else Location.OUTSIDE


def lattice_points(vertices):
    """(interior, boundary) lattice-point counts of a simple polygon with
    integer vertices, by Pick's theorem: A = I + B/2 - 1."""
    v = _pts(vertices)
    if any(c.denominator != 1 for p in v for c in p):
        raise DomainError("Pick's theorem needs integer vertices")
    boundary = sum(gcd(abs(int(v[i][0] - v[(i + 1) % len(v)][0])),
                       abs(int(v[i][1] - v[(i + 1) % len(v)][1]))) for i in range(len(v)))
    area = abs(polygon_area(v))
    interior = area - Fraction(boundary, 2) + 1
    return int(interior), boundary
