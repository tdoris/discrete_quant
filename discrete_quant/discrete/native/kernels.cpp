// Native kernels for the fixed-scale integer path.
//
// Inputs are int64 (prices in quantum units, returns at a fixed integer scale,
// log states). Accumulators are 128-bit and every addition is overflow
// checked: a result is either exactly the integer the Python core would
// produce, or an OverflowError. Nothing here rounds.
//
// The Python core remains the oracle; discrete_quant/discrete/tests/test_native.py checks
// these kernels against it.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace py = pybind11;
typedef __int128 i128;
typedef py::array_t<int64_t, py::array::c_style | py::array::forcecast> arr;

static py::int_ to_py(i128 v) {
    return py::reinterpret_steal<py::int_>(
        _PyLong_FromByteArray(reinterpret_cast<const unsigned char *>(&v), sizeof(v), 1, 1));
}

static inline void add(i128 &acc, i128 v) {
    if (__builtin_add_overflow(acc, v, &acc)) throw std::overflow_error("128-bit accumulator overflow");
}

// A difference of two int64 values needs up to 65 bits, so its square does not
// always fit: the multiplication is checked as well as the addition.
static inline i128 square(i128 a) {
    i128 out;
    if (__builtin_mul_overflow(a, a, &out)) throw std::overflow_error("128-bit product overflow");
    return out;
}

// n, sum x, sum y, sum x^2, sum y^2, sum xy
static py::tuple moments(arr xs, arr ys) {
    auto x = xs.unchecked<1>();
    auto y = ys.unchecked<1>();
    if (x.shape(0) != y.shape(0)) throw std::invalid_argument("series lengths differ");
    i128 sx = 0, sy = 0, qx = 0, qy = 0, qxy = 0;
    for (py::ssize_t t = 0; t < x.shape(0); ++t) {
        i128 a = x(t), b = y(t);
        add(sx, a); add(sy, b); add(qx, a * a); add(qy, b * b); add(qxy, a * b);
    }
    return py::make_tuple(py::int_(x.shape(0)), to_py(sx), to_py(sy), to_py(qx), to_py(qy), to_py(qxy));
}

// Column sums and cross-products of an (instruments x observations) matrix.
// Returns (n, sums, G) with G[i][j] = sum_t x[i,t] x[j,t].
static py::tuple gram(arr matrix, int threads) {
    auto x = matrix.unchecked<2>();
    const py::ssize_t m = x.shape(0), n = x.shape(1);
    std::vector<i128> s(m, 0), g(static_cast<size_t>(m) * m, 0);
    std::vector<char> failed(m, 0);
    auto work = [&](py::ssize_t lo, py::ssize_t hi) {
        for (py::ssize_t i = lo; i < hi; ++i) {
            const int64_t *a = x.data(i, 0);
            i128 si = 0;
            bool bad = false;
            for (py::ssize_t t = 0; t < n; ++t) bad |= __builtin_add_overflow(si, (i128)a[t], &si);
            s[i] = si;
            for (py::ssize_t j = i; j < m; ++j) {
                const int64_t *b = x.data(j, 0);
                i128 acc = 0;
                for (py::ssize_t t = 0; t < n; ++t)
                    bad |= __builtin_add_overflow(acc, (i128)a[t] * b[t], &acc);
                g[i * m + j] = acc;
            }
            failed[i] = bad;
        }
    };
    {
        py::gil_scoped_release release;
        threads = std::max(1, std::min<int>(threads, m));
        std::vector<std::thread> pool;
        for (int k = 0; k < threads; ++k) {
            // interleave rows: early rows have more columns to do
            pool.emplace_back([&, k] {
                for (py::ssize_t i = k; i < m; i += threads) work(i, i + 1);
            });
        }
        for (auto &t : pool) t.join();
    }
    if (std::any_of(failed.begin(), failed.end(), [](char c) { return c; }))
        throw std::overflow_error("128-bit accumulator overflow");
    py::list sums, rows;
    for (py::ssize_t i = 0; i < m; ++i) sums.append(to_py(s[i]));
    for (py::ssize_t i = 0; i < m; ++i) {
        py::list row;
        for (py::ssize_t j = 0; j < m; ++j) row.append(to_py(g[std::min(i, j) * m + std::max(i, j)]));
        rows.append(row);
    }
    return py::make_tuple(py::int_(n), sums, rows);
}

// Sufficient statistics for many pairs of rows at once, over columns [lo, hi).
// Returns an (n_pairs x 5) list of (sx, sy, qx, qy, qxy).
static py::list pair_moments(arr matrix, arr pairs, py::ssize_t lo, py::ssize_t hi) {
    auto x = matrix.unchecked<2>();
    auto p = pairs.unchecked<2>();
    if (p.shape(1) != 2) throw std::invalid_argument("pairs must be an (n, 2) array");
    if (lo < 0 || hi > x.shape(1) || lo > hi) throw std::invalid_argument("column range out of bounds");
    py::list out;
    for (py::ssize_t k = 0; k < p.shape(0); ++k) {
        const int64_t i = p(k, 0), j = p(k, 1);
        if (i < 0 || j < 0 || i >= x.shape(0) || j >= x.shape(0)) throw std::invalid_argument("pair index out of range");
        const int64_t *a = x.data(i, 0), *b = x.data(j, 0);
        i128 sx = 0, sy = 0, qx = 0, qy = 0, qxy = 0;
        for (py::ssize_t t = lo; t < hi; ++t) {
            i128 u = a[t], v = b[t];
            add(sx, u); add(sy, v); add(qx, u * u); add(qy, v * v); add(qxy, u * v);
        }
        out.append(py::make_tuple(to_py(sx), to_py(sy), to_py(qx), to_py(qy), to_py(qxy)));
    }
    return out;
}

// Kendall pair counts: (n, concordant, discordant, tied in x only, tied in y only, tied in both)
static int64_t merge_count(std::vector<int64_t> &v, std::vector<int64_t> &tmp, size_t lo, size_t hi) {
    if (hi - lo < 2) return 0;
    size_t mid = lo + (hi - lo) / 2;
    int64_t inv = merge_count(v, tmp, lo, mid) + merge_count(v, tmp, mid, hi);
    size_t i = lo, j = mid, k = lo;
    while (i < mid && j < hi) {
        if (v[j] < v[i]) { tmp[k++] = v[j++]; inv += static_cast<int64_t>(mid - i); }
        else tmp[k++] = v[i++];
    }
    while (i < mid) tmp[k++] = v[i++];
    while (j < hi) tmp[k++] = v[j++];
    std::copy(tmp.begin() + lo, tmp.begin() + hi, v.begin() + lo);
    return inv;
}

static int64_t tied_pairs_sorted(const std::vector<int64_t> &v) {
    int64_t total = 0;
    for (size_t i = 0; i < v.size();) {
        size_t j = i;
        while (j < v.size() && v[j] == v[i]) ++j;
        int64_t c = static_cast<int64_t>(j - i);
        total += c * (c - 1) / 2;
        i = j;
    }
    return total;
}

static py::tuple kendall(arr xs, arr ys) {
    auto x = xs.unchecked<1>();
    auto y = ys.unchecked<1>();
    const size_t n = static_cast<size_t>(x.shape(0));
    if (static_cast<size_t>(y.shape(0)) != n) throw std::invalid_argument("series lengths differ");
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return x(a) != x(b) ? x(a) < x(b) : y(a) < y(b);
    });
    int64_t tx = 0, txy = 0;
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j < n && x(order[j]) == x(order[i])) ++j;
        int64_t c = static_cast<int64_t>(j - i);
        tx += c * (c - 1) / 2;
        for (size_t a = i; a < j;) {
            size_t b = a;
            while (b < j && y(order[b]) == y(order[a])) ++b;
            int64_t d = static_cast<int64_t>(b - a);
            txy += d * (d - 1) / 2;
            a = b;
        }
        i = j;
    }
    std::vector<int64_t> v(n), tmp(n);
    for (size_t i = 0; i < n; ++i) v[i] = y(order[i]);
    int64_t discordant = merge_count(v, tmp, 0, n);   // v is sorted afterwards
    int64_t ty = tied_pairs_sorted(v);
    int64_t total = static_cast<int64_t>(n) * (static_cast<int64_t>(n) - 1) / 2;
    int64_t concordant = total - tx - ty + txy - discordant;
    return py::make_tuple(py::int_(n), concordant, discordant, tx - txy, ty - txy, txy);
}

// Path statistics of one integer path:
// (v1, v2, up, down, zero, reversals, max_jump, max_drawdown, max_runup)
static py::tuple path_stats(arr path) {
    auto k = path.unchecked<1>();
    const py::ssize_t n = k.shape(0);
    i128 v1 = 0, v2 = 0;
    int64_t up = 0, down = 0, zero = 0, reversals = 0, last_sign = 0;
    i128 max_jump = 0, drawdown = 0, runup = 0;
    if (n > 0) {
        i128 peak = k(0), trough = k(0);
        for (py::ssize_t t = 1; t < n; ++t) {
            i128 d = (i128)k(t) - k(t - 1);
            if (d == 0) ++zero;
            else {
                i128 a = d < 0 ? -d : d;
                add(v1, a); add(v2, square(a));
                max_jump = std::max(max_jump, a);
                int64_t s = d > 0 ? 1 : -1;
                (s > 0 ? up : down)++;
                if (last_sign && s != last_sign) ++reversals;
                last_sign = s;
            }
            i128 here = k(t);
            drawdown = std::max(drawdown, peak - here);
            runup = std::max(runup, here - trough);
            peak = std::max(peak, here);
            trough = std::min(trough, here);
        }
    }
    return py::make_tuple(to_py(v1), to_py(v2), up, down, zero, reversals, to_py(max_jump),
                          to_py(drawdown), to_py(runup));
}

// Event counts of the displacement (0), virtual-crossing (1) and
// directional-change (2) clocks over one path, with the semantics of clocks.py.
static py::int_ event_count(arr path, int kind, int64_t h) {
    if (h <= 0) throw std::invalid_argument("threshold must be a positive integer");
    auto k = path.unchecked<1>();
    const py::ssize_t n = k.shape(0);
    i128 events = 0;                 // a virtual clock can emit more than 2^63 events
    if (n == 0) return to_py(events);
    if (kind == 0 || kind == 1) {
        i128 anchor = k(0);
        for (py::ssize_t t = 1; t < n; ++t) {
            i128 d = (i128)k(t) - anchor, a = d < 0 ? -d : d;
            if (a < h) continue;
            if (kind == 0) { add(events, 1); anchor = k(t); }
            else {
                i128 steps = a / h;
                add(events, steps);
                anchor += (d > 0 ? steps : -steps) * h;   // |anchor| stays within the int64 range
            }
        }
    } else if (kind == 2) {
        int direction = 0;
        i128 hi = k(0), lo = k(0);
        for (py::ssize_t t = 1; t < n; ++t) {
            i128 v = k(t);
            if (direction >= 0 && hi - v >= h) { direction = -1; hi = lo = v; add(events, 1); }
            else if (direction <= 0 && v - lo >= h) { direction = 1; hi = lo = v; add(events, 1); }
            else { hi = std::max(hi, v); lo = std::min(lo, v); }
        }
    } else {
        throw std::invalid_argument("kind must be 0 (displacement), 1 (virtual) or 2 (directional)");
    }
    return to_py(events);
}

PYBIND11_MODULE(_kernels, mod) {
    mod.doc() = "Exact fixed-width integer kernels (128-bit, overflow checked)";
    mod.def("moments", &moments);
    mod.def("gram", &gram, py::arg("matrix"), py::arg("threads") = 1);
    mod.def("pair_moments", &pair_moments);
    mod.def("kendall", &kendall);
    mod.def("path_stats", &path_stats);
    mod.def("event_count", &event_count);
}
