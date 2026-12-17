// Exact big-integer kernels on GMP: a direct port of the Python core's
// fraction-free (Bareiss) PSD test, and pair moments for integer series too
// wide for 128 bits. Integers cross the boundary as little-endian 64-bit
// limbs plus a sign, so no values are ever formatted or parsed.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <gmp.h>
#include <omp.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
typedef py::array_t<uint64_t, py::array::c_style | py::array::forcecast> limbs_t;
typedef py::array_t<int8_t, py::array::c_style | py::array::forcecast> signs_t;

static void load(mpz_t out, const uint64_t *limbs, py::ssize_t count, int sign) {
    mpz_import(out, static_cast<size_t>(count), -1, sizeof(uint64_t), 0, 0, limbs);
    if (sign < 0) mpz_neg(out, out);
}

static py::int_ to_py(const mpz_t v) {
    size_t count = (mpz_sizeinbase(v, 2) + 7) / 8 + 1;
    std::vector<unsigned char> bytes(count, 0);
    mpz_export(bytes.data(), nullptr, -1, 1, 0, 0, v);
    py::int_ magnitude = py::reinterpret_steal<py::int_>(
        _PyLong_FromByteArray(bytes.data(), count, 1, 0));
    if (mpz_sgn(v) < 0) return py::reinterpret_steal<py::int_>(PyNumber_Negative(magnitude.ptr()));
    return magnitude;
}

// Same decisions, in the same order, as risk.psd_check.
// Returns (is_psd, rank).
static py::tuple psd_check(limbs_t limbs, signs_t signs, int threads) {
    auto L = limbs.unchecked<3>();
    auto S = signs.unchecked<2>();
    const long m = static_cast<long>(L.shape(0));
    const py::ssize_t width = L.shape(2);
    std::vector<mpz_t> a(static_cast<size_t>(m) * m);     // upper triangle used
    for (long i = 0; i < m; ++i)
        for (long j = i; j < m; ++j) {
            mpz_init(a[i * m + j]);
            load(a[i * m + j], L.data(i, j, 0), width, S(i, j));
        }
    bool psd = true;
    long rank = 0;
    {
        py::gil_scoped_release release;
        mpz_t prev;
        mpz_init_set_ui(prev, 1);
        for (long k = 0; k < m && psd; ++k) {
            mpz_t &pivot = a[k * m + k];
            int sign = mpz_sgn(pivot);
            if (sign < 0) { psd = false; break; }
            if (sign == 0) {
                for (long j = k + 1; j < m; ++j)
                    if (mpz_sgn(a[k * m + j]) != 0) { psd = false; break; }
                continue;
            }
            #pragma omp parallel num_threads(threads)
            {
                mpz_t t;
                mpz_init(t);
                #pragma omp for schedule(dynamic, 4)
                for (long i = k + 1; i < m; ++i) {
                    mpz_t &aik = a[k * m + i];          // a[i][k] by symmetry
                    for (long j = i; j < m; ++j) {
                        mpz_t &v = a[i * m + j];
                        mpz_mul(v, v, pivot);
                        mpz_mul(t, aik, a[k * m + j]);
                        mpz_sub(v, v, t);
                        mpz_divexact(v, v, prev);
                    }
                }
                mpz_clear(t);
            }
            mpz_set(prev, pivot);
            ++rank;
        }
        mpz_clear(prev);
    }
    for (long i = 0; i < m; ++i)
        for (long j = i; j < m; ++j) mpz_clear(a[i * m + j]);
    return py::make_tuple(psd, rank);
}

// Sufficient statistics for pairs of big-integer rows over columns [lo, hi).
// limbs: (instruments, observations, width). Returns rows of (sx, sy, qx, qy, qxy).
static py::list pair_moments(limbs_t limbs, signs_t signs,
                             py::array_t<int64_t, py::array::c_style | py::array::forcecast> pairs,
                             long lo, long hi, int threads) {
    auto L = limbs.unchecked<3>();
    auto S = signs.unchecked<2>();
    auto P = pairs.unchecked<2>();
    const long m = static_cast<long>(L.shape(0)), n = static_cast<long>(L.shape(1));
    const py::ssize_t width = L.shape(2);
    if (P.shape(1) != 2) throw std::invalid_argument("pairs must be an (n, 2) array");
    if (lo < 0 || hi > n || lo > hi) throw std::invalid_argument("column range out of bounds");
    const long np_ = static_cast<long>(P.shape(0));
    for (long k = 0; k < np_; ++k)
        if (P(k, 0) < 0 || P(k, 1) < 0 || P(k, 0) >= m || P(k, 1) >= m)
            throw std::invalid_argument("pair index out of range");
    std::vector<mpz_t> x(static_cast<size_t>(m) * n), out(static_cast<size_t>(np_) * 5);
    std::vector<char> used(m, 0);
    for (long k = 0; k < np_; ++k) used[P(k, 0)] = used[P(k, 1)] = 1;
    for (long i = 0; i < m; ++i)
        for (long t = 0; t < n; ++t) {
            mpz_init(x[i * n + t]);
            if (used[i] && t >= lo && t < hi) load(x[i * n + t], L.data(i, t, 0), width, S(i, t));
        }
    for (auto &v : out) mpz_init(v);
    {
        py::gil_scoped_release release;
        #pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
        for (long k = 0; k < np_; ++k) {
            const long i = P(k, 0), j = P(k, 1);
            mpz_t *o = &out[k * 5];
            for (long t = lo; t < hi; ++t) {
                mpz_t &u = x[i * n + t], &v = x[j * n + t];
                mpz_add(o[0], o[0], u);
                mpz_add(o[1], o[1], v);
                mpz_addmul(o[2], u, u);
                mpz_addmul(o[3], v, v);
                mpz_addmul(o[4], u, v);
            }
        }
    }
    py::list result;
    for (long k = 0; k < np_; ++k)
        result.append(py::make_tuple(to_py(out[k * 5]), to_py(out[k * 5 + 1]), to_py(out[k * 5 + 2]),
                                     to_py(out[k * 5 + 3]), to_py(out[k * 5 + 4])));
    for (auto &v : x) mpz_clear(v);
    for (auto &v : out) mpz_clear(v);
    return result;
}

PYBIND11_MODULE(_bigint, mod) {
    mod.doc() = "Exact big-integer kernels on GMP";
    mod.def("psd_check", &psd_check);
    mod.def("pair_moments", &pair_moments);
}
