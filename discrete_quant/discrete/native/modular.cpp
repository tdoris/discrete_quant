// Multi-modular elimination for the exact PSD test. No big-integer library:
// each prime's work is 64-bit Montgomery arithmetic, and primes run in
// parallel. This kernel only produces residues and zero/non-zero flags; the
// exact decisions (signs by Chinese remaindering, zero certificates against a
// Hadamard bound) are made in Python, in discrete_quant/discrete/native/psd.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <omp.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
typedef unsigned __int128 u128;
typedef py::array_t<uint64_t, py::array::c_style | py::array::forcecast> limbs_t;
typedef py::array_t<int8_t, py::array::c_style | py::array::forcecast> signs_t;
typedef py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask_t;

struct Mont {
    uint64_t p, ninv, r2;      // ninv = -p^-1 mod 2^64, r2 = 2^128 mod p
    explicit Mont(uint64_t prime) : p(prime) {
        uint64_t inv = p;                       // Newton iteration for p^-1 mod 2^64
        for (int i = 0; i < 6; ++i) inv *= 2 - p * inv;
        ninv = ~inv + 1;
        uint64_t r = static_cast<uint64_t>((static_cast<u128>(1) << 64) % p);
        r2 = static_cast<uint64_t>(static_cast<u128>(r) * r % p);
    }
    inline uint64_t redc(u128 t) const {
        uint64_t q = static_cast<uint64_t>(t) * ninv;
        uint64_t v = static_cast<uint64_t>((t + static_cast<u128>(q) * p) >> 64);
        return v >= p ? v - p : v;
    }
    inline uint64_t mul(uint64_t a, uint64_t b) const { return redc(static_cast<u128>(a) * b); }
    inline uint64_t sub(uint64_t a, uint64_t b) const { return a >= b ? a - b : a + p - b; }
    inline uint64_t to(uint64_t a) const { return mul(a, r2); }
    inline uint64_t from(uint64_t a) const { return redc(a); }
    uint64_t inverse(uint64_t a) const {        // a^(p-2), Montgomery form in and out
        uint64_t result = to(1), base = a, e = p - 2;
        while (e) {
            if (e & 1) result = mul(result, base);
            base = mul(base, base);
            e >>= 1;
        }
        return result;
    }
};

// Symmetric elimination mod one prime, in natural order.
//   mask == nullptr: discovery. A zero diagonal is skipped, anything else is a pivot;
//                    the choices are written to chosen[].
//   mask != nullptr: verification with the pivot positions fixed. A zero at a pivot
//                    position stops the run (this prime cannot follow the pattern).
// For pivot positions minors[k] is the leading principal minor over the pivots so
// far, including k. For skipped positions diag_nz[k] / row_nz[k] say whether the
// diagonal entry and the rest of the row are non-zero mod p.
// Returns the number of steps completed.
static long eliminate(const uint64_t *limbs, const int8_t *signs, long m, long width, uint64_t prime,
                      const uint8_t *mask, uint8_t *chosen, uint64_t *minors, uint8_t *diag_nz,
                      uint8_t *row_nz, std::vector<uint64_t> &a) {
    Mont f(prime);
    // lower triangle, row i at offset i (i + 1) / 2
    for (long i = 0; i < m; ++i)
        for (long j = 0; j <= i; ++j) {
            const uint64_t *l = limbs + (i * m + j) * width;
            uint64_t r = 0;
            for (long w = width - 1; w >= 0; --w)
                r = static_cast<uint64_t>(((static_cast<u128>(r) << 64) | l[w]) % prime);
            if (signs[i * m + j] < 0 && r) r = prime - r;
            a[i * (i + 1) / 2 + j] = f.to(r);
        }
    auto at = [&](long i, long j) -> uint64_t & { return a[i * (i + 1) / 2 + j]; };
    uint64_t running = f.to(1);
    std::vector<uint64_t> column(m);
    for (long k = 0; k < m; ++k) {
        uint64_t pivot = at(k, k);
        bool take = mask ? mask[k] != 0 : pivot != 0;
        if (chosen) chosen[k] = take;
        if (!take) {
            diag_nz[k] = pivot != 0;
            uint8_t any = 0;
            for (long i = k + 1; i < m; ++i) any |= at(i, k) != 0;
            row_nz[k] = any;
            minors[k] = 0;
            continue;
        }
        if (pivot == 0) return k;               // cannot follow the fixed pattern
        running = f.mul(running, pivot);
        minors[k] = f.from(running);
        diag_nz[k] = 1;
        row_nz[k] = 0;
        uint64_t inv = f.inverse(pivot);
        for (long i = k + 1; i < m; ++i) column[i] = at(i, k);
        for (long i = k + 1; i < m; ++i) {
            if (column[i] == 0) continue;
            uint64_t factor = f.mul(column[i], inv);
            uint64_t *row = &a[i * (i + 1) / 2];
            for (long j = k + 1; j <= i; ++j) row[j] = f.sub(row[j], f.mul(factor, column[j]));
        }
    }
    return m;
}

static py::array_t<uint8_t> discover(limbs_t limbs, signs_t signs, uint64_t prime) {
    const long m = static_cast<long>(limbs.shape(0)), width = static_cast<long>(limbs.shape(2));
    py::array_t<uint8_t> chosen(m);
    std::vector<uint64_t> a(static_cast<size_t>(m) * (m + 1) / 2), minors(m);
    std::vector<uint8_t> d(m), r(m);
    eliminate(limbs.data(), signs.data(), m, width, prime, nullptr, chosen.mutable_data(),
              minors.data(), d.data(), r.data(), a);
    return chosen;
}

static py::tuple verify(limbs_t limbs, signs_t signs, py::array_t<uint64_t> primes, mask_t mask,
                        int threads) {
    const long m = static_cast<long>(limbs.shape(0)), width = static_cast<long>(limbs.shape(2));
    const long count = static_cast<long>(primes.shape(0));
    if (mask.shape(0) != m) throw std::invalid_argument("mask length must equal the matrix size");
    py::array_t<int64_t> steps(count);
    py::array_t<uint64_t> minors({count, m});
    py::array_t<uint8_t> diag({count, m}), row({count, m});
    const uint64_t *pr = primes.data();
    const uint64_t *lp = limbs.data();
    const int8_t *sp = signs.data();
    const uint8_t *mk = mask.data();
    int64_t *st = steps.mutable_data();
    uint64_t *mn = minors.mutable_data();
    uint8_t *dg = diag.mutable_data(), *rw = row.mutable_data();
    {
        py::gil_scoped_release release;
        #pragma omp parallel num_threads(threads)
        {
            std::vector<uint64_t> a(static_cast<size_t>(m) * (m + 1) / 2);
            #pragma omp for schedule(dynamic, 1)
            for (long q = 0; q < count; ++q)
                st[q] = eliminate(lp, sp, m, width, pr[q], mk, nullptr, mn + q * m, dg + q * m,
                                  rw + q * m, a);
        }
    }
    return py::make_tuple(steps, minors, diag, row);
}

PYBIND11_MODULE(_modular, mod) {
    mod.doc() = "Multi-modular symmetric elimination (64-bit Montgomery, parallel over primes)";
    mod.def("discover", &discover);
    mod.def("verify", &verify);
}
