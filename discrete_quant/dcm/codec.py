"""Canonical serialisation of compiled objects and certificates.

``dumps(obj)`` gives the one byte string that stands for a mathematical
object; ``loads(data)`` reads it back, validated. Objects that are equal as
mathematics have equal bytes, so the bytes (or ``digest``) identify them.

What can be written:

    Schema                              kind "schema"
    Gram                                kind "gram"
    QuadraticProblem                    kind "quadratic-problem"
    certify.LinearSystem                kind "linear-system"
    certify.SymmetricMatrix             kind "symmetric-matrix"
    linalg.Unique, AffineFamily,        kinds "unique", "affine-family",
      Inconsistent, IntegerSolution,      "inconsistent", "integer-solution",
      PsdResult                           "psd-result"
    Claim(problem, result)              kind "claim": a problem with its
                                        certificate

The encoding (format version 2)
-------------------------------

The bytes are JSON in a fixed form: UTF-8 without a byte-order mark, ASCII
only (other characters escaped), object keys sorted, no whitespace, and an
envelope ``{"body": ..., "format": "dcm", "kind": ..., "version": 2}``.

* Every mathematical number is a string, never a JSON number, so no reader
  can round it. An integer is its decimal digits with an optional leading
  ``-`` and no leading zeros; a rational that is not an integer is
  ``numerator/denominator`` in lowest terms with a positive denominator.
  There is one spelling per value: ``"3"`` and not ``"6/2"``, ``"+3"`` or
  ``"3/1"``; ``"0"`` and not ``"-0"``.
* JSON numbers appear only for structure (the format version, a column
  count, a rank) and must be integers.
* A symmetric matrix is written as its upper triangle, row by row, so an
  asymmetric matrix cannot be expressed. ``dumps`` refuses an object whose
  matrix is not square and symmetric (``Gram.untrusted`` admits such
  numbers until they are checked) instead of writing half of it. What
  loads has the same canonical bytes as what was written, and is equal to
  it whenever the original held its vectors and rows as tuples, which is
  how this package builds every object. (A certificate constructed by
  hand around lists has the same bytes and loads as the tuple form.)
* Whether a value was held as an int or as an equal Fraction is not
  recorded: both give the same bytes.

Reading
-------

``loads`` accepts exactly the canonical bytes: after decoding, the object is
encoded again and the result must equal the input. Whitespace, a different
key order, an unreduced fraction, a duplicate key, a float, an unknown key
or kind, a wrong dimension: each is a ``CodecError``.

Nothing in the bytes is believed beyond the numbers.

* The evidence of an object is not written. A ``Gram`` or a
  ``QuadraticProblem`` loads with evidence NONE and, by default, is
  verified there and then (``Gram.check``, ``establish_psd``), so what is
  returned is VERIFIED or the load fails. ``verify=False`` returns it
  unverified, with evidence NONE.
* A ``Claim`` is checked with ``certify.verify`` against its own problem.
  A certificate that does not prove what it says, such as a ``PsdResult``
  whose flags do not follow from its matrices, fails the load. A bare
  certificate loads as data: verify it against a problem you trust.
* A schema is validated by ``Schema.from_dict``, including its own version.

Objects that load combine like any others: two ``Gram`` objects with equal
schemas add, and ``SchemaError`` refuses the rest.

Versions
--------

``version`` is the version of this encoding. A reader accepts the versions
it knows and refuses others by number, never by guessing. When the encoding
changes, the version increases by one and a function is registered in
``MIGRATIONS`` that turns a body of the old version into a body of the
next; ``loads`` applies them in sequence, so old bytes stay readable.
``dumps`` writes the current version only. Migrated input is not held to
the canonical-bytes rule of the current version, but everything else is
validated as usual.

Version 2 added the ``lineage`` of a schema (``stats.schema``), which says
which affine map produced derived columns. A version 1 record had none;
its migration gives every schema it holds the empty lineage of measured
columns. Bodies without a schema are unchanged between the two versions.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from fractions import Fraction

from . import certify
from .certify import LinearSystem, SymmetricMatrix
from .core import DcmError, ResourceLimit, is_int
from .learn.quadratic import QuadraticProblem
from .operators import linalg
from .stats.schema import Schema
from .stats.sufficient import Gram

FORMAT = "dcm"
VERSION = 2
MIGRATIONS = {}          # (kind, version) -> function(body) -> body of version + 1

_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?\Z")


class CodecError(DcmError, ValueError):
    """The bytes are not a canonical encoding of a valid object."""


@dataclass(frozen=True)
class Claim:
    """A problem together with the certificate of its result."""

    problem: object
    result: object


# ---- numbers and shapes ---------------------------------------------------


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, Fraction)):
        raise CodecError(f"not an exact number: {type(v).__name__}")
    if isinstance(v, int) or v.denominator == 1:
        return str(int(v))
    return f"{v.numerator}/{v.denominator}"


def _parse(s, what="a number"):
    if not isinstance(s, str) or _NUMBER.match(s) is None:
        raise CodecError(f"{what} must be a decimal integer or 'n/d' string, got {s!r}")
    if "/" in s:
        n, d = s.split("/")
        return Fraction(int(n), int(d))
    return int(s)


def _parse_int(s, what):
    v = _parse(s, what)
    if not isinstance(v, int):
        raise CodecError(f"{what} must be an integer")
    return v


def _small(v, what):
    """A structural integer written as a JSON number."""
    if not is_int(v) or v < 0:
        raise CodecError(f"{what} must be a non-negative integer")
    return v


def _vec(items, what, length=None, parse=_parse):
    if not isinstance(items, list):
        raise CodecError(f"{what} must be a list")
    if length is not None and len(items) != length:
        raise CodecError(f"{what} has {len(items)} entries, expected {length}")
    return [parse(x, what) for x in items]


def _fractions(items, what, length=None):
    return tuple(Fraction(v) for v in _vec(items, what, length))


def _rows(items, what, width=None):
    if not isinstance(items, list):
        raise CodecError(f"{what} must be a list of rows")
    rows = [_fractions(r, what, width) for r in items]
    if rows and any(len(r) != len(rows[0]) for r in rows):
        raise CodecError(f"{what} is ragged")
    return tuple(rows)


def _upper(matrix, what):
    """The upper triangle of a square symmetric matrix. Anything else is
    refused: writing a triangle of it would lose the rest."""
    k = len(matrix)
    if any(len(row) != k for row in matrix):
        raise CodecError(f"{what} is not square")
    if any(matrix[i][j] != matrix[j][i] for i in range(k) for j in range(i)):
        raise CodecError(f"{what} is not symmetric, so it has no encoding; nothing was written")
    return [[_num(matrix[i][j]) for j in range(i, k)] for i in range(k)]


def _from_upper(items, k, what):
    if not isinstance(items, list) or len(items) != k:
        raise CodecError(f"{what} must have {k} rows")
    full = [[0] * k for _ in range(k)]
    for i, row in enumerate(items):
        values = _vec(row, what, k - i)
        for j, v in zip(range(i, k), values):
            full[i][j] = full[j][i] = v
    return full


def _keys(body, expected, what):
    if not isinstance(body, dict) or set(body) != set(expected):
        raise CodecError(f"{what} must have exactly the keys {sorted(expected)}")


def _label(t):
    if isinstance(t, str):
        return ["s", t]
    if is_int(t):
        return ["i", str(t)]
    raise CodecError(f"a term or response label must be a str or an int, got {type(t).__name__}")


def _unlabel(item):
    if not isinstance(item, list) or len(item) != 2 or item[0] not in ("s", "i") \
            or not isinstance(item[1], str):
        raise CodecError("a label is ['s', text] or ['i', integer]")
    return item[1] if item[0] == "s" else _parse_int(item[1], "a label")


def _schema_out(schema):
    return None if schema is None else schema.to_dict()


def _schema_in(data):
    if data is None:
        return None
    try:
        return Schema.from_dict(data)
    except DcmError as exc:
        raise CodecError(f"invalid schema: {exc}") from exc


# ---- encoders and decoders, by kind -----------------------------------------


def _enc_gram(g):
    if not is_int(g.k) or g.k < 1 or len(g.sums) != g.k or len(g.cross) != g.k:
        raise CodecError("the sums and cross-products do not match the column count")
    if not is_int(g.n):
        raise CodecError("the observation count is not an int")
    return {"k": g.k, "n": _num(g.n), "sums": [_num(v) for v in g.sums],
            "cross": _upper(g.cross, "the matrix of cross-products"),
            "schema": _schema_out(g.schema)}


def _dec_gram(body, verify):
    _keys(body, ("k", "n", "sums", "cross", "schema"), "a gram")
    k = _small(body["k"], "k")
    if k < 1:
        raise CodecError("k must be at least 1")
    g = Gram.untrusted(_parse_int(body["n"], "n"), _vec(body["sums"], "sums", k),
                       _from_upper(body["cross"], k, "cross"), _schema_in(body["schema"]))
    if verify:
        g.check()
    return g


def _enc_problem(p):
    if len(p.h) != len(p.g) or len(p.terms) != len(p.g):
        raise CodecError("G, h and the terms do not match")
    if not is_int(p.n):
        raise CodecError("the observation count is not an int")
    return {"g": _upper(p.g, "G"), "h": [_num(v) for v in p.h], "q": _num(p.q), "n": _num(p.n),
            "terms": [_label(t) for t in p.terms],
            "response": None if p.response is None else _label(p.response),
            "y_sum": None if p.y_sum is None else _num(p.y_sum),
            "schema": _schema_out(p.schema), "intercept": p.intercept}


def _dec_problem(body, verify):
    _keys(body, ("g", "h", "q", "n", "terms", "response", "y_sum", "schema", "intercept"),
          "a quadratic problem")
    if not isinstance(body["terms"], list) or not body["terms"]:
        raise CodecError("terms must be a non-empty list")
    if not isinstance(body["intercept"], bool):
        raise CodecError("intercept must be true or false")
    p = len(body["terms"])
    prob = QuadraticProblem(
        _from_upper(body["g"], p, "g"), _vec(body["h"], "h", p), _parse(body["q"], "q"),
        _parse_int(body["n"], "n"), tuple(_unlabel(t) for t in body["terms"]),
        None if body["response"] is None else _unlabel(body["response"]),
        None if body["y_sum"] is None else _parse(body["y_sum"], "y_sum"),
        _schema_in(body["schema"]), body["intercept"])
    if verify:
        prob = prob.establish_psd()
        if isinstance(prob, ResourceLimit):          # no budget is passed, so this cannot happen
            raise CodecError(str(prob))
    return prob


def _matrix_out(rows):
    return [[_num(v) for v in row] for row in rows]


def _enc_system(s):
    return {"a": _matrix_out(s.a), "h": [_num(v) for v in s.h]}


def _dec_system(body, verify):
    _keys(body, ("a", "h"), "a linear system")
    a = _rows(body["a"], "a")
    if not a or not a[0]:
        raise CodecError("a linear system needs at least one row and one column")
    return LinearSystem(a, _fractions(body["h"], "h", len(a)))


def _enc_symmetric(s):
    m = [list(r) for r in s.m]
    return {"k": len(m), "m": _upper(m, "the matrix")}


def _dec_symmetric(body, verify):
    _keys(body, ("k", "m"), "a symmetric matrix")
    k = _small(body["k"], "k")
    return SymmetricMatrix(tuple(tuple(Fraction(v) for v in row)
                                 for row in _from_upper(body["m"], k, "m")))


def _prime(v):
    v = _parse_int(v, "prime")
    if v < 2:
        raise CodecError("a prime is at least 2")
    return v


def _enc_unique(r):
    return {"solution": [_num(v) for v in r.solution], "prime": _num(r.prime)}


def _dec_unique(body, verify):
    _keys(body, ("solution", "prime"), "a unique solution")
    return linalg.Unique(_fractions(body["solution"], "solution"), _prime(body["prime"]))


def _enc_affine(r):
    return {"particular": [_num(v) for v in r.particular], "basis": _matrix_out(r.basis),
            "rank": r.rank, "prime": _num(r.prime)}


def _dec_affine(body, verify):
    _keys(body, ("particular", "basis", "rank", "prime"), "an affine family")
    particular = _fractions(body["particular"], "particular")
    return linalg.AffineFamily(particular, _rows(body["basis"], "basis", len(particular)),
                               _small(body["rank"], "rank"), _prime(body["prime"]))


def _enc_inconsistent(r):
    return {"witness": [_num(v) for v in r.witness]}


def _dec_inconsistent(body, verify):
    _keys(body, ("witness",), "an inconsistency witness")
    return linalg.Inconsistent(_fractions(body["witness"], "witness"))


def _enc_integer(r):
    return {"b": [_num(v) for v in r.b], "d": _num(r.d), "prime": _num(r.prime)}


def _dec_integer(body, verify):
    _keys(body, ("b", "d", "prime"), "an integer solution")
    return linalg.IntegerSolution(tuple(_vec(body["b"], "b", parse=_parse_int)),
                                  _parse_int(body["d"], "d"), _prime(body["prime"]))


def _enc_psd(r):
    if not isinstance(r.is_psd, bool) or not isinstance(r.is_pd, bool):
        raise CodecError("definiteness flags must be booleans")
    return {"is_psd": r.is_psd, "is_pd": r.is_pd, "rank": r.rank,
            "congruence": _matrix_out(r.congruence), "diagonal": [_num(v) for v in r.diagonal],
            "witness": [_num(v) for v in r.witness]}


def _dec_psd(body, verify):
    _keys(body, ("is_psd", "is_pd", "rank", "congruence", "diagonal", "witness"), "a psd result")
    if not isinstance(body["is_psd"], bool) or not isinstance(body["is_pd"], bool):
        raise CodecError("definiteness flags must be true or false")
    return linalg.PsdResult(body["is_psd"], body["is_pd"], _small(body["rank"], "rank"),
                            _rows(body["congruence"], "congruence"),
                            _fractions(body["diagonal"], "diagonal"),
                            _fractions(body["witness"], "witness"))


def _enc_claim(c):
    if not isinstance(c.problem, (LinearSystem, SymmetricMatrix)):       # what the reader accepts
        raise CodecError("the problem of a claim is a linear system or a symmetric matrix")
    if type(c.result) not in _CERTIFICATES:
        raise CodecError("the result of a claim is a certificate")
    return {"problem": _envelope(c.problem), "result": _envelope(c.result)}


def _dec_claim(body, verify):
    _keys(body, ("problem", "result"), "a claim")
    problem = _open(body["problem"], False, nested=True)
    result = _open(body["result"], False, nested=True)
    if not isinstance(problem, (LinearSystem, SymmetricMatrix)):
        raise CodecError("the problem of a claim is a linear system or a symmetric matrix")
    if type(result) not in _CERTIFICATES:
        raise CodecError("the result of a claim is a certificate")
    if verify:
        verdict = certify.verify(problem, result)
        if not verdict:
            raise CodecError(f"the certificate does not prove its claim: {verdict.reason}")
    return Claim(problem, result)


_CERTIFICATES = (linalg.Unique, linalg.AffineFamily, linalg.Inconsistent, linalg.IntegerSolution,
                 linalg.PsdResult)

_KINDS = {
    "schema": (Schema, lambda s: s.to_dict(), lambda body, verify: _schema_in(body)),
    "gram": (Gram, _enc_gram, _dec_gram),
    "quadratic-problem": (QuadraticProblem, _enc_problem, _dec_problem),
    "linear-system": (LinearSystem, _enc_system, _dec_system),
    "symmetric-matrix": (SymmetricMatrix, _enc_symmetric, _dec_symmetric),
    "unique": (linalg.Unique, _enc_unique, _dec_unique),
    "affine-family": (linalg.AffineFamily, _enc_affine, _dec_affine),
    "inconsistent": (linalg.Inconsistent, _enc_inconsistent, _dec_inconsistent),
    "integer-solution": (linalg.IntegerSolution, _enc_integer, _dec_integer),
    "psd-result": (linalg.PsdResult, _enc_psd, _dec_psd),
    "claim": (Claim, _enc_claim, _dec_claim),
}


# ---- migrations -------------------------------------------------------------


def _v1_schema(body):
    return Schema.upgrade_dict(body)


def _v1_holds_schema(body):
    if isinstance(body, dict) and "schema" in body:
        return {**body, "schema": Schema.upgrade_dict(body["schema"])}
    return body


for _kind in _KINDS:        # version 1 -> 2: schemas gained a lineage; nothing else changed
    MIGRATIONS[(_kind, 1)] = (_v1_schema if _kind == "schema" else
                              _v1_holds_schema if _kind in ("gram", "quadratic-problem") else
                              (lambda body: body))


# ---- envelope ---------------------------------------------------------------


def _envelope(obj):
    for kind, (cls, encode, _) in _KINDS.items():
        if type(obj) is cls:
            try:
                body = encode(obj)
            except CodecError:
                raise
            except (DcmError, AttributeError, TypeError, IndexError) as exc:
                raise CodecError(f"cannot encode this {kind}: {exc}") from exc
            return {"format": FORMAT, "version": VERSION, "kind": kind, "body": body}
    raise CodecError(f"no encoding for objects of type {type(obj).__name__}")


def _bytes(envelope):
    return json.dumps(envelope, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def dumps(obj):
    """The canonical bytes of an object."""
    return _bytes(_envelope(obj))


def digest(obj):
    """SHA-256 of the canonical bytes, in hexadecimal."""
    return hashlib.sha256(dumps(obj)).hexdigest()


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise CodecError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _refuse(text):
    raise CodecError(f"a JSON number that is not an integer is not allowed: {text}")


def _open(envelope, verify, nested=False):
    """Decode an envelope. Returns the object, or (object, migrated) at the
    top level."""
    _keys(envelope, ("format", "version", "kind", "body"), "an encoded object")
    if envelope["format"] != FORMAT:
        raise CodecError(f"format {envelope['format']!r} is not {FORMAT!r}")
    version, kind = envelope["version"], envelope["kind"]
    if not is_int(version) or version < 1:
        raise CodecError("version must be a positive integer")
    if version > VERSION:
        raise CodecError(f"version {version} is newer than this reader, which knows versions "
                         f"1 to {VERSION}")
    if not isinstance(kind, str) or kind not in _KINDS:
        raise CodecError(f"unknown kind {kind!r}")
    body, migrated = envelope["body"], version < VERSION
    for v in range(version, VERSION):
        step = MIGRATIONS.get((kind, v))
        if step is None:
            raise CodecError(f"no migration for kind {kind!r} from version {v}")
        body = step(body)
    try:
        obj = _KINDS[kind][2](body, verify)
    except CodecError:
        raise
    except DcmError as exc:
        raise CodecError(f"invalid {kind}: {exc}") from exc
    except (TypeError, KeyError, IndexError, AttributeError, ValueError) as exc:
        raise CodecError(f"malformed {kind}: {exc}") from exc
    return obj if nested else (obj, migrated)


def loads(data, verify=True):
    """Read canonical bytes back into an object; see the module
    documentation for what is validated. ``CodecError`` on any failure."""
    if isinstance(data, str):
        raise CodecError("loads expects bytes; encode text as ASCII")
    if not isinstance(data, (bytes, bytearray)):
        raise CodecError("loads expects bytes")
    data = bytes(data)
    try:
        envelope = json.loads(data.decode("ascii"), object_pairs_hook=_no_duplicates,
                              parse_float=_refuse, parse_constant=_refuse)
    except UnicodeDecodeError as exc:
        raise CodecError("the bytes are not ASCII") from exc
    except json.JSONDecodeError as exc:
        raise CodecError(f"the bytes are not JSON: {exc}") from exc
    except RecursionError as exc:
        raise CodecError("the bytes nest too deeply") from exc
    obj, migrated = _open(envelope, verify)
    if not migrated and dumps(obj) != data:
        raise CodecError("the bytes are not in canonical form")
    return obj
