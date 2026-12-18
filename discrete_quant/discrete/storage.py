"""Storage contracts: exact columns, separate undefined values, run manifests.

A table is a set of equal-length columns. Each column declares how its values
are held:

  int64      fixed-width integers with scale metadata (value = stored / scale).
             A value outside int64 is an error; nothing is truncated.
  bigint     arbitrary-precision integers, canonical sign-magnitude bytes.
  rational   canonical numerator/denominator byte pairs (gcd-reduced, den > 0).

Undefined values (a correlation with zero variance, an efficiency with no
movement) are not encoded as a magic number: every column carries its own
list of undefined positions, serialised apart from the values.

The file is deterministic: the same columns and manifest give the same bytes.
The header records a SHA-256 of the payload, and reading verifies it.

``RunManifest`` records what a result was computed from: dataset hashes, the
rules-registry version, the feature specification, the code commit, the
time-zone and session handling, and the partition scheme.
"""

import hashlib
import json
import struct
import subprocess

from .errors import StrictTypeError
from .rational import Rational
from .strict import require_int

MAGIC = b"DMG1\n"
KINDS = ("int64", "bigint", "rational")
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1


class _Undefined:
    __slots__ = ()

    def __repr__(self):
        return "UNDEFINED"


UNDEFINED = _Undefined()


class Column:
    """One column: ``kind``, optional integer ``scale``, and values that are
    ints / Rationals or ``UNDEFINED``."""

    def __init__(self, kind, values, scale=None):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if scale is not None:
            require_int(scale, "scale")
            if scale <= 0:
                raise ValueError("scale must be positive")
            if kind == "rational":
                raise ValueError("a rational column carries its own denominators")
        self.kind, self.scale, self.values = kind, scale, list(values)
        for v in self.values:
            if v is UNDEFINED:
                continue
            if kind == "rational":
                if not isinstance(v, Rational):
                    raise StrictTypeError("a rational column holds Rationals")
            else:
                require_int(v, "column value")
                if kind == "int64" and not INT64_MIN <= v <= INT64_MAX:
                    raise OverflowError(f"{v} does not fit an int64 column; use bigint")

    def __eq__(self, other):
        if not isinstance(other, Column):
            return NotImplemented
        return (self.kind, self.scale, self.values) == (other.kind, other.scale, other.values)

    __hash__ = None

    def rationals(self):
        """Values as exact Rationals (stored / scale), UNDEFINED kept."""
        if self.kind == "rational":
            return list(self.values)
        scale = self.scale or 1
        return [v if v is UNDEFINED else Rational(v, scale) for v in self.values]


def _int_bytes(value):
    """Canonical sign-magnitude: one sign byte (0, 1 = negative), 4-byte
    big-endian length, magnitude big-endian with no leading zero bytes."""
    magnitude = abs(value)
    body = magnitude.to_bytes((magnitude.bit_length() + 7) // 8, "big")
    return bytes([1 if value < 0 else 0]) + struct.pack(">I", len(body)) + body


def _read_int(buf, pos):
    sign = buf[pos]
    if sign not in (0, 1):
        raise ValueError("corrupt integer: bad sign byte")
    (length,) = struct.unpack_from(">I", buf, pos + 1)
    body = buf[pos + 5:pos + 5 + length]
    if len(body) != length or (length and body[0] == 0) or (sign and not length):
        raise ValueError("corrupt or non-canonical integer")
    value = int.from_bytes(body, "big")
    return (-value if sign else value), pos + 5 + length


def encode_rational(r):
    if not isinstance(r, Rational):
        raise StrictTypeError("encode_rational expects a Rational")
    return _int_bytes(r.num) + _int_bytes(r.den)


def decode_rational(buf, pos=0):
    num, pos = _read_int(buf, pos)
    den, pos = _read_int(buf, pos)
    r = Rational(num, den)
    if (r.num, r.den) != (num, den):
        raise ValueError("non-canonical rational: not in lowest terms with a positive denominator")
    return r, pos


def _payload(column):
    defined = [v for v in column.values if v is not UNDEFINED]
    if column.kind == "int64":
        return struct.pack(f"<{len(defined)}q", *defined)
    if column.kind == "bigint":
        return b"".join(_int_bytes(v) for v in defined)
    return b"".join(encode_rational(v) for v in defined)


def _digest(header, body):
    """Digest of the values AND of everything that gives them meaning: kinds,
    scales, row count, which rows are undefined, and the manifest."""
    meta = {k: v for k, v in header.items() if k != "sha256"}
    text = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(text + b"\0" + body).hexdigest()


def dumps(columns, manifest=None):
    """Serialise ``{name: Column}`` (and an optional manifest dict) to bytes."""
    lengths = {len(c.values) for c in columns.values()}
    if len(lengths) > 1:
        raise ValueError("columns must have the same length")
    header = {"rows": lengths.pop() if lengths else 0, "columns": [], "manifest": manifest or {}}
    body = b""
    for name in sorted(columns):
        column = columns[name]
        if not isinstance(column, Column):
            raise StrictTypeError("columns must be Column objects")
        data = _payload(column)
        header["columns"].append({
            "name": name, "kind": column.kind, "scale": column.scale, "bytes": len(data),
            "undefined": [i for i, v in enumerate(column.values) if v is UNDEFINED]})
        body += data
    header["sha256"] = _digest(header, body)
    head = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    return MAGIC + struct.pack(">I", len(head)) + head + body


def loads(data):
    """Inverse of ``dumps``: returns (columns, manifest). Verifies the digest."""
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("not a discrete table")
    (size,) = struct.unpack_from(">I", data, len(MAGIC))
    start = len(MAGIC) + 4
    header = json.loads(data[start:start + size])
    body = data[start + size:]
    if _digest(header, body) != header.get("sha256"):
        raise ValueError("table does not match its recorded digest")
    columns, pos = {}, 0
    for spec in header["columns"]:
        chunk = body[pos:pos + spec["bytes"]]
        if len(chunk) != spec["bytes"]:
            raise ValueError("truncated column")
        pos += spec["bytes"]
        undefined = set(spec["undefined"])
        count = header["rows"] - len(undefined)
        if spec["kind"] == "int64":
            if len(chunk) != 8 * count:
                raise ValueError("int64 column has the wrong size")
            defined = list(struct.unpack(f"<{count}q", chunk))
        else:
            defined, at = [], 0
            for _ in range(count):
                if spec["kind"] == "bigint":
                    value, at = _read_int(chunk, at)
                else:
                    value, at = decode_rational(chunk, at)
                defined.append(value)
            if at != len(chunk):
                raise ValueError("trailing bytes in column")
        it = iter(defined)
        values = [UNDEFINED if i in undefined else next(it) for i in range(header["rows"])]
        columns[spec["name"]] = Column(spec["kind"], values, spec["scale"])
    if pos != len(body):
        raise ValueError("trailing bytes after the last column")
    return columns, header["manifest"]


def write_table(path, columns, manifest=None):
    data = dumps(columns, manifest)
    with open(path, "wb") as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def read_table(path):
    with open(path, "rb") as fh:
        return loads(fh.read())


# -- run manifest -------------------------------------------------------------

def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_commit(path="discrete_quant/discrete"):
    """Short commit id, with '+uncommitted' if the tree under ``path`` is dirty."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", path], capture_output=True,
                               text=True, check=True).stdout.strip()
        return commit + ("+uncommitted" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


REQUIRED = ("datasets", "rules_version", "feature_spec", "code_commit", "timezone", "sessions",
            "partitions")


def run_manifest(datasets, rules_version, feature_spec, timezone, sessions, partitions,
                 commit=None):
    """Everything the spec asks to be recorded for a run, as a JSON-able dict
    with a digest of itself.

    datasets      {name: sha256 hex} of every input file
    rules_version ``RulesRegistry.version`` (or a stated "none")
    feature_spec  JSON-able description of features, thresholds, scales
    timezone      the time zone timestamps are interpreted in
    sessions      how sessions are bounded and reset
    partitions    the train / validation / holdout scheme
    """
    manifest = {"datasets": dict(datasets), "rules_version": rules_version,
                "feature_spec": feature_spec, "code_commit": commit or code_commit(),
                "timezone": timezone, "sessions": sessions, "partitions": partitions}
    for key in REQUIRED:
        if manifest[key] in (None, "", {}, []):
            raise ValueError(f"manifest field {key!r} must be stated")
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["digest"] = hashlib.sha256(text.encode()).hexdigest()[:16]
    return manifest
