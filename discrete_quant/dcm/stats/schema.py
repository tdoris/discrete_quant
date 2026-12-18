"""What the columns of a compiled statistic mean.

Two accumulators with the same number of columns can be added as matrices
whatever their columns are. The sum describes a dataset only when the
columns are the same quantities, in the same order, in the same units and
at the same scale, and the observations were selected by the same rules.
A ``Schema`` records those facts, and a compiled object that carries one
combines only with an object whose schema is equal.

    field       name, unit and scale of one column: a stored value v
                denotes v / scale units
    domain      "integer" or "rational": the values a column may hold
    encoding    identifier and version of the rule that produced the
                stored values from the source data
    missing     the missing-data policy, by default "complete" (only rows
                with every column present were admitted)
    population  what one observation is

Nothing is coerced. A schema is changed only by the explicit operations
here, each of which has an exact counterpart on the statistics: ``select``
(a subset or a reordering of the columns), ``rescale`` and ``as_rational``.
``encoding``, ``missing`` and ``population`` are opaque labels: they are
compared for equality and never interpreted.

A schema states what the columns mean, not which observations were
compiled. Two objects with equal schemas can still describe overlapping
data; that is provenance, which a schema does not carry.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from fractions import Fraction

from ..core import DcmError, DimensionError, DomainError, Q, StrictTypeError, is_int

SCHEMA_VERSION = 1
INTEGER, RATIONAL = "integer", "rational"
DOMAINS = (INTEGER, RATIONAL)
COMPLETE = "complete"


class SchemaError(DcmError, ValueError):
    """Compiled objects with different schemas were combined, or a schema
    does not support the operation asked of it."""


def _text(value, what):
    if not isinstance(value, str):
        raise StrictTypeError(f"{what} must be a str")
    return value


@dataclass(frozen=True)
class Field:
    """One column: a stored value v denotes v / ``scale`` of ``unit``."""

    name: str
    unit: str = ""
    scale: Fraction = Fraction(1)

    def __post_init__(self):
        if not _text(self.name, "a field name"):
            raise DomainError("a field name cannot be empty")
        _text(self.unit, "a field unit")
        scale = Fraction(Q(self.scale))
        if scale <= 0:
            raise DomainError("a field scale must be positive")
        object.__setattr__(self, "scale", scale)


@dataclass(frozen=True)
class Schema:
    fields: tuple
    domain: str = RATIONAL
    encoding: str = ""
    missing: str = COMPLETE
    population: str = ""
    version: int = SCHEMA_VERSION

    def __post_init__(self):
        fields = tuple(Field(f) if isinstance(f, str) else f for f in self.fields)
        if not fields:
            raise DimensionError("a schema needs at least one field")
        if any(not isinstance(f, Field) for f in fields):
            raise StrictTypeError("schema fields must be Field objects or names")
        names = [f.name for f in fields]
        if len(set(names)) != len(names):
            raise DomainError("field names must be distinct")
        object.__setattr__(self, "fields", fields)
        if self.domain not in DOMAINS:
            raise DomainError(f"domain must be one of {DOMAINS}")
        for what in ("encoding", "missing", "population"):
            _text(getattr(self, what), what)
        if not is_int(self.version):
            raise StrictTypeError("a schema version must be an int")
        if self.version != SCHEMA_VERSION:
            raise SchemaError(f"schema version {self.version} is not supported (this is version "
                              f"{SCHEMA_VERSION})")

    # -- reading --------------------------------------------------------------

    @property
    def names(self):
        return tuple(f.name for f in self.fields)

    @property
    def scales(self):
        return tuple(f.scale for f in self.fields)

    def __len__(self):
        return len(self.fields)

    def index(self, name):
        for i, f in enumerate(self.fields):
            if f.name == name:
                return i
        raise SchemaError(f"no field named {name!r}; the fields are {list(self.names)}")

    def differences(self, other):
        """The ways in which ``other`` differs, as a list of sentences."""
        out = []
        if self.names != other.names:
            if sorted(self.names) == sorted(other.names):
                out.append(f"the fields are in a different order: {list(self.names)} against "
                           f"{list(other.names)}")
            else:
                out.append(f"the fields differ: {list(self.names)} against {list(other.names)}")
        else:
            for a, b in zip(self.fields, other.fields):
                if a.unit != b.unit:
                    out.append(f"field {a.name!r} has unit {a.unit!r} against {b.unit!r}")
                if a.scale != b.scale:
                    out.append(f"field {a.name!r} has scale {a.scale} against {b.scale}")
        for what in ("domain", "encoding", "missing", "population", "version"):
            x, y = getattr(self, what), getattr(other, what)
            if x != y:
                out.append(f"{what} is {x!r} against {y!r}")
        return out

    # -- explicit conversions -------------------------------------------------

    def select(self, names):
        """The schema of a subset or reordering of the columns."""
        names = list(names)
        if len(set(names)) != len(names):
            raise SchemaError("a column can be selected only once")
        return replace(self, fields=tuple(self.fields[self.index(n)] for n in names))

    def rescale(self, scales):
        """The schema with new scales for the named fields. Returns the
        schema and, per field, the factor new / old by which stored values
        are multiplied."""
        scales = {name: Fraction(Q(s)) for name, s in dict(scales).items()}
        for name in scales:
            self.index(name)
        fields, factors = [], []
        for f in self.fields:
            new = scales.get(f.name, f.scale)
            if new <= 0:
                raise DomainError("a field scale must be positive")
            factors.append(new / f.scale)
            fields.append(replace(f, scale=new))
        if self.domain == INTEGER and any(x.denominator != 1 for x in factors):
            raise SchemaError("rescaling by a non-integer factor leaves the integer domain; "
                              "convert with as_rational() first")
        return replace(self, fields=tuple(fields)), factors

    def as_rational(self):
        return replace(self, domain=RATIONAL)

    # -- serialisation --------------------------------------------------------

    def to_dict(self):
        """A plain structure of strings, ints and lists. Scales are written
        as "numerator/denominator" so that no number passes through a float."""
        return {
            "version": self.version,
            "domain": self.domain,
            "encoding": self.encoding,
            "missing": self.missing,
            "population": self.population,
            "fields": [{"name": f.name, "unit": f.unit,
                        "scale": f"{f.scale.numerator}/{f.scale.denominator}"}
                       for f in self.fields],
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise StrictTypeError("a schema is loaded from a dict")
        expected = {"version", "domain", "encoding", "missing", "population", "fields"}
        if set(data) != expected:
            raise SchemaError(f"a schema record has exactly the keys {sorted(expected)}")
        if not is_int(data["version"]) or data["version"] != SCHEMA_VERSION:
            raise SchemaError(f"schema version {data['version']!r} is not supported")
        if not isinstance(data["fields"], list):
            raise SchemaError("schema fields must be a list")
        fields = []
        for item in data["fields"]:
            if not isinstance(item, dict) or set(item) != {"name", "unit", "scale"}:
                raise SchemaError("a field record has exactly the keys name, unit and scale")
            scale = item["scale"]
            if not isinstance(scale, str) or "/" not in scale:
                raise SchemaError("a field scale is written as 'numerator/denominator'")
            try:
                value = Q(scale)
            except (DcmError, ZeroDivisionError) as exc:
                raise SchemaError(f"not a scale: {scale!r}") from exc
            fields.append(Field(item["name"], item["unit"], value))
        return cls(tuple(fields), data["domain"], data["encoding"], data["missing"],
                   data["population"], data["version"])

    def digest(self):
        """A stable identifier of the schema: SHA-256 of its canonical JSON."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(text.encode("ascii")).hexdigest()


def require_same(a, b, what="statistics"):
    """Raise ``SchemaError`` unless two compiled objects may be combined:
    both without a schema, or both with equal schemas."""
    if a is None and b is None:
        return
    if a is None or b is None:
        raise SchemaError(f"{what} with a declared schema cannot be combined with {what} that "
                          "have none; declare the schema of the other first")
    if a != b:
        raise SchemaError(f"{what} have different schemas: " + "; ".join(a.differences(b)))
