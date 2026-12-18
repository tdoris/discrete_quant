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
    lineage     which affine map produced these columns from measured
                ones; empty for columns that were measured

Nothing is coerced. A schema is changed only by the explicit operations
here, each of which has an exact counterpart on the statistics: ``select``
(a subset or a reordering of the columns), ``rescale``, ``as_rational`` and
``affine``. ``encoding``, ``missing`` and ``population`` are opaque labels:
they are compared for equality and never interpreted.

Lineage. A column computed from others ("spread" = a - b) is identified by
how it was computed, not by the name it was given: a - b and a + b can
both be called "spread". ``affine`` therefore derives the lineage of the
new columns from

    the source columns: their names, units and scales, the encoding, and
        the source's own lineage;
    the map: one exact coefficient per source column for each new column,
        in the source's column order, and one exact offset per new column;
    the new columns: the name, unit and scale given to each, in the order
        of the map's rows, so that a name is bound to its row,

written canonically (rationals in lowest terms, as strings) and hashed with
SHA-256: ``affine-v1:<64 hex digits>``. The same map applied to two blocks
with equal source schemas gives equal schemas, which merge. A different
coefficient or offset gives a different lineage, which does not, whatever
the new fields are called. Because the new fields are part of the record,
the same rows under swapped names are a different lineage too: otherwise
"spread" could be row 0 in one block and row 1 in another, and a ``select``
would line them up. How the other operations treat it:

    select       keeps the lineage: the columns kept are the same
                 quantities, and within one lineage a field name stands
                 for one row of the map
    rescale      keeps the lineage; the new scale is recorded in the field
    as_rational  keeps the lineage: the domain is not part of a column's
                 identity
    centring     is an affine map with offsets (``Gram.centre``), so blocks
                 centred on different means have different lineages
    composition  a second map starts from the lineage of the first, so the
                 same sequence of maps gives the same lineage

The lineage is conservative. Two different sequences of maps that compose
to the same map get different lineages, as does the identity map. Where
the caller knows two schemas describe the same columns,
``Gram.reinterpret(schema)`` states it; that is the caller's assertion and
nothing checks it.

A schema states what the columns mean, not which observations were
compiled. Two objects with equal schemas can still describe overlapping
data; that is provenance, which a schema does not carry.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from fractions import Fraction

from ..core import DcmError, DimensionError, DomainError, Q, StrictTypeError, is_int

SCHEMA_VERSION = 2            # 2 added ``lineage``; version 1 records load with an empty one
LINEAGE_PREFIX = "affine-v1:"
INTEGER, RATIONAL = "integer", "rational"
DOMAINS = (INTEGER, RATIONAL)
COMPLETE = "complete"


class SchemaError(DcmError, ValueError):
    """Compiled objects with different schemas were combined, or a schema
    does not support the operation asked of it."""


def _ratio(v):
    return f"{v.numerator}/{v.denominator}"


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
    lineage: str = ""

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
        for what in ("encoding", "missing", "population", "lineage"):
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
        if self.lineage != other.lineage:
            out.append("the columns were derived differently (by different affine maps or "
                       f"offsets, or one side is not derived): lineage {self.lineage!r} against "
                       f"{other.lineage!r}")
        return out

    def __setstate__(self, state):
        """Also loads a pickle written before ``lineage`` existed."""
        state = dict(state)
        state.setdefault("lineage", "")
        if state.get("version") == 1:
            state["version"] = SCHEMA_VERSION
        self.__dict__.update(state)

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

    def affine(self, maps, offsets, fields):
        """The schema of new columns computed from these by an affine map:
        new column j = sum_i maps[j][i] * column i + offsets[j]. ``maps``
        has one row per new column and one exact coefficient per column of
        this schema; ``fields`` are the new columns' fields (or names).

        The lineage is derived as the module documentation describes. The
        domain stays integer if it was and every coefficient and offset is
        an integer; the encoding, missing-data policy and population are
        kept."""
        fields = tuple(Field(f) if isinstance(f, str) else f for f in fields)
        maps = [[Fraction(Q(c)) for c in row] for row in maps]
        offsets = [Fraction(Q(c)) for c in offsets]
        if not maps or len(offsets) != len(maps) or len(fields) != len(maps):
            raise DimensionError("one map row, one offset and one field per new column is required")
        if any(len(row) != len(self.fields) for row in maps):
            raise DimensionError("a map row needs one coefficient per existing column")
        record = {
            "source": {"fields": self.to_dict()["fields"], "encoding": self.encoding,
                       "lineage": self.lineage},
            "maps": [[_ratio(c) for c in row] for row in maps],
            "offsets": [_ratio(c) for c in offsets],
            # which row each new field names: without this, the same map under swapped
            # names would share a lineage, and a select could align unlike columns
            "fields": [{"name": f.name, "unit": f.unit, "scale": _ratio(f.scale)} for f in fields],
        }
        text = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        lineage = LINEAGE_PREFIX + hashlib.sha256(text.encode("ascii")).hexdigest()
        whole = all(c.denominator == 1 for row in maps for c in row) \
            and all(c.denominator == 1 for c in offsets)
        domain = INTEGER if self.domain == INTEGER and whole else RATIONAL
        return Schema(fields, domain, self.encoding, self.missing, self.population,
                      lineage=lineage)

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
            "lineage": self.lineage,
            "fields": [{"name": f.name, "unit": f.unit,
                        "scale": f"{f.scale.numerator}/{f.scale.denominator}"}
                       for f in self.fields],
        }

    @staticmethod
    def upgrade_dict(data):
        """A record of an earlier schema version as a record of this one.
        Version 1 had no lineage: its columns are taken as measured."""
        if isinstance(data, dict) and data.get("version") == 1 and "lineage" not in data \
                and not isinstance(data.get("version"), bool):
            return {**data, "version": SCHEMA_VERSION, "lineage": ""}
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise StrictTypeError("a schema is loaded from a dict")
        data = cls.upgrade_dict(data)
        expected = {"version", "domain", "encoding", "missing", "population", "lineage", "fields"}
        if set(data) != expected:
            raise SchemaError(f"a schema record has exactly the keys {sorted(expected)}")
        if not is_int(data["version"]) or data["version"] != SCHEMA_VERSION:
            raise SchemaError(f"schema version {data['version']!r} is not supported")
        if not isinstance(data["fields"], list):
            raise SchemaError("schema fields must be a list")
        for what in ("domain", "encoding", "missing", "population", "lineage"):
            if not isinstance(data[what], str):
                raise SchemaError(f"schema {what} must be a string")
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
                   data["population"], data["version"], data["lineage"])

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
