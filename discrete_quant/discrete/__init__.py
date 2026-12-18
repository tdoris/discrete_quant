"""Discrete Market Geometry: exact integer/rational core (Track A).

Strict mode is the only mode here: no binary floating point inside the core.
Floats appear only through the explicit ``to_float`` boundary methods.
"""

from .clocks import (
    DIRECTIONAL,
    DISPLACEMENT,
    VIRTUAL,
    ClockSpec,
    DirectionalChangeClock,
    DirectionalEvent,
    DisplacementClock,
    Event,
    JointDisplacementClock,
    JointEvent,
    VirtualCrossingClock,
    event_spectrum,
    event_stream,
    make_clock,
)
from .dependence import (
    DIRECTIONS,
    MISSING,
    Agreement,
    Bands,
    CountTable,
    CountTensor,
    Direction,
    KendallCounts,
    compare_kendall,
    compare_mutual_information,
    direction,
    directional_agreement,
    kendall_counts,
    kendall_tau_b,
    lagged_table,
)
from .errors import (
    DiscreteError,
    LadderVersionError,
    OffLadderError,
    ScaleMismatchError,
    SchemaError,
    StrictTypeError,
    UndefinedError,
    UnitMismatchError,
)
from .ladder import (
    Ladder,
    TickState,
    decode_price,
    encode_price,
    monetary_distance,
    tick_distance,
)
from .moments import (
    BitBounds,
    Moments,
    RationalMoments,
    RollingMoments,
    compare_correlation,
    compare_correlations,
    correlation_above,
    moment_bit_bounds,
    pair_schema,
)
from .money import Money
from .paths import (
    PathStats, log_coordinates, log_coordinates_from_returns, money_coordinates, tick_coordinates,
)
from .registry import CorporateAction, RuleSet, RulesRegistry, decimal_ladder, snap_units
from .storage import UNDEFINED, Column, read_table, run_manifest, write_table
from .radical import RadicalRatio
from .rational import Ordering, Rational, compare_rational, div_round_half_even
from .risk import (
    GramAccumulator,
    OlsResult,
    PsdResult,
    compare_portfolio_variance,
    diagonal_target,
    historical_es,
    historical_var,
    ols,
    psd_check,
    quadratic_form,
    scenario_pnl,
    shrink,
    solve_exact,
    volatility_within_budget,
)
from .returns import (
    ScaledInt,
    common_denominator,
    gross_return,
    log_bin,
    log_state,
    net_return,
    quantise_return,
)

__all__ = [
    "DIRECTIONAL", "DISPLACEMENT", "VIRTUAL", "ClockSpec", "DirectionalChangeClock",
    "DirectionalEvent", "DisplacementClock", "Event", "JointDisplacementClock",
    "JointEvent", "VirtualCrossingClock", "event_spectrum", "event_stream", "make_clock",
    "PathStats", "log_coordinates", "log_coordinates_from_returns", "money_coordinates",
    "tick_coordinates",
    "CorporateAction", "RuleSet", "RulesRegistry", "decimal_ladder", "snap_units",
    "UNDEFINED", "Column", "read_table", "run_manifest", "write_table",
    "DIRECTIONS", "MISSING", "Agreement", "Bands", "CountTable", "CountTensor",
    "Direction", "KendallCounts", "compare_kendall", "compare_mutual_information",
    "direction", "directional_agreement", "kendall_counts", "kendall_tau_b",
    "lagged_table",
    "GramAccumulator", "OlsResult", "PsdResult", "compare_portfolio_variance",
    "diagonal_target", "historical_es", "historical_var", "ols", "psd_check",
    "quadratic_form", "scenario_pnl", "shrink", "solve_exact",
    "volatility_within_budget",
    "BitBounds", "DiscreteError", "Ladder", "LadderVersionError", "Moments",
    "Money", "OffLadderError", "Ordering", "RadicalRatio", "Rational", "RationalMoments",
    "RollingMoments", "ScaleMismatchError", "ScaledInt", "StrictTypeError",
    "TickState", "UndefinedError", "UnitMismatchError", "compare_correlation",
    "common_denominator", "compare_correlations", "compare_rational", "correlation_above",
    "decode_price", "div_round_half_even", "encode_price", "gross_return",
    "log_bin", "log_state", "moment_bit_bounds", "monetary_distance",
    "net_return", "quantise_return", "tick_distance",
    "SchemaError", "pair_schema",
]
