"""Person B: dimensional type checker and verified evaluator.

Values are stored internally in SI base units. A dimension is represented as
(length exponent, time exponent, mass exponent). This makes compatibility
checks independent of the unit spelling used in the source program.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from .models import Assignment, BinaryOp, Conversion, Program, Quantity, Variable

Dimension = tuple[int, int, int]

# Unit -> (dimension vector, scale factor to SI base units)
UNIT_TABLE: dict[str, tuple[Dimension, float]] = {
    "m": ((1, 0, 0), 1.0),
    "km": ((1, 0, 0), 1000.0),
    "cm": ((1, 0, 0), 0.01),
    "mm": ((1, 0, 0), 0.001),
    "s": ((0, 1, 0), 1.0),
    "min": ((0, 1, 0), 60.0),
    "h": ((0, 1, 0), 3600.0),
    "kg": ((0, 0, 1), 1.0),
    "g": ((0, 0, 1), 0.001),
}


@dataclass
class Diagnostic(Exception):
    """Structured error safe to show to a user or send to an AI repair prompt."""

    phase: str
    error_code: str
    message: str
    hint: str
    details: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.error_code}: {self.message} Hint: {self.hint}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "error_code": self.error_code,
            "message": self.message,
            "hint": self.hint,
            "details": self.details,
        }


@dataclass(frozen=True)
class QuantityValue:
    """A numeric value represented in SI base units plus its dimensions."""

    si_value: float
    dimensions: Dimension


@dataclass(frozen=True)
class ConversionOutput:
    """A requested conversion result in the target unit."""

    name: str
    value: float
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "value": self.value, "unit": self.unit}

    def __str__(self) -> str:
        return f"{self.name} = {_format_number(self.value)} {self.unit}"


def _format_number(value: float) -> str:
    """Avoid noisy trailing zeros while retaining useful floating precision."""
    if isfinite(value) and value == 0:
        return "0"
    return format(value, ".10g")


def _add_dimensions(left: Dimension, right: Dimension) -> Dimension:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def _subtract_dimensions(left: Dimension, right: Dimension) -> Dimension:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def _parse_unit(unit_spec: str) -> tuple[Dimension, float]:
    """Parse a simple unit or one numerator/denominator pair such as km/h."""
    pieces = unit_spec.split("/")
    if len(pieces) not in (1, 2) or any(not piece for piece in pieces):
        raise Diagnostic(
            phase="semantic",
            error_code="INVALID_UNIT_EXPRESSION",
            message=f"'{unit_spec}' is not a supported unit expression.",
            hint="Use one unit (m, km, s, h, kg, etc.) or a ratio such as m/s.",
            details={"unit": unit_spec},
        )

    unknown = [piece for piece in pieces if piece not in UNIT_TABLE]
    if unknown:
        raise Diagnostic(
            phase="semantic",
            error_code="UNKNOWN_UNIT",
            message=f"Unknown unit(s): {', '.join(unknown)}.",
            hint=f"Supported units are: {', '.join(UNIT_TABLE)}.",
            details={"unit": unit_spec, "unknown_units": unknown},
        )

    numerator_dimensions, numerator_scale = UNIT_TABLE[pieces[0]]
    if len(pieces) == 1:
        return numerator_dimensions, numerator_scale

    denominator_dimensions, denominator_scale = UNIT_TABLE[pieces[1]]
    dimensions = _subtract_dimensions(numerator_dimensions, denominator_dimensions)
    return dimensions, numerator_scale / denominator_scale


def _checked_value(value: float, dimensions: Dimension) -> QuantityValue:
    if not isfinite(value):
        raise Diagnostic(
            phase="semantic",
            error_code="NON_FINITE_RESULT",
            message="The calculation produced a non-finite result.",
            hint="Check the magnitudes of the input quantities and the operation.",
        )
    return QuantityValue(si_value=value, dimensions=dimensions)


def _evaluate_expression(expression: Any, environment: dict[str, QuantityValue]) -> QuantityValue:
    if isinstance(expression, Quantity):
        dimensions, scale = _parse_unit(expression.unit)
        value = expression.value * scale
        if not isfinite(value):
            raise Diagnostic(
                phase="semantic",
                error_code="NON_FINITE_VALUE",
                message="The quantity is outside the supported numeric range.",
                hint="Use a smaller finite numeric value.",
                details={"value": expression.value, "unit": expression.unit},
            )
        return QuantityValue(si_value=value, dimensions=dimensions)

    if isinstance(expression, Variable):
        if expression.name not in environment:
            raise Diagnostic(
                phase="semantic",
                error_code="UNDEFINED_VARIABLE",
                message=f"'{expression.name}' is used before it is assigned.",
                hint=f"Assign a value to '{expression.name}' before referencing it.",
                details={"variable": expression.name},
            )
        return environment[expression.name]

    if isinstance(expression, BinaryOp):
        left = _evaluate_expression(expression.left, environment)
        right = _evaluate_expression(expression.right, environment)

        if expression.op in ("+", "-"):
            if left.dimensions != right.dimensions:
                raise Diagnostic(
                    phase="semantic",
                    error_code="DIMENSION_MISMATCH",
                    message=(
                        f"Cannot {('add' if expression.op == '+' else 'subtract')} "
                        f"quantities with dimensions {left.dimensions} and {right.dimensions}."
                    ),
                    hint="Convert both quantities to compatible dimensions before adding or subtracting.",
                    details={
                        "operator": expression.op,
                        "left_dimensions": left.dimensions,
                        "right_dimensions": right.dimensions,
                    },
                )
            result = left.si_value + right.si_value if expression.op == "+" else left.si_value - right.si_value
            return _checked_value(result, left.dimensions)

        if expression.op == "*":
            return _checked_value(
                left.si_value * right.si_value,
                _add_dimensions(left.dimensions, right.dimensions),
            )

        if expression.op == "/":
            if right.si_value == 0:
                raise Diagnostic(
                    phase="semantic",
                    error_code="DIVISION_BY_ZERO",
                    message="A quantity cannot be divided by zero.",
                    hint="Check the denominator and make sure it is nonzero.",
                    details={"operator": "/"},
                )
            return _checked_value(
                left.si_value / right.si_value,
                _subtract_dimensions(left.dimensions, right.dimensions),
            )

        raise Diagnostic(
            phase="semantic",
            error_code="UNSUPPORTED_OPERATOR",
            message=f"Operator '{expression.op}' is not supported.",
            hint="Use +, -, *, or /.",
            details={"operator": expression.op},
        )

    raise Diagnostic(
        phase="semantic",
        error_code="UNSUPPORTED_EXPRESSION",
        message=f"Unsupported expression node: {type(expression).__name__}.",
        hint="Check that the parser produced a supported Canonical AST node.",
    )


def verify_and_execute(program: Program) -> list[ConversionOutput]:
    """Verify every statement and return requested conversions.

    Assignments are evaluated in order and become available to later
    statements. A Diagnostic is raised on the first invalid statement; no
    partial result list is returned for an invalid program.
    """
    environment: dict[str, QuantityValue] = {}
    outputs: list[ConversionOutput] = []

    for statement in program.statements:
        if isinstance(statement, Assignment):
            environment[statement.name] = _evaluate_expression(statement.expression, environment)
            continue

        if isinstance(statement, Conversion):
            if statement.name not in environment:
                raise Diagnostic(
                    phase="semantic",
                    error_code="UNDEFINED_VARIABLE",
                    message=f"Cannot convert '{statement.name}' because it has not been assigned.",
                    hint=f"Assign a value to '{statement.name}' before converting it.",
                    details={"variable": statement.name},
                )

            target_dimensions, target_scale = _parse_unit(statement.to_unit)
            source_value = environment[statement.name]
            if source_value.dimensions != target_dimensions:
                raise Diagnostic(
                    phase="semantic",
                    error_code="CONVERSION_DIMENSION_MISMATCH",
                    message=(
                        f"Cannot convert '{statement.name}' from dimensions "
                        f"{source_value.dimensions} to '{statement.to_unit}' "
                        f"with dimensions {target_dimensions}."
                    ),
                    hint="Choose a target unit with the same physical dimensions as the source quantity.",
                    details={
                        "variable": statement.name,
                        "target_unit": statement.to_unit,
                        "source_dimensions": source_value.dimensions,
                        "target_dimensions": target_dimensions,
                    },
                )

            outputs.append(
                ConversionOutput(
                    name=statement.name,
                    value=source_value.si_value / target_scale,
                    unit=statement.to_unit,
                )
            )
            continue

        raise Diagnostic(
            phase="semantic",
            error_code="UNSUPPORTED_STATEMENT",
            message=f"Unsupported statement node: {type(statement).__name__}.",
            hint="Check that the parser produced an Assignment or Conversion statement.",
        )

    return outputs
