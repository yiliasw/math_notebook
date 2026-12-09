"""Shared Canonical AST models for DSL parser and future AI structured output."""
from __future__ import annotations
from typing import Annotated, Literal, Union
from pydantic import BaseModel, Field



class Quantity(BaseModel):
    type: Literal["quantity"] = "quantity"
    value: float
    unit: str



class Variable(BaseModel):
    type: Literal["variable"] = "variable"
    name: str



class BinaryOp(BaseModel):
    type: Literal["binary"] = "binary"
    op: Literal["+", "-", "*", "/"]
    left: "Expression"
    right: "Expression"


# Fix forward recursive annotation below; Expression is a discriminated union.
Expression = Annotated[Union[Quantity, Variable, BinaryOp], Field(discriminator="type")]
BinaryOp.model_rebuild()


class Assignment(BaseModel):
    type: Literal["assignment"] = "assignment"
    name: str
    expression: Expression


class Conversion(BaseModel):
    type: Literal["conversion"] = "conversion"
    name: str
    to_unit: str

Statement = Annotated[Union[Assignment, Conversion], Field(discriminator="type")]
class Program(BaseModel):
    statements: list[Statement]
