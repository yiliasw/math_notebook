"""Person A starter: parse the DSL into a shared Pydantic AST."""
from pathlib import Path
from lark import Lark, Transformer, UnexpectedInput
from .models import Assignment, BinaryOp, Conversion, Program, Quantity, Variable


GRAMMAR = (Path(__file__).parent / "grammar.lark").read_text(encoding="utf-8")
_PARSER = Lark(GRAMMAR, parser="lalr", lexer="contextual", maybe_placeholders=False)


class BuildAST(Transformer):
    def start(self, children):
        return Program(statements=list(children))
    def target_unit(self, children):
        return "/".join(str(c) for c in children)
    def quantity(self, children):
        return Quantity(value=float(children[0]), unit=str(children[1]))
    def variable(self, children):
        return Variable(name=str(children[0]))
    def parenthesized(self, children):
        return children[0]
    def assignment(self, children):
        return Assignment(name=str(children[0]), expression=children[1])
    def conversion(self, children):
        return Conversion(name=str(children[0]), to_unit=str(children[1]))
    def add(self, children):
        return BinaryOp(op="+", left=children[0], right=children[1])
    def subtract(self, children):
        return BinaryOp(op="-", left=children[0], right=children[1])
    def multiply(self, children):
        return BinaryOp(op="*", left=children[0], right=children[1])
    def divide(self, children):
        return BinaryOp(op="/", left=children[0], right=children[1])

def parse_program(source: str) -> Program:
    """Parse source text; malformed syntax raises SyntaxError with location context."""
    try:
        tree = _PARSER.parse(source)
    except UnexpectedInput as exc:
        raise SyntaxError(
            f"SYNTAX_ERROR at line {exc.line}, column {exc.column}:\n"
            + exc.get_context(source)
        ) from exc
    return BuildAST().transform(tree)
