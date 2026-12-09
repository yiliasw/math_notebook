"""Command-line runner: parse, verify, and execute a Math Notebook DSL file."""
import argparse
import json
from pathlib import Path

from notebook.parser import parse_program
from notebook.semantics import Diagnostic, verify_and_execute


def main():
    cli = argparse.ArgumentParser(description="Run a Units-Aware Math Notebook DSL file")
    cli.add_argument("file", type=Path, help="Path to a .dsl program")
    cli.add_argument("--show-ast", action="store_true", help="Print the Canonical AST before results")
    args = cli.parse_args()

    source = args.file.read_text(encoding="utf-8")
    try:
        program = parse_program(source)
        if args.show_ast:
            print("CANONICAL AST")
            print(program.model_dump_json(indent=2))
        outputs = verify_and_execute(program)
    except SyntaxError as exc:
        print(json.dumps({"phase": "syntax", "error_code": "SYNTAX_ERROR", "message": str(exc)}, indent=2))
        raise SystemExit(1)
    except Diagnostic as exc:
        print(json.dumps(exc.to_dict(), indent=2))
        raise SystemExit(2)

    print("VERIFICATION PASSED")
    if outputs:
        for output in outputs:
            print(output)
    else:
        print("Program contains valid assignments but no conversion/output statement.")


if __name__ == "__main__":
    main()
