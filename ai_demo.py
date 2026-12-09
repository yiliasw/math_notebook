"""End-to-end Gemini demo for Person B (requires approved Vertex AI access)."""
import argparse
import json

from notebook.repair import RepairLimitExceeded, run_with_repair
from notebook.semantics import Diagnostic, verify_and_execute
from notebook.vertex_ai import create_vertex_client, generate_ast, generate_dsl
from notebook.parser import parse_program


def main():
    parser = argparse.ArgumentParser(description="Run the Math Notebook Gemini demo")
    parser.add_argument("problem", help="Science/math word problem in plain English")
    parser.add_argument("--mode", choices=["dsl", "ast", "repair"], default="repair")
    parser.add_argument("--no-cache", action="store_true", help="Force a fresh model request")
    args = parser.parse_args()

    client = create_vertex_client()
    try:
        if args.mode == "dsl":
            source = generate_dsl(args.problem, client=client, use_cache=not args.no_cache)
            print("GENERATED DSL\n" + source)
            program = parse_program(source)
            outputs = verify_and_execute(program)
        elif args.mode == "ast":
            program = generate_ast(args.problem, client=client, use_cache=not args.no_cache)
            print("GENERATED CANONICAL AST\n" + program.model_dump_json(indent=2))
            outputs = verify_and_execute(program)
        else:
            result = run_with_repair(
                args.problem, client=client, max_retries=3, use_cache=not args.no_cache
            )
            print(f"REPAIRS: {result.repairs}; ATTEMPTS: {result.attempts}")
            print("VERIFIED DSL\n" + result.source)
            outputs = result.outputs

        print("\nVERIFICATION PASSED")
        for output in outputs:
            print(output)
        if not outputs:
            print("No conversion/output statement was requested.")
    except (SyntaxError, Diagnostic) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        raise SystemExit(2)
    except RepairLimitExceeded as exc:
        print(json.dumps(exc.diagnostic, indent=2))
        raise SystemExit(3)
    finally:
        client.close()


if __name__ == "__main__":
    main()
