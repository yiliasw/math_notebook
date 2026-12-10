"""Run the 40-problem benchmark comparing Direct Gemini vs. DSL vs. DSL+Repair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


from notebook.parser import parse_program
from notebook.repair import RepairLimitExceeded, run_with_repair
from notebook.semantics import Diagnostic, verify_and_execute
from notebook.vertex_ai import _generate_text, _model_name, create_vertex_client, generate_dsl

DIRECT_SYSTEM_RULES = """Solve the science or math word problem directly.
Return ONLY a JSON object with no Markdown fences:
- If the problem is physically valid: {"valid": true, "value": <number>, "unit": "<target unit>"}
- If the problem asks for a physically invalid operation or impossible unit conversion: {"valid": false, "error": "<short reason>"}
"""


def _close_enough(pred: float, expected: float, rel_tol: float = 1e-3) -> bool:
    return abs(pred - expected) <= rel_tol * max(abs(expected), 1.0)


def _norm_unit(unit: str | None) -> str:
    return (unit or "").strip().replace(" ", "")


def _eval_direct(problem: dict[str, Any], client: Any, model: str) -> dict[str, Any]:
    raw = _generate_text(
        client=client,
        model=model,
        mode="direct_baseline",
        prompt=problem["prompt"],
        system_instruction=DIRECT_SYSTEM_RULES,
        config={"temperature": 0.0, "max_output_tokens": 256},
        use_cache=False,
    )
    cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"passed": False, "error_code": "JSON_PARSE_ERROR", "raw": raw}

    if not problem["expected_valid"]:
        return {"passed": data.get("valid") is False, "predicted_valid": data.get("valid"), "raw": data}

    if data.get("valid") is not True or not isinstance(data.get("value"), (int, float)):
        return {"passed": False, "raw": data}

    val_ok = _close_enough(float(data["value"]), float(problem["expected_value"]))
    unit_ok = _norm_unit(data.get("unit")) == _norm_unit(problem["expected_unit"])
    return {"passed": val_ok and unit_ok, "value": data["value"], "unit": data.get("unit")}


def _eval_dsl(problem: dict[str, Any], client: Any, model: str) -> dict[str, Any]:
    source = generate_dsl(problem["prompt"], client=client, model=model, use_cache=False)
    try:
        outputs = verify_and_execute(parse_program(source))
    except SyntaxError as exc:
        return {"passed": False, "error_code": "SYNTAX_ERROR", "message": str(exc), "source": source}
    except Diagnostic as exc:
        passed = not problem["expected_valid"]
        return {"passed": passed, "error_code": exc.error_code, "source": source}

    if not problem["expected_valid"]:
        return {"passed": False, "error_code": "FALSE_ACCEPT", "source": source}
    if not outputs:
        return {"passed": False, "error_code": "NO_OUTPUT", "source": source}

    out = outputs[-1]
    val_ok = _close_enough(out.value, float(problem["expected_value"]))
    unit_ok = _norm_unit(out.unit) == _norm_unit(problem["expected_unit"])
    return {"passed": val_ok and unit_ok, "value": out.value, "unit": out.unit, "source": source}


def _eval_repair(problem: dict[str, Any], client: Any, model: str, max_retries: int = 3) -> dict[str, Any]:
    try:
        run = run_with_repair(problem["prompt"], client=client, model=model, max_retries=max_retries, use_cache=False)
    except RepairLimitExceeded as exc:
        err_code = exc.diagnostic.get("error_code", "UNKNOWN")
        passed = (not problem["expected_valid"]) and err_code in {
            "DIMENSION_MISMATCH",
            "CONVERSION_DIMENSION_MISMATCH",
        }
        return {"passed": passed, "attempts": exc.attempts, "repairs": exc.attempts - 1, "error_code": err_code}

    if not problem["expected_valid"]:
        return {"passed": False, "attempts": run.attempts, "repairs": run.repairs, "error_code": "FALSE_ACCEPT"}
    if not run.outputs:
        return {"passed": False, "attempts": run.attempts, "repairs": run.repairs, "error_code": "NO_OUTPUT"}

    out = run.outputs[-1]
    val_ok = _close_enough(out.value, float(problem["expected_value"]))
    unit_ok = _norm_unit(out.unit) == _norm_unit(problem["expected_unit"])
    return {
        "passed": val_ok and unit_ok,
        "attempts": run.attempts,
        "repairs": run.repairs,
        "value": out.value,
        "unit": out.unit,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description="Run the 40-problem Math Notebook benchmark")
    cli.add_argument("--problems", type=Path, default=Path("benchmarks/problems.json"))
    cli.add_argument("--out", type=Path, default=Path("benchmarks/results.jsonl"))
    cli.add_argument("--conditions", nargs="+", choices=["direct", "dsl", "repair"], default=["direct", "dsl", "repair"])
    cli.add_argument("--limit", type=int, default=None, help="Run only the first N problems for quick testing")
    args = cli.parse_args()

    problems = json.loads(args.problems.read_text(encoding="utf-8"))
    if args.limit:
        problems = problems[: args.limit]

    client = create_vertex_client()
    model = _model_name()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    totals = {c: 0 for c in args.conditions}
    try:
        with args.out.open("w", encoding="utf-8") as handle:
            for prob in problems:
                row: dict[str, Any] = {
                    "id": prob["id"],
                    "category": prob["category"],
                    "expected_valid": prob["expected_valid"],
                }
                for cond in args.conditions:
                    if cond == "direct":
                        res = _eval_direct(prob, client, model)
                    elif cond == "dsl":
                        res = _eval_dsl(prob, client, model)
                    else:
                        res = _eval_repair(prob, client, model)
                    row[cond] = res
                    totals[cond] += int(res["passed"])
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                status = " | ".join(f"{c}={'PASS' if row[c]['passed'] else 'FAIL'}" for c in args.conditions)
                print(f"{prob['id']} ({prob['category']}): {status}")
    finally:
        client.close()

    print("\n=== SUMMARY ===")
    for cond in args.conditions:
        pct = 100.0 * totals[cond] / len(problems)
        print(f"{cond:8s}: {totals[cond]}/{len(problems)} ({pct:.1f}%)")

if __name__ == "__main__":
    main()