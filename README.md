# CIS476 Final Project — Units-Aware Science & Math Notebook 

**Team:** Wakil Langley and Yilias Wallace  
**Track:** 9 — Units-Aware Science & Math Notebook


## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the parser

```bash
python main.py examples/01_valid_speed.dsl
```
This prints a JSON AST. It does not calculate the result yet.



## Responsibility split

### Wakil — Language / Parser
- Review and refine `grammar.lark` (write final EBNF in report).
- Own `parser.py` and parser diagnostics.
- Coordinate AST changes in `models.py` with Person B.
- Maintain 10 handwritten DSL example files and syntax tests.

### Yilias — Semantic checker / AI
- Implement `semantics.py`: dimensional type checking, evaluation, unit conversions, and structured errors.
- Add the Gemini/Vertex AI call and structured output mode after the compiler core works.
- Implement the bounded repair loop and diagnostic feedback.
- Build benchmark and evaluation logging.

### Shared
- Agree on AST model and grammar changes before merging.
- Test both accepted and rejected cases.
- Both team members should be able to explain the complete architecture and demo.



## DSL examples
- `speed = 120 km / 1.5 h` then `convert speed to m/s`
- `distance = 3 km + 500 m` then `convert distance to m`
- `bad = 10 m + 5 s` (intended semantic error)

Supported units: m, km, cm, mm, s, min, h, kg, g. Numeric literals currently take one unit. Compound units are supported only as conversion targets (e.g., `m/s`).

## yilias implementation notes (backend)

### Dimensional checker and evaluator

`semantics.py` stores numeric values internally in SI base units with a dimension vector `(length, time, mass)`. Addition/subtraction require matching vectors; multiplication adds exponents; division subtracts exponents; conversions require matching dimensions. The evaluator raises `Diagnostic` objects with `phase`, `error_code`, `message`, `hint`, and `details`.

Try the working examples:

```bash
python main.py examples/01_valid_speed.dsl
python main.py examples/07_invalid_add.dsl
python main.py examples/01_valid_speed.dsl --show-ast
```


Configure a school-approved Google Cloud project with Vertex AI access and Application Default Credentials. Set `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` (default `us-central1`), and optionally `GEMINI_MODEL` in your environment. `.env.example` shows the variable names; do not commit real credentials or secrets. The live Vertex AI connection has not been tested in this starter environment; the AI module is covered with mocked-client tests. A real API call still needs your team's approved project and credentials.

Run the end-to-end AI demo after setup:

```bash
python ai_demo.py "A car travels 120 kilometers in 1.5 hours. Find its speed in meters per second." --mode repair
```

### Bounded repair loop

`repair.py` runs initial generation, parses and verifies the result, and sends structured syntax/semantic diagnostics back to Gemini if it fails. The default is three repair retries (four total model calls including initial generation). It never treats AI output as trusted: the local parser and dimensional checker remain authoritative.



