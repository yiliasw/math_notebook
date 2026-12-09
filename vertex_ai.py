"""Gemini integration through the Google Gen AI SDK on Vertex AI.

The SDK import is lazy so the local parser/checker can run without Google Cloud
credentials or the optional google-genai package installed.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import Program

DSL_SYSTEM_RULES = """You translate science and math word problems into the Math Notebook DSL.
Return only DSL source code, with no Markdown fences and no explanatory prose.
Use only these units: m, km, cm, mm, s, min, h, kg, g.
Every numeric literal must have exactly one explicit unit.
Supported operators are +, -, *, and /; use parentheses when needed.
Use assignments in the form name = expression.
Use conversions in the form convert name to unit or unit/unit.
Do not invent missing measurements. If the problem is underspecified, return a
single comment beginning with # NEEDS_CLARIFICATION: explaining what is missing.
Do not calculate the final answer yourself; express the calculation in the DSL.
"""

AST_SYSTEM_RULES = """Translate the science or math word problem into the Math Notebook
Canonical AST. Use only supported statement/expression types and supported units.
Every numeric quantity must include one explicit unit. Use assignments and
conversion statements where appropriate. Do not solve or execute the problem.
Do not invent missing measurements; represent only what the problem supports.
"""

# Small process-local cache: it avoids duplicate requests during development.
# It is intentionally not persisted to disk and never stores the original prompt.
_RESPONSE_CACHE: dict[str, str] = {}


def clear_response_cache() -> None:
    """Clear the in-memory Gemini response cache (useful between evaluations)."""
    _RESPONSE_CACHE.clear()


def _cache_key(mode: str, model: str, prompt: str, system_instruction: str) -> str:
    raw = "\0".join((mode, model, system_instruction, prompt)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def record_usage(response: Any, *, mode: str, model: str, prompt: str) -> None:
    """Append token metadata to JSONL without storing the prompt or its contents."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return
    log_path = Path(os.getenv("MATH_NOTEBOOK_USAGE_LOG", "logs/ai_usage.jsonl"))
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "model": model,
        "request_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        "prompt_tokens": getattr(usage, "prompt_token_count", None),
        "candidate_tokens": getattr(usage, "candidates_token_count", None),
        "total_tokens": getattr(usage, "total_token_count", None),
    }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _generate_text(
    *, client: Any, model: str, mode: str, prompt: str,
    system_instruction: str, config: dict[str, Any], use_cache: bool = True,
) -> str:
    key = _cache_key(mode, model, prompt, system_instruction)
    if use_cache and key in _RESPONSE_CACHE:
        return _RESPONSE_CACHE[key]
    request_config = {**config, "system_instruction": system_instruction}
    response = client.models.generate_content(
        model=model, contents=prompt, config=request_config
    )
    record_usage(response, mode=mode, model=model, prompt=prompt)
    text = _response_text(response)
    if use_cache:
        _RESPONSE_CACHE[key] = text
    return text


def create_vertex_client():
    """Create an authenticated Vertex AI client using environment variables.

    Requires Application Default Credentials and GOOGLE_CLOUD_PROJECT.
    GOOGLE_CLOUD_LOCATION defaults to 'us-central1'.
    """
    project = os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT before using Gemini on Vertex AI.")

    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The optional Google Gen AI SDK is missing. Install it with: "
            "python -m pip install 'google-genai>=3,<4'"
        ) from exc

    return genai.Client(
        enterprise=True,
        project=project,
        location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
    )


def _model_name(model: str | None = None) -> str:
    return model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def _response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Gemini returned an empty text response.")
    return text.strip()


def generate_dsl(
    problem: str, *, client: Any | None = None, model: str | None = None,
    use_cache: bool = True,
) -> str:
    """Condition A: ask Gemini for DSL text, later parsed by Lark."""
    if not problem.strip():
        raise ValueError("Problem text cannot be empty.")
    client = client or create_vertex_client()
    selected_model = _model_name(model)
    return _generate_text(
        client=client,
        model=selected_model,
        mode="dsl",
        prompt=f"Translate this word problem into Math Notebook DSL:\n{problem}",
        system_instruction=DSL_SYSTEM_RULES,
        config={"temperature": 0.0, "max_output_tokens": 1024},
        use_cache=use_cache,
    )


def generate_ast(
    problem: str, *, client: Any | None = None, model: str | None = None,
    use_cache: bool = True,
) -> Program:
    """Condition B: ask Gemini for schema-constrained JSON matching the AST."""
    if not problem.strip():
        raise ValueError("Problem text cannot be empty.")
    client = client or create_vertex_client()
    selected_model = _model_name(model)
    generated_json = _generate_text(
        client=client,
        model=selected_model,
        mode="ast",
        prompt=f"Translate this word problem into the Canonical AST:\n{problem}",
        system_instruction=AST_SYSTEM_RULES,
        config={
            "response_mime_type": "application/json",
            "response_schema": Program,
            "temperature": 0.0,
            "max_output_tokens": 2048,
        },
        use_cache=use_cache,
    )

    # Validate locally even when the API is configured for structured output.
    # This keeps the compiler's AST contract authoritative.
    return Program.model_validate_json(generated_json)
