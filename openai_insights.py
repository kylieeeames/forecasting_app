"""OpenAI-powered explanations for forecast metrics (optional)."""

from __future__ import annotations

import os
from typing import Any


def get_openai_api_key() -> str:
    """Resolve API key: env → Streamlit secrets → openai_config (OpenAI or Groq)."""
    for env_name in ("OPENAI_API_KEY", "GROQ_API_KEY"):
        k = os.environ.get(env_name, "").strip()
        if k:
            return k
    try:
        import streamlit as st

        if hasattr(st, "secrets") and st.secrets:
            for sec_name in ("OPENAI_API_KEY", "GROQ_API_KEY"):
                sec = st.secrets.get(sec_name)
                if sec:
                    return str(sec).strip()
    except Exception:
        pass
    try:
        import openai_config as cfg

        for attr in ("OPENAI_API_KEY", "GROQ_API_KEY"):
            val = getattr(cfg, attr, None)
            if val and str(val).strip():
                return str(val).strip()
    except ImportError:
        pass
    return ""


def _is_groq_api_key(key: str) -> bool:
    """Groq keys start with gsk_. OpenAI keys start with sk- or sk-proj-."""
    return key.strip().startswith("gsk_")


def use_groq_endpoint(api_key: str) -> bool:
    """Whether to call Groq’s base URL. Respects openai_config.LLM_PROVIDER when set."""
    try:
        import openai_config as cfg

        mode = str(getattr(cfg, "LLM_PROVIDER", "auto") or "auto").strip().lower()
    except ImportError:
        mode = "auto"
    if mode == "groq":
        return True
    if mode == "openai":
        return False
    return _is_groq_api_key(api_key)


def llm_routing_label(api_key: str) -> str:
    """Short label for UI: which API will be called."""
    if use_groq_endpoint(api_key):
        return "Groq (`api.groq.com`)"
    return "OpenAI (`api.openai.com`)"


def get_openai_model() -> str:
    try:
        from openai_config import OPENAI_MODEL

        m = str(OPENAI_MODEL).strip()
        return m or "gpt-4o-mini"
    except ImportError:
        return "gpt-4o-mini"


def get_groq_model() -> str:
    try:
        from openai_config import GROQ_MODEL

        m = str(GROQ_MODEL).strip()
        return m or "llama-3.3-70b-versatile"
    except ImportError:
        return "llama-3.3-70b-versatile"


def get_groq_base_url() -> str:
    try:
        from openai_config import GROQ_BASE_URL

        return str(GROQ_BASE_URL).strip() or "https://api.groq.com/openai/v1"
    except ImportError:
        return "https://api.groq.com/openai/v1"


def build_metrics_summary(metrics_rows: list[dict[str, Any]]) -> str:
    lines = []
    for row in metrics_rows:
        name = row.get("Model", "?")
        rmse = row.get("RMSE")
        mae = row.get("MAE")
        mape = row.get("MAPE (%)")
        lines.append(
            f"- {name}: RMSE = {rmse:.6f}, MAE = {mae:.6f}, MAPE = {mape:.2f}%"
        )
    return "\n".join(lines)


def explain_forecast_results(
    *,
    metrics_rows: list[dict[str, Any]],
    target_variable: str,
    forecast_horizon_steps: int,
) -> str:
    """
    Call OpenAI Chat Completions to summarize metrics and compare models.
    Raises on missing key or API errors.
    """
    api_key = get_openai_api_key()
    if not api_key:
        raise ValueError(
            "No API key found. For OpenAI set OPENAI_API_KEY (sk-…). "
            "For Groq set GROQ_API_KEY or put a gsk_ key in OPENAI_API_KEY — "
            "see openai_config.py."
        )

    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "The `openai` package is not installed. Run: pip install openai"
        ) from e

    summary = build_metrics_summary(metrics_rows)
    use_groq = use_groq_endpoint(api_key)
    if use_groq:
        model = get_groq_model()
        base_url = get_groq_base_url()
    else:
        model = get_openai_model()
        base_url = None

    system = (
        "You help users interpret time-series forecasting results. "
        "Be concise, accurate, and educational. "
        "Metrics are computed on a held-out test period (not the future forecast horizon). "
        "RMSE and MAE are in the same units as the target; lower is better. "
        "MAPE is percent error (lower is better); it can be misleading if actuals are near zero. "
        "If only one model is present, explain its metrics without declaring a 'winner'."
    )

    user = f"""Target variable: {target_variable}
Future forecast horizon (steps ahead beyond the sample): {forecast_horizon_steps}

Test-set evaluation metrics (holdout / test period):

{summary}

Please provide:
1) A short plain-language explanation of what these metrics mean in this context.
2) Which model performed better on the test set (if two are shown), and why, using the numbers.
3) One or two caveats (e.g., test length, metric choice, overfitting risk).

Keep the total response under about 200 words. Use short paragraphs or bullet points."""

    if use_groq:
        client = OpenAI(api_key=api_key, base_url=base_url)
    else:
        client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.4,
        max_tokens=600,
    )
    choice = resp.choices[0].message
    text = (choice.content or "").strip()
    if not text:
        raise RuntimeError("The model returned an empty response.")
    return text
