"""Configuration, environment loading, and model pricing table."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
CASSETTES_PATH = DATA_DIR / "replay_cassettes" / "cassettes.json"

load_dotenv(PROJECT_ROOT / ".env")

# Fallback pricing per 1M tokens (USD) when provider doesn't return usage.cost
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1-nano": (0.10, 0.40),
    "openai/gpt-4.1": (2.00, 8.00),
    "meta-llama/llama-3.1-8b-instruct": (0.05, 0.08),
    "mistralai/mistral-small-24b-instruct-2501": (0.10, 0.30),
    "mistralai/mistral-small-24b": (0.10, 0.30),
    "qwen/qwen-2.5-72b-instruct": (0.12, 0.39),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "google/gemini-2.5-flash": (0.15, 0.60),
}


@dataclass(frozen=True)
class Settings:
    api_base_url: str
    api_key: str
    default_model: str
    judge_model: str
    policy_model: str
    request_timeout_s: float = 90.0
    max_retries: int = 3
    default_workers: int = 4


def get_settings() -> Settings:
    return Settings(
        api_base_url=os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/"),
        api_key=os.getenv("API_KEY", "").strip(),
        default_model=os.getenv("DEFAULT_MODEL", "openai/gpt-4o-mini").strip(),
        judge_model=os.getenv("JUDGE_MODEL", "openai/gpt-4.1-mini").strip(),
        policy_model=os.getenv("POLICY_MODEL", "openai/gpt-4o-mini").strip(),
    )


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.50, 1.50))
    return (prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000.0
