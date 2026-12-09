"""Pre-flight verification script (run 24h before workshop or at minute 00).

Usage:
    python scripts/preflight.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request

from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from src.config import CASSETTES_PATH, get_settings
from src.llm_client import LLMClient

console = Console()


class _PingSchema(BaseModel):
    status: str


def main() -> int:
    settings = get_settings()
    checks: list[tuple[str, bool, str]] = []

    # 1. Python version
    py_ok = sys.version_info >= (3, 11)
    checks.append(("Python >= 3.11", py_ok, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"))

    # 2. Env variables
    placeholder_key = settings.api_key.endswith("your-key-here")
    env_ok = bool(settings.api_base_url and settings.api_key and not placeholder_key)
    env_detail = (
        settings.api_base_url
        if env_ok
        else (
            "API_KEY still has placeholder value in .env"
            if placeholder_key
            else "API_KEY missing in .env"
        )
    )
    checks.append((".env API_BASE_URL & API_KEY", env_ok, env_detail))

    client = LLMClient(settings=settings)

    # 3. Proactive OpenRouter key / credit check (/auth/key) per OpenRouter rate-limit docs
    if env_ok:
        try:
            req = urllib.request.Request(
                f"{settings.api_base_url}/auth/key",
                headers={
                    "Authorization": f"Bearer {settings.api_key}",
                    "User-Agent": "shopguard-workshop-preflight/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                key_data = json.loads(r.read().decode()).get("data", {})
            rem = key_data.get("limit_remaining")
            lim = key_data.get("limit")
            usage_val = float(key_data.get("usage") or 0.0)
            is_free = key_data.get("is_free_tier")
            quota_str = (
                f"remaining=${float(rem):.2f} / ${float(lim):.2f} (free_tier={is_free})"
                if rem is not None and lim is not None
                else f"usage=${usage_val:.4f} (free_tier={is_free})"
            )
            checks.append(("API Key Quota (/v1/auth/key)", (rem is None or float(rem) > 0.05), quota_str))
        except Exception as exc:
            checks.append(("API Key Quota (/v1/auth/key)", True, f"skipped ({type(exc).__name__})"))

        # 4. Default model ping
        try:
            resp = client.chat_completion(
                model=settings.default_model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=10,
            )
            checks.append(
                (
                    f"DEFAULT_MODEL ({settings.default_model})",
                    bool(resp.content.strip()),
                    f"reply='{resp.content.strip()[:20]}' ({resp.usage.latency_ms:.0f}ms, ${resp.usage.cost_usd:.6f})",
                )
            )
        except Exception as exc:
            checks.append((f"DEFAULT_MODEL ({settings.default_model})", False, str(exc)[:100]))

        # 5. Judge model structured output ping
        try:
            parsed, usage = client.chat_completion_structured(
                model=settings.judge_model,
                messages=[
                    {"role": "system", "content": "Return JSON with status='ok'."},
                    {"role": "user", "content": "ping"},
                ],
                response_model=_PingSchema,
                max_tokens=30,
            )
            checks.append(
                (
                    f"JUDGE_MODEL structured ({settings.judge_model})",
                    parsed.status.lower() == "ok",
                    f"parsed={parsed.model_dump()} ({usage.latency_ms:.0f}ms, ${usage.cost_usd:.6f})",
                )
            )
        except Exception as exc:
            checks.append((f"JUDGE_MODEL ({settings.judge_model})", False, str(exc)[:100]))

        # 6. Policy model structured output check (when distinct from DEFAULT_MODEL)
        if settings.policy_model != settings.default_model:
            try:
                parsed_p, usage_p = client.chat_completion_structured(
                    model=settings.policy_model,
                    messages=[
                        {"role": "system", "content": "Return JSON with status='ok'."},
                        {"role": "user", "content": "ping"},
                    ],
                    response_model=_PingSchema,
                    max_tokens=30,
                )
                checks.append(
                    (
                        f"POLICY_MODEL structured ({settings.policy_model})",
                        parsed_p.status.lower() == "ok",
                        f"parsed={parsed_p.model_dump()} ({usage_p.latency_ms:.0f}ms, ${usage_p.cost_usd:.6f})",
                    )
                )
            except Exception as exc:
                checks.append((f"POLICY_MODEL ({settings.policy_model})", False, str(exc)[:100]))

    # 7. Offline replay cassettes integrity
    try:
        cassette_data = json.loads(CASSETTES_PATH.read_text(encoding="utf-8"))
        cassette_ok = isinstance(cassette_data, dict) and len(cassette_data) > 0
        checks.append(("Offline replay cassettes", cassette_ok, f"{len(cassette_data)} recorded entries"))
    except Exception as exc:
        checks.append(("Offline replay cassettes", False, str(exc)[:100]))

    # 8. Classic unit tests
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_unit.py", "-q"],
        capture_output=True,
        text=True,
    )
    checks.append(
        (
            "Unit tests (pytest tests/test_unit.py)",
            proc.returncode == 0,
            proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else proc.stderr.strip()[:80],
        )
    )

    table = Table(title="ShopGuard Workshop Pre-Flight Check")
    table.add_column("Check", style="bold")
    table.add_column("Status", justify="center")
    table.add_column("Details", overflow="fold")
    for name, ok, detail in checks:
        table.add_row(name, "[bold green]OK[/bold green]" if ok else "[bold red]FAIL[/bold red]", detail)
    console.print(table)

    all_ok = all(ok for _, ok, _ in checks)
    if all_ok:
        console.print("\n[bold green]READY FOR WORKSHOP![/bold green]")
        return 0
    console.print("\n[bold red]PRE-FLIGHT FAILED — fix errors above before starting.[/bold red]")
    return 1


if __name__ == "__main__":
    sys.exit(main())
