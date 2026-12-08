"""Settings, all overridable from the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("AVM_DATABASE_URL", "postgresql://avm:avm@localhost:5582/avm"))
    today: date = field(default_factory=lambda: date.fromisoformat(_env("AVM_TODAY", "2026-11-30")))
    world: str = field(default_factory=lambda: _env("AVM_WORLD", "full"))
    broker_api_key: str = field(default_factory=lambda: _env("AVM_BROKER_API_KEY", "dev-broker-key"))
    pipedrive_base_url: str = field(default_factory=lambda: _env("AVM_PIPEDRIVE_BASE_URL", "http://localhost:8302"))
    pipedrive_api_token: str = field(default_factory=lambda: _env("AVM_PIPEDRIVE_API_TOKEN", "dev-pipedrive-token"))
    webhook_user: str = field(default_factory=lambda: _env("AVM_WEBHOOK_USER", "pipedrive"))
    webhook_password: str = field(default_factory=lambda: _env("AVM_WEBHOOK_PASSWORD", "dev-webhook-password"))
    public_api_url: str = field(default_factory=lambda: _env("AVM_PUBLIC_API_URL", "http://api:8000"))
    allowed_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        o.strip() for o in _env("AVM_ALLOWED_ORIGINS", "http://localhost:8301,http://127.0.0.1:8301").split(",") if o.strip()))
    rate_limit_per_minute: int = field(default_factory=lambda: int(_env("AVM_RATE_LIMIT_PER_MINUTE", "5")))
    lgbm_threads: int = field(default_factory=lambda: int(_env("AVM_LGBM_THREADS", "4")))


def settings() -> Settings:
    return Settings()
