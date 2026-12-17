"""Centralized environment-driven configuration for the Request Triage Agent."""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    llm_provider: str = "ollama"
    ollama_model: str = "qwen2.5:7b"
    ollama_base_url: str = "http://localhost:11434"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_timeout_seconds: float = 30.0

    mcp_server_command: str = field(default_factory=lambda: sys.executable)
    mcp_server_args: list[str] = field(default_factory=lambda: ["-m", "mcp_server.server"])
    mcp_request_timeout_seconds: float = 15.0
    mcp_max_results: int = 3
    policies_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "policies")
    log_level: str = "INFO"


def load_settings(env_file: Path | None = None) -> Settings:
    """Load configuration from `.env` (if present) and environment variables."""
    dotenv_path = env_file or (PROJECT_ROOT / ".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    raw_cmd = os.getenv("MCP_SERVER_COMMAND", "").strip()
    server_cmd = raw_cmd if raw_cmd and raw_cmd.lower() != "auto" else sys.executable

    raw_args = os.getenv("MCP_SERVER_ARGS", "-m mcp_server.server").strip()
    server_args = shlex.split(raw_args) if raw_args else ["-m", "mcp_server.server"]

    raw_policies_dir = os.getenv("POLICIES_DIR", "").strip()
    policies_dir = Path(raw_policies_dir) if raw_policies_dir else (PROJECT_ROOT / "policies")

    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        mcp_server_command=server_cmd,
        mcp_server_args=server_args,
        mcp_request_timeout_seconds=float(os.getenv("MCP_REQUEST_TIMEOUT_SECONDS", "15")),
        mcp_max_results=int(os.getenv("MCP_MAX_RESULTS", "3")),
        policies_dir=policies_dir,
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )
