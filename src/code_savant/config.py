"""Global configuration for code-savant."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
DEFAULT_SERVER = "http://localhost:8000"
CONFIG_DIR = Path.home() / ".code-savant"
DATABASES_DIR = CONFIG_DIR / "databases"


@dataclass
class ServerConfig:
    """Configuration for the remote edit/serve server."""

    url: str = DEFAULT_SERVER
    model_name: str = DEFAULT_MODEL
    device: int = 0


@dataclass
class ExtractConfig:
    """Configuration for the extraction pipeline."""

    project_name: str = ""
    max_target_tokens: int = 30
    include_private: bool = False
    file_extensions: list[str] = field(default_factory=lambda: [".py"])


@dataclass
class NeuralDBEditConfig:
    """Configuration for the NeuralDB editing pipeline."""

    target_layer: int = 17
    gamma: float = 0.3
    grad_steps: int = 25
    v_lr: float = 0.5


def load_config(path: Path | None = None) -> dict:
    """Load config from JSON file, falling back to defaults."""
    cfg_path = path or (CONFIG_DIR / "config.json")
    if cfg_path.exists():
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    return {}


def save_config(data: dict, path: Path | None = None) -> None:
    """Save config to JSON file."""
    cfg_path = path or (CONFIG_DIR / "config.json")
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
