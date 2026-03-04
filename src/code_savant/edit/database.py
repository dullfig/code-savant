"""Save and load NeuralDB key-residual databases."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from torch import Tensor


def save_database(
    K: Tensor,
    R: Tensor,
    metadata: dict[str, Any],
    out_dir: Path,
    project_name: str,
    facts_path: Path | None = None,
) -> Path:
    """Persist the K and R matrices alongside metadata.

    Writes:
      - ``database.safetensors``  — K and R tensors
      - ``database_meta.json``    — human-readable metadata
      - ``facts.json``            — copy of the source facts (if provided)

    Returns the output directory path.
    """
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    save_file({"K": K.contiguous(), "R": R.contiguous()}, str(out_dir / "database.safetensors"))

    meta = {
        "algorithm": "NeuralDB",
        "project": project_name,
        "num_facts": K.shape[0],
        "d_intermediate": K.shape[1],
        "d_hidden": R.shape[1],
        "created_at": datetime.now(timezone.utc).isoformat(),
        **metadata,
    }
    (out_dir / "database_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    if facts_path and Path(facts_path).exists():
        shutil.copy2(facts_path, out_dir / "facts.json")

    return out_dir


def load_database(db_dir: Path) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Load a NeuralDB from *db_dir*.

    Returns ``(K, R, metadata)``.
    """
    from safetensors.torch import load_file

    db_dir = Path(db_dir)
    db_path = db_dir / "database.safetensors"
    meta_path = db_dir / "database_meta.json"

    if not db_path.exists():
        raise FileNotFoundError(f"No database.safetensors found in {db_dir}")

    tensors = load_file(str(db_path))
    K = tensors["K"]
    R = tensors["R"]

    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return K, R, meta
