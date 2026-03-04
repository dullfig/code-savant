"""Load base model and attach NeuralDB hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class ModelLoader:
    """Manages loading a base HF model and attaching NeuralDB hooks."""

    def __init__(self, model_name: str, device: str = "cuda:0"):
        self.model_name = model_name
        self.device = device
        self.model: Any = None
        self.tokenizer: Any = None
        self.loaded_database: str | None = None
        self._hook: Any = None  # GatedRetrievalHook instance

    def load_base(self) -> None:
        """Load the base model and tokenizer."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model.eval()

    def load_database(self, db_dir: str | Path, target_layer: int = 17, gamma: float = 0.3) -> dict[str, Any]:
        """Load a NeuralDB and install a retrieval hook.

        No model reload — just swap the hook.  Returns the database metadata.
        """
        from ..edit.database import load_database
        from ..edit.hooks import GatedRetrievalHook

        if self.model is None:
            raise RuntimeError("Base model not loaded. Call load_base() first.")

        # Remove any existing hook first
        self.unload_database()

        K, R, meta = load_database(Path(db_dir))

        # Allow metadata to override defaults
        layer = meta.get("target_layer", target_layer)
        g = meta.get("gamma", gamma)

        hook = GatedRetrievalHook(K, R, gamma=g)
        down_proj = self.model.model.layers[layer].mlp.down_proj
        hook.register(down_proj)

        self._hook = hook
        self.loaded_database = str(db_dir)
        return meta

    def unload_database(self) -> None:
        """Detach the current hook, reverting to base model."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.loaded_database = None
