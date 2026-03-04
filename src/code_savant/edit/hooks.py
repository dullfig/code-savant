"""Gated retrieval hook for NeuralDB inference."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


class GatedRetrievalHook:
    """Attach a neural KV database to an MLP down_proj layer.

    At inference, each token's FFN intermediate vector is compared against
    stored keys via cosine similarity.  When the best match exceeds the
    threshold *gamma*, the corresponding residual is added to the output.

    Reference: "Scaling Knowledge Editing to 100,000 Facts" (Eq. 11-12).
    """

    def __init__(self, K: Tensor, R: Tensor, gamma: float = 0.3):
        if K.shape[0] != R.shape[0]:
            raise ValueError(
                f"K and R must have the same number of rows, "
                f"got {K.shape[0]} vs {R.shape[0]}"
            )
        # Normalise keys once for fast cosine similarity later.
        self._K = K.detach().clone()  # (num_facts, d_intermediate)
        self._K_norm = torch.nn.functional.normalize(self._K, dim=-1)
        self._R = R.detach().clone()  # (num_facts, d_hidden)
        self.gamma = gamma
        self._handle: Any = None

    # ---- hook callback ----------------------------------------------------

    def __call__(
        self,
        module: Any,
        input: tuple[Tensor, ...],
        output: Tensor,
    ) -> Tensor:
        """Forward-hook signature: (module, input, output) -> new_output."""
        # input[0] is the FFN intermediate (key), shape (B, S, d_intermediate)
        keys = input[0]
        B, S, _d = keys.shape

        # Move database tensors to the same device / dtype as the activations
        # (lazy, once per device change).
        if self._K_norm.device != keys.device or self._K_norm.dtype != keys.dtype:
            self._K_norm = self._K_norm.to(device=keys.device, dtype=keys.dtype)
            self._R = self._R.to(device=keys.device, dtype=keys.dtype)

        # Flatten to (B*S, d_intermediate) for batched matmul
        flat_keys = keys.reshape(-1, _d)
        flat_keys_norm = torch.nn.functional.normalize(flat_keys, dim=-1)

        # Cosine similarity: (B*S, num_facts)
        cos_sim = flat_keys_norm @ self._K_norm.T

        # Gated retrieval: best match per token
        max_sim, best_idx = cos_sim.max(dim=-1)  # (B*S,)

        # Build residual to add (zero where below threshold)
        residuals = self._R[best_idx]  # (B*S, d_hidden)
        mask = (max_sim > self.gamma).unsqueeze(-1)  # (B*S, 1)
        delta = residuals * mask  # zero out below-gamma rows

        # Reshape and add
        delta = delta.reshape(B, S, -1)
        return output + delta

    # ---- lifecycle --------------------------------------------------------

    def register(self, module: torch.nn.Module) -> None:
        """Attach this hook to *module* (typically ``down_proj``)."""
        if self._handle is not None:
            self._handle.remove()
        self._handle = module.register_forward_hook(self)

    def remove(self) -> None:
        """Detach the hook cleanly."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
