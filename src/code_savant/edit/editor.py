"""NeuralDB editor — build key/residual databases from code facts."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from ..extract.types import CodeFact


class NeuralDBEditor:
    """Build a NeuralDB (K, R matrices) for a set of code facts.

    For each fact:
      1. Forward-pass the prompt, capture FFN intermediate at
         (target_layer, subject_last) → key *k*.
      2. Capture current FFN output at that position → *current_v*.
      3. Optimise *v_hat* via gradient descent so injecting it makes the
         model produce the target text (cross-entropy loss on target tokens).
      4. Residual *r = v_hat − current_v*.

    Usage::

        editor = NeuralDBEditor("Qwen/Qwen2.5-Coder-7B-Instruct", device="cuda:0")
        K, R, meta = editor.build_database(facts)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        device: str | int = 0,
        target_layer: int = 17,
        gamma: float = 0.3,
        grad_steps: int = 25,
        v_lr: float = 0.5,
    ):
        self.model_name = model_name
        self.device = f"cuda:{device}" if isinstance(device, int) else device
        self.target_layer = target_layer
        self.gamma = gamma
        self.grad_steps = grad_steps
        self.v_lr = v_lr

        self._model: Any = None
        self._tokenizer: Any = None

    # ------------------------------------------------------------------ #
    # lazy model loading
    # ------------------------------------------------------------------ #

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map=self.device,
            trust_remote_code=True,
        )
        self._model.eval()

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #

    def _target_mlp(self) -> Any:
        """Return the MLP sub-module at *target_layer*."""
        return self._model.model.layers[self.target_layer].mlp

    def _find_subject_last(self, prompt_ids: Tensor, subject: str) -> int:
        """Return the index of the last token of *subject* inside *prompt_ids*.

        *prompt_ids* is a 1-D tensor of token IDs.
        """
        subject_ids = self._tokenizer.encode(subject, add_special_tokens=False)
        prompt_list = prompt_ids.tolist()
        n = len(subject_ids)
        # Search from the end so we find the last occurrence.
        for i in range(len(prompt_list) - n, -1, -1):
            if prompt_list[i : i + n] == subject_ids:
                return i + n - 1  # last token position
        # Fallback: return last prompt token
        return len(prompt_list) - 1

    # ------------------------------------------------------------------ #
    # core: extract key & optimise residual for one fact
    # ------------------------------------------------------------------ #

    def _process_fact(self, fact: CodeFact) -> tuple[Tensor, Tensor]:
        """Return *(key, residual)* for a single fact."""
        prompt_text = fact.prompt.format(fact.subject)
        target_text = fact.target_new

        tok = self._tokenizer
        prompt_ids = tok.encode(prompt_text, return_tensors="pt").to(self._model.device)
        subj_pos = self._find_subject_last(prompt_ids.squeeze(0), fact.subject)

        mlp = self._target_mlp()

        # ---- step 1 & 2: capture FFN intermediate (key) and output -----
        captured_inter: list[Tensor] = []
        captured_out: list[Tensor] = []

        def _capture_hook(module: Any, inp: tuple, out: Tensor) -> None:
            captured_inter.append(inp[0].detach())
            captured_out.append(out.detach())

        handle = mlp.down_proj.register_forward_hook(_capture_hook)
        with torch.no_grad():
            self._model(prompt_ids)
        handle.remove()

        key = captured_inter[0][0, subj_pos]        # (d_intermediate,)
        current_v = captured_out[0][0, subj_pos]     # (d_hidden,)

        # ---- step 3: optimise v_hat ----
        full_text = prompt_text + target_text
        full_ids = tok.encode(full_text, return_tensors="pt").to(self._model.device)
        prompt_len = prompt_ids.shape[1]

        v_hat = current_v.clone().detach().float().requires_grad_(True)
        optimiser = torch.optim.Adam([v_hat], lr=self.v_lr)

        target_layer_idx = self.target_layer

        for _ in range(self.grad_steps):
            # Hook that injects v_hat at (subj_pos) of the down_proj output
            def _inject_hook(
                module: Any,
                inp: tuple,
                out: Tensor,
                _v=v_hat,
                _pos=subj_pos,
            ) -> Tensor:
                out = out.clone()
                out[0, _pos] = _v.to(out.dtype)
                return out

            h = mlp.down_proj.register_forward_hook(_inject_hook)
            logits = self._model(full_ids).logits  # (1, seq, vocab)
            h.remove()

            # Cross-entropy loss only on target tokens
            shift_logits = logits[0, prompt_len - 1 : -1].float()
            shift_labels = full_ids[0, prompt_len:]
            loss = torch.nn.functional.cross_entropy(shift_logits, shift_labels)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        residual = (v_hat - current_v.float()).detach().half()  # (d_hidden,)
        return key, residual

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    def build_database(
        self, facts: list[CodeFact]
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Build a NeuralDB from a list of facts.

        Returns ``(K, R, metadata)`` where:
          - K: ``(num_facts, d_intermediate)``
          - R: ``(num_facts, d_hidden)``
          - metadata: dict with model/config information
        """
        self._ensure_model()

        keys: list[Tensor] = []
        residuals: list[Tensor] = []

        for i, fact in enumerate(facts):
            k, r = self._process_fact(fact)
            keys.append(k)
            residuals.append(r)

        K = torch.stack(keys)       # (num_facts, d_intermediate)
        R = torch.stack(residuals)  # (num_facts, d_hidden)

        metadata = {
            "base_model": self.model_name,
            "target_layer": self.target_layer,
            "gamma": self.gamma,
            "grad_steps": self.grad_steps,
            "v_lr": self.v_lr,
        }

        return K, R, metadata
