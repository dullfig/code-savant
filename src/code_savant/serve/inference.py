"""Generation wrapper for the loaded model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.3
    top_p: float = 0.9
    do_sample: bool = True
    repetition_penalty: float = 1.1


def build_chat_prompt(
    question: str, tokenizer: Any, system_msg: str | None = None
) -> str:
    """Format a question using the model's chat template."""
    messages: list[dict[str, str]] = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": question})

    # Qwen2.5 supports apply_chat_template
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # Fallback: simple format
    parts = []
    for m in messages:
        parts.append(f"{m['role']}: {m['content']}")
    parts.append("assistant:")
    return "\n".join(parts)


def generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    config: GenerationConfig | None = None,
) -> str:
    """Run generation and return the decoded response text."""
    import torch

    cfg = config or GenerationConfig()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature if cfg.do_sample else 1.0,
            top_p=cfg.top_p if cfg.do_sample else 1.0,
            do_sample=cfg.do_sample,
            repetition_penalty=cfg.repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][input_len:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
