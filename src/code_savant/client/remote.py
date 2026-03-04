"""HTTP client for communicating with the code-savant server."""

from __future__ import annotations

from typing import Any

import httpx


class RemoteClient:
    """Synchronous client that talks to the code-savant FastAPI server."""

    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def ask(
        self,
        question: str,
        max_tokens: int = 256,
        temperature: float = 0.3,
        system_prompt: str | None = None,
    ) -> str:
        """Send a question and return the answer text."""
        payload: dict[str, Any] = {
            "question": question,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system_prompt:
            payload["system_prompt"] = system_prompt

        resp = httpx.post(self._url("/ask"), json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()["answer"]

    def health(self) -> dict[str, Any]:
        """Check server health."""
        resp = httpx.get(self._url("/health"), timeout=10)
        resp.raise_for_status()
        return resp.json()

    def load_database(self, database_dir: str) -> dict[str, Any]:
        """Tell the server to load a specific NeuralDB."""
        resp = httpx.post(
            self._url("/load-database"),
            json={"database_dir": database_dir},
            timeout=300,
        )
        resp.raise_for_status()
        return resp.json()

    def list_databases(self) -> list[dict[str, Any]]:
        """List available databases on the server."""
        resp = httpx.get(self._url("/databases"), timeout=30)
        resp.raise_for_status()
        return resp.json()
