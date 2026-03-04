"""Tests for the remote client."""

from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from code_savant.client.remote import RemoteClient


class TestRemoteClient:
    def test_url_construction(self):
        client = RemoteClient("http://myhost:9000/")
        assert client._url("/ask") == "http://myhost:9000/ask"

    def test_url_no_trailing_slash(self):
        client = RemoteClient("http://myhost:9000")
        assert client._url("/health") == "http://myhost:9000/health"

    @patch("httpx.post")
    def test_ask(self, mock_post: MagicMock):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"answer": "The auth middleware is in src/auth/"}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client = RemoteClient("http://localhost:8000")
        result = client.ask("Where is the auth middleware?")

        mock_post.assert_called_once()
        assert result == "The auth middleware is in src/auth/"

    @patch("httpx.get")
    def test_health(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok", "model": "qwen", "database": None}
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        client = RemoteClient()
        result = client.health()
        assert result["status"] == "ok"

    @patch("httpx.get")
    def test_list_databases(self, mock_get: MagicMock):
        mock_resp = MagicMock()
        mock_resp.json.return_value = [{"path": "/databases/v1", "meta": {}}]
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        client = RemoteClient()
        result = client.list_databases()
        assert len(result) == 1

    @patch("httpx.post")
    def test_load_database(self, mock_post: MagicMock):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "ok", "meta": {"project": "test"}}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        client = RemoteClient()
        result = client.load_database("/databases/v1")
        mock_post.assert_called_once()
        assert result["status"] == "ok"
