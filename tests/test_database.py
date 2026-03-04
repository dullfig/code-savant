"""Tests for NeuralDB save/load (synthetic tensors, no model needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def _torch():
    return pytest.importorskip("torch")


class TestDatabase:
    def test_save_and_load_roundtrip(self, tmp_path: Path):
        torch = _torch()
        pytest.importorskip("safetensors")
        from code_savant.edit.database import save_database, load_database

        n_facts, d_inter, d_hidden = 5, 32, 16
        K = torch.randn(n_facts, d_inter)
        R = torch.randn(n_facts, d_hidden)
        meta = {"base_model": "test-model", "target_layer": 17, "gamma": 0.3}

        out = save_database(K, R, meta, tmp_path / "db_out", "test-project")

        assert (out / "database.safetensors").exists()
        assert (out / "database_meta.json").exists()

        K2, R2, meta2 = load_database(out)
        assert K2.shape == (n_facts, d_inter)
        assert R2.shape == (n_facts, d_hidden)
        assert torch.allclose(K, K2)
        assert torch.allclose(R, R2)
        assert meta2["base_model"] == "test-model"
        assert meta2["project"] == "test-project"
        assert meta2["algorithm"] == "NeuralDB"
        assert meta2["num_facts"] == n_facts

    def test_load_missing_raises(self, tmp_path: Path):
        pytest.importorskip("safetensors")
        from code_savant.edit.database import load_database

        with pytest.raises(FileNotFoundError):
            load_database(tmp_path / "nonexistent")

    def test_facts_copied(self, tmp_path: Path):
        torch = _torch()
        pytest.importorskip("safetensors")
        from code_savant.edit.database import save_database

        K = torch.randn(2, 8)
        R = torch.randn(2, 4)

        facts_file = tmp_path / "facts.json"
        facts_file.write_text(json.dumps({"facts": []}), encoding="utf-8")

        out = save_database(K, R, {}, tmp_path / "db_out", "proj", facts_path=facts_file)
        assert (out / "facts.json").exists()
