"""Tests for the gated retrieval hook (CPU, no model needed)."""

from __future__ import annotations

import pytest


def _torch():
    return pytest.importorskip("torch")


class TestGatedRetrievalHook:
    def test_no_match_below_gamma(self):
        torch = _torch()
        from code_savant.edit.hooks import GatedRetrievalHook

        d_inter, d_hidden, n_facts = 16, 8, 3
        K = torch.randn(n_facts, d_inter)
        R = torch.randn(n_facts, d_hidden)

        hook = GatedRetrievalHook(K, R, gamma=1.1)  # impossible threshold

        # Simulate forward hook call
        inp = (torch.randn(1, 4, d_inter),)
        output = torch.zeros(1, 4, d_hidden)
        result = hook(None, inp, output)

        # Output should be unchanged since nothing exceeds gamma=1.1
        assert torch.allclose(result, output)

    def test_exact_match_adds_residual(self):
        torch = _torch()
        from code_savant.edit.hooks import GatedRetrievalHook

        d_inter, d_hidden = 16, 8
        K = torch.nn.functional.normalize(torch.randn(2, d_inter), dim=-1)
        R = torch.ones(2, d_hidden) * 5.0

        hook = GatedRetrievalHook(K, R, gamma=0.0)  # any match triggers

        # Feed the first key as input (exact match → cos=1.0)
        inp_vec = K[0].unsqueeze(0).unsqueeze(0)  # (1, 1, d_inter)
        output = torch.zeros(1, 1, d_hidden)
        result = hook(None, (inp_vec,), output)

        # The first residual should be added
        expected = output + R[0].unsqueeze(0).unsqueeze(0)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_register_and_remove(self):
        torch = _torch()
        from code_savant.edit.hooks import GatedRetrievalHook

        d_inter, d_hidden = 16, 8
        K = torch.randn(1, d_inter)
        R = torch.randn(1, d_hidden)
        hook = GatedRetrievalHook(K, R)

        linear = torch.nn.Linear(d_inter, d_hidden, bias=False)
        hook.register(linear)
        assert hook._handle is not None

        hook.remove()
        assert hook._handle is None

    def test_batch_and_sequence(self):
        torch = _torch()
        from code_savant.edit.hooks import GatedRetrievalHook

        d_inter, d_hidden, n_facts = 16, 8, 4
        K = torch.nn.functional.normalize(torch.randn(n_facts, d_inter), dim=-1)
        R = torch.randn(n_facts, d_hidden)

        hook = GatedRetrievalHook(K, R, gamma=0.0)

        B, S = 2, 5
        inp = (torch.randn(B, S, d_inter),)
        output = torch.zeros(B, S, d_hidden)
        result = hook(None, inp, output)

        # Should have correct shape and not be all zeros (gamma=0 means all match)
        assert result.shape == (B, S, d_hidden)
        assert not torch.allclose(result, output)

    def test_k_r_row_mismatch_raises(self):
        torch = _torch()
        from code_savant.edit.hooks import GatedRetrievalHook

        with pytest.raises(ValueError, match="same number of rows"):
            GatedRetrievalHook(torch.randn(3, 8), torch.randn(2, 4))
