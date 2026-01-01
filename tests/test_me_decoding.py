from __future__ import annotations

import torch

from me_decoding import ME_Decoding, ME_Decoding_fast, ME_Decoding_LogitsProcessor, ME_Decoding_normal


def _toy_inputs(batch=3, vocab=64, dim=16):
    g = torch.Generator().manual_seed(20260522)
    scores = torch.randn(batch, vocab, generator=g)
    emb = torch.randn(vocab, dim, generator=g)
    return scores, emb


def test_fast_matches_normal_selected_set():
    scores, emb = _toy_inputs()
    fast = ME_Decoding_fast(scores, emb, lambda_value=0.9)
    normal = ME_Decoding_normal(scores, emb, lambda_value=0.9)
    assert torch.equal(torch.isfinite(fast), torch.isfinite(normal))
    assert torch.allclose(fast[torch.isfinite(fast)], normal[torch.isfinite(normal)])


def test_default_entrypoint_is_fast():
    scores, emb = _toy_inputs(batch=1)
    default = ME_Decoding(scores, emb, lambda_value=0.7)
    fast = ME_Decoding_fast(scores, emb, lambda_value=0.7)
    assert torch.equal(torch.isfinite(default), torch.isfinite(fast))
    assert torch.allclose(default[torch.isfinite(default)], fast[torch.isfinite(fast)])


def test_single_vector_shape_and_at_least_one_token():
    scores, emb = _toy_inputs(batch=1)
    out = ME_Decoding(scores[0], emb, lambda_value=0.9)
    assert out.shape == scores[0].shape
    assert torch.isfinite(out).sum().item() >= 1


def test_logits_processor_shape():
    scores, emb = _toy_inputs(batch=2)
    proc = ME_Decoding_LogitsProcessor(emb, lambda_value=0.9)
    out = proc(torch.zeros((2, 1), dtype=torch.long), scores)
    assert out.shape == scores.shape
    assert torch.isfinite(out).any(dim=-1).all().item()
