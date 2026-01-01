#!/usr/bin/env python3
"""ME-Decoding implementation.

Only the paper method is kept here.  Public entry points:

- ``ME_Decoding``: default fast/lazy-kernel version.
- ``ME_Decoding_fast``: explicit fast/lazy-kernel version.
- ``ME_Decoding_normal``: dense reference version, easier to read/check.
- ``ME_Decoding_LogitsProcessor``: optional HuggingFace logits processor wrapper.

The exposed method hyper-parameter is ``lambda_value``.  """
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

try:  
    from transformers import LogitsProcessor
except Exception:  
    class LogitsProcessor: 
        pass


DEFAULT_TOP_M = 512


def _as_tensor(x):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x


def _prepare_scores_embeddings(scores: torch.Tensor, token_embedding: torch.Tensor):
    scores = _as_tensor(scores)
    token_embedding = _as_tensor(token_embedding)
    if not isinstance(scores, torch.Tensor):
        raise TypeError(f"scores must be torch.Tensor or np.ndarray, got {type(scores)}")
    if not isinstance(token_embedding, torch.Tensor):
        raise TypeError(f"token_embedding must be torch.Tensor or np.ndarray, got {type(token_embedding)}")

    squeeze_batch = False
    if scores.dim() == 1:
        scores = scores.unsqueeze(0)
        squeeze_batch = True
    if scores.dim() != 2:
        raise ValueError("scores should have shape [V] or [B, V]")
    if token_embedding.dim() != 2:
        raise ValueError("token_embedding should have shape [V, d]")
    if scores.shape[-1] != token_embedding.shape[0]:
        raise ValueError(
            f"scores vocab size {scores.shape[-1]} does not match embeddings {token_embedding.shape[0]}"
        )
    return scores, token_embedding, squeeze_batch


def _finish(scores, top_idx, selected_mask, squeeze_batch):
    masked_scores = torch.full_like(scores, float("-inf"))
    top_scores = scores.gather(1, top_idx)
    valid = selected_mask & torch.isfinite(top_scores)
    row_idx = torch.arange(scores.shape[0], device=scores.device).unsqueeze(1).expand_as(top_idx)
    masked_scores[row_idx[valid], top_idx[valid]] = top_scores[valid]

    if not torch.isfinite(masked_scores).any(dim=-1).all():
        raise RuntimeError("[ME_Decoding] some rows have no finite logits after masking")

    if squeeze_batch:
        masked_scores = masked_scores.squeeze(0)
    return masked_scores.to(dtype=scores.dtype)


@torch.no_grad()
def ME_Decoding_fast(
    scores: torch.Tensor,
    token_embedding: torch.Tensor,
    lambda_value: float = 0.9,
):
    """Fast ME-Decoding: lazy kernel rows, no dense ``top_m x top_m`` matrix.

    ``lambda_value`` is the only method hyper-parameter intended for experiments.
    """
    selection_temperature = 1.0
    top_m = DEFAULT_TOP_M
    scores, token_embedding, squeeze_batch = _prepare_scores_embeddings(scores, token_embedding)
    out_dtype = scores.dtype
    B, V = scores.shape
    top_m = min(max(1, int(top_m)), V)
    token_embedding = token_embedding.to(device=scores.device, dtype=torch.float32)

    T = float(selection_temperature)
    probs = torch.softmax(scores.float() / T, dim=-1)

    top_probs, top_idx = torch.topk(probs, k=top_m, dim=-1)
    E = F.normalize(token_embedding[top_idx], p=2, dim=-1)
    top_probs_norm = top_probs / top_probs.sum(dim=-1, keepdim=True)

    A_cur = top_probs_norm.pow(2).sum(dim=-1)
    effective_threshold = float(lambda_value) * (1.0 - A_cur)

    mean_embedding = (top_probs_norm.unsqueeze(-1) * E).sum(dim=1)
    embedding_dispersion = 1.0 - mean_embedding.pow(2).sum(dim=-1)
    epsilon_t = embedding_dispersion / 2.5

    first_score = top_probs
    j0 = torch.argmax(first_score, dim=1)

    selected_mask = torch.zeros(B, top_m, dtype=torch.bool, device=scores.device)
    selected_mask.scatter_(1, j0.unsqueeze(1), True)

    beta_rows = torch.zeros(B, top_m, top_m, dtype=torch.float32, device=scores.device)
    R = torch.zeros(B, top_m, top_m, dtype=torch.float32, device=scores.device)
    z = torch.zeros(B, top_m, dtype=torch.float32, device=scores.device)

    rows_all = torch.arange(B, device=scores.device)
    R[:, 0, 0] = 1.0
    p0 = top_probs[rows_all, j0]
    z[:, 0] = p0
    z_norm_sq = z[:, 0].pow(2)
    current_score = z_norm_sq.clone()
    stopped = torch.zeros(B, dtype=torch.bool, device=scores.device)

    e0 = E[rows_all, j0]
    sim0 = (E * e0.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
    beta_rows[:, 0, :] = torch.exp((sim0 - 1.0) / epsilon_t.unsqueeze(1))

    for t in range(1, top_m):
        active_rows = torch.nonzero(~stopped, as_tuple=False).squeeze(-1)
        if active_rows.numel() == 0:
            break

        R_tt = R[active_rows, :t, :t]
        beta = beta_rows[active_rows, :t, :]
        alpha = torch.bmm(R_tt, beta)
        a2 = alpha.pow(2).sum(dim=1)
        schur = 1.0 - a2
        r = schur.rsqrt()

        z_active = z[active_rows, :t]
        aTz = (alpha * z_active.unsqueeze(2)).sum(dim=1)
        delta = top_probs[active_rows] - aTz
        cand_score = z_norm_sq[active_rows].unsqueeze(1) + (r * delta).pow(2)
        gain = cand_score - current_score[active_rows].unsqueeze(1)
        gain = gain.masked_fill(selected_mask[active_rows], float("-inf"))

        best_gain, j_star = torch.max(gain, dim=1)
        rel_gain = best_gain / current_score[active_rows].abs()
        continue_local = (
            (best_gain > 0)
            & (rel_gain > effective_threshold[active_rows])
            & torch.isfinite(best_gain)
        )

        if not torch.any(continue_local):
            stopped[active_rows] = True
            break

        stopped[active_rows[~continue_local]] = True
        keep_local = torch.nonzero(continue_local, as_tuple=False).squeeze(-1)
        rows = active_rows[keep_local]
        cols = j_star[keep_local]

        alpha_sel = alpha[keep_local].gather(2, cols.view(-1, 1, 1).expand(-1, t, 1)).squeeze(-1)
        r_sel = r[keep_local, cols]
        delta_sel = delta[keep_local, cols]
        z_new = r_sel * delta_sel
        z[rows, t] = z_new
        z_norm_sq[rows] = z_norm_sq[rows] + z_new.pow(2)

        R_tt_rows = R[rows, :t, :t]
        gamma_row = -r_sel.view(-1, 1, 1) * torch.bmm(alpha_sel.unsqueeze(1), R_tt_rows)
        R[rows, t, :t] = gamma_row.squeeze(1)
        R[rows, :t, t] = 0
        R[rows, t, t] = r_sel

        selected_mask[rows, cols] = True
        e_new = E[rows, cols]
        sim_new = (E[rows] * e_new.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
        beta_rows[rows, t, :] = torch.exp((sim_new - 1.0) / epsilon_t[rows].unsqueeze(1))

        current_score[rows] = cand_score[keep_local, cols]

    result = _finish(scores, top_idx, selected_mask, squeeze_batch)
    return result.to(dtype=out_dtype)


@torch.no_grad()
def ME_Decoding_normal(
    scores: torch.Tensor,
    token_embedding: torch.Tensor,
    lambda_value: float = 0.9,
):
    """Reference ME-Decoding: dense kernel version, kept for readability/parity checks."""
    selection_temperature = 1.0
    top_m = DEFAULT_TOP_M
    scores, token_embedding, squeeze_batch = _prepare_scores_embeddings(scores, token_embedding)
    out_dtype = scores.dtype
    B, V = scores.shape
    top_m = min(max(1, int(top_m)), V)
    token_embedding = token_embedding.to(device=scores.device, dtype=torch.float32)

    T = float(selection_temperature)
    probs = torch.softmax(scores.float() / T, dim=-1)

    top_probs, top_idx = torch.topk(probs, k=top_m, dim=-1)
    E = F.normalize(token_embedding[top_idx], p=2, dim=-1)
    top_probs_norm = top_probs / top_probs.sum(dim=-1, keepdim=True)

    A_cur = top_probs_norm.pow(2).sum(dim=-1)
    effective_threshold = float(lambda_value) * (1.0 - A_cur)

    mean_embedding = (top_probs_norm.unsqueeze(-1) * E).sum(dim=1)
    embedding_dispersion = 1.0 - mean_embedding.pow(2).sum(dim=-1)
    epsilon_t = embedding_dispersion / 2.5

    cos_sim = torch.bmm(E, E.transpose(1, 2)).clamp(-1.0, 1.0)
    K = torch.exp((cos_sim - 1.0) / epsilon_t.view(B, 1, 1))
    diag_K = K.diagonal(dim1=1, dim2=2)

    j0 = torch.argmax(top_probs.pow(2) / diag_K, dim=1)
    selected_mask = torch.zeros(B, top_m, dtype=torch.bool, device=scores.device)
    selected_mask.scatter_(1, j0.unsqueeze(1), True)
    selected_idx = torch.full((B, top_m), -1, dtype=torch.long, device=scores.device)
    selected_idx[:, 0] = j0

    R = torch.zeros(B, top_m, top_m, dtype=torch.float32, device=scores.device)
    z = torch.zeros(B, top_m, dtype=torch.float32, device=scores.device)
    rows_all = torch.arange(B, device=scores.device)
    R[:, 0, 0] = diag_K[rows_all, j0].rsqrt()
    p0 = top_probs[rows_all, j0]
    z[:, 0] = R[:, 0, 0] * p0
    z_norm_sq = z[:, 0].pow(2)
    current_score = z_norm_sq.clone()
    stopped = torch.zeros(B, dtype=torch.bool, device=scores.device)

    for t in range(1, top_m):
        active = ~stopped
        if not torch.any(active):
            break
        S_t = selected_idx[:, :t].clamp_min(0)
        beta = K.gather(dim=1, index=S_t.unsqueeze(-1).expand(B, t, top_m))
        R_tt = R[:, :t, :t]
        alpha = torch.bmm(R_tt, beta)
        a2 = alpha.pow(2).sum(dim=1)
        schur = diag_K - a2
        r = schur.rsqrt()

        aTz = (alpha * z[:, :t].unsqueeze(2)).sum(dim=1)
        delta = top_probs - aTz
        cand_score = z_norm_sq.unsqueeze(1) + (r * delta).pow(2)
        gain = cand_score - current_score.unsqueeze(1)
        gain = gain.masked_fill(selected_mask | (~active).unsqueeze(1), float("-inf"))

        best_gain, j_star = torch.max(gain, dim=1)
        rel_gain = best_gain / current_score.abs()
        continue_mask = active & (best_gain > 0) & (rel_gain > effective_threshold) & torch.isfinite(best_gain)
        if not torch.any(continue_mask):
            stopped[active] = True
            break

        rows = torch.nonzero(continue_mask, as_tuple=False).squeeze(-1)
        cols = j_star[rows]
        alpha_sel = alpha[rows, :, cols]
        r_sel = r[rows, cols]
        delta_sel = delta[rows, cols]
        z_new = r_sel * delta_sel
        z[rows, t] = z_new
        z_norm_sq[rows] = z_norm_sq[rows] + z_new.pow(2)

        R_tt_rows = R[rows, :t, :t]
        gamma_row = -r_sel.view(-1, 1, 1) * torch.bmm(alpha_sel.unsqueeze(1), R_tt_rows)
        R[rows, t, :t] = gamma_row.squeeze(1)
        R[rows, :t, t] = 0
        R[rows, t, t] = r_sel

        selected_idx[rows, t] = cols
        selected_mask[rows, cols] = True
        current_score[rows] = cand_score[rows, cols]
        stopped = stopped | (active & (~continue_mask))

    result = _finish(scores, top_idx, selected_mask, squeeze_batch)
    return result.to(dtype=out_dtype)


# Default public function: fast version.
def ME_Decoding(*args, **kwargs):
    """Default ME-Decoding entry point; aliases the fast implementation."""
    return ME_Decoding_fast(*args, **kwargs)


class ME_Decoding_LogitsProcessor(LogitsProcessor):
    """HuggingFace ``generate`` wrapper for ME-Decoding."""

    def __init__(
        self,
        token_embedding: torch.Tensor,
        lambda_value: float = 0.9,
    ):
        if isinstance(token_embedding, np.ndarray):
            token_embedding = torch.from_numpy(token_embedding)
        if not isinstance(token_embedding, torch.Tensor) or token_embedding.dim() != 2:
            raise ValueError("token_embedding must be a [V, d] tensor/array")
        self.token_embedding = token_embedding.detach().float()
        self.lambda_value = float(lambda_value)
        self._embedding_device = self.token_embedding.device

    def _embeddings_for(self, device: torch.device) -> torch.Tensor:
        if self._embedding_device != device:
            self.token_embedding = self.token_embedding.to(device)
            self._embedding_device = device
        return self.token_embedding

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        return ME_Decoding_fast(
            scores=scores,
            token_embedding=self._embeddings_for(scores.device),
            lambda_value=self.lambda_value,
        )


__all__ = [
    "ME_Decoding",
    "ME_Decoding_fast",
    "ME_Decoding_normal",
    "ME_Decoding_LogitsProcessor",
]
