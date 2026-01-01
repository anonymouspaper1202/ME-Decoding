#!/usr/bin/env python3
"""Experiment 1 runner for ME-Decoding.

This is intentionally small: it patches lm-eval's HuggingFace backend so
``--gen_kwargs decoding_method=ME_Decoding,lambda_value=...`` installs the
ME-Decoding logits processor, then delegates to lm-eval's normal CLI.

Example:

python run_experiment1.py \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=float16 \
  --tasks gsm8k \
  --batch_size auto \
  --device cuda:0 \
  --gen_kwargs do_sample=True,temperature=1.0,decoding_method=ME_Decoding,lambda_value=0.9,top_p=1.0,top_k=0
"""
from __future__ import annotations

import sys
from pathlib import Path


def _repo_dir() -> Path:
    return Path(__file__).resolve().parent


def _patch_lm_eval_hf_backend() -> None:
    repo_dir = _repo_dir()
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from lm_eval.models import huggingface as hf_backend
    from me_decoding import ME_Decoding_LogitsProcessor

    if getattr(hf_backend.HFLM, "_me_decoding_patch", False):
        return

    original_model_generate = hf_backend.HFLM._model_generate

    def patched_model_generate(self, context, max_length: int, stop, **generation_kwargs):
        method = str(generation_kwargs.pop("decoding_method", "")).strip().lower()
        if method in {"me_decoding", "me-decoding", "me"}:
            token_embedding = self.model.get_input_embeddings().weight.detach()
            lambda_value = float(generation_kwargs.pop("lambda_value", generation_kwargs.pop("lambda", 0.9)))

            existing_processors = generation_kwargs.pop("logits_processor", None)
            logits_processors = [] if existing_processors is None else list(existing_processors)
            logits_processors.append(
                ME_Decoding_LogitsProcessor(
                    token_embedding,
                    lambda_value=lambda_value,
                )
            )
            generation_kwargs["logits_processor"] = logits_processors
        return original_model_generate(self, context, max_length, stop, **generation_kwargs)

    hf_backend.HFLM._model_generate = patched_model_generate
    hf_backend.HFLM._me_decoding_patch = True


def main() -> None:
    _patch_lm_eval_hf_backend()
    from lm_eval.__main__ import cli_evaluate

    cli_evaluate()


if __name__ == "__main__":
    main()
