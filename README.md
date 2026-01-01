# ME-Decoding

Anonymous implementation release for double-blind review.

## Files

- `me_decoding.py`: ME-Decoding implementations and the HuggingFace logits processor.
- `run_experiment1.py`: lm-eval entry point for experiment 1.
- `tests/test_me_decoding.py`: minimal parity and shape tests.

## Setup

```bash
python -m venv .venv
python -m pip install -U pip
python -m pip install -r requirements.txt
```

## API

- `ME_Decoding(...)`: default entry point, equivalent to `ME_Decoding_fast(...)`.
- `ME_Decoding_fast(...)`: lazy-kernel implementation.
- `ME_Decoding_normal(...)`: dense reference implementation for parity checks.
- `ME_Decoding_LogitsProcessor`: HuggingFace `generate()` wrapper.

## Usage

```python
import torch
from me_decoding import ME_Decoding, ME_Decoding_normal

scores = torch.randn(2, 32000)
emb = torch.randn(32000, 4096)

masked_scores = ME_Decoding(scores, emb, lambda_value=0.9)
masked_scores_ref = ME_Decoding_normal(scores, emb, lambda_value=0.9)
```

Returned logits keep selected tokens unchanged and set removed tokens to `-inf`.

## Exp 1

`run_experiment1.py` patches the lm-eval HuggingFace backend and then delegates to the normal lm-eval CLI.

```bash
python run_experiment1.py \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-1.5B-Instruct,dtype=float16 \
  --tasks gsm8k \
  --batch_size auto \
  --device cuda:0 \
  --gen_kwargs do_sample=True,temperature=1.0,decoding_method=ME_Decoding,lambda_value=0.9,top_p=1.0,top_k=0
```
