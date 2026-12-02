# open-systemone

An open-source, multimodal **System One** judgment engine built on **Qwen3.5** with a single-pass bilinear **PointerHead** and a drop-in `/v1/systemone` FastAPI server.

Instead of decoding prose or JSON token-by-token, it reads your `state` (text, JSON, and optional images) **once**, branches the hybrid DeltaNet + KV prefix cache across all batched questions with zero cross-question leakage, and returns calibrated 2-decimal probabilities for `noul`, `choice` (up to 255 options), and `score` primitives.

- **Blog post:** [What TypeSafe's Jev probably is, and what happens when you open source it](https://collinrijock.com/essays/rebuilding-typesafe-jev)
- **White paper:** [Rebuilding System One: An Open Multimodal Pointer-Head Alternative to Jev](https://whitepapers.exowatt.com/papers/open-systemone/)
- **Weights (Hugging Face):** `CollinR/open-systemone-qwen3.5-9b-pointer`

![Architecture](assets/architecture.png)

## Benchmark Summary vs. `jev-1.14.0`

Measured on the full 784-question unseen-source `transfer-v1/test` suite (8 datasets excluded from training and calibration, 2-decimal rounded probabilities) and live same-client HTTP on 1× L40S:

| Metric | `jev-1.14.0` | **9B PointerHead (ours)** | 35B-A3B FP8 Zero-Shot (research) |
|---|---:|---:|---:|
| Unseen OOD Accuracy (784 Qs) | **82.0%** | 79.6% *(−2.4 pts)* | 80.9% *(−1.1 pts)* |
| Unseen OOD ex-MMLU (668 Qs, 7/8 sources) | 80.7% | **82.2%** | **82.0%** |
| OOD Calibration Error (ECE ↓) | 0.071 | **0.058** *(uncal: 0.027)* | **0.014** |
| OOD 2-dp NLL ↓ | 0.776 | **0.683** | **0.587** |
| Held-out Vision Verifier (fine-tuned vs zero-shot) | 76.5% | **99.4%** | 71.2% |
| Live HTTP p50 (Text / Image / 4Q Image Batch) | 233 / 331 / 304 ms | **169 / 208 / 212 ms** | — |
| 16k Long-Context Prefill p50 | **543 ms** | 1,698 ms *(3.1× slower)* | 1,751 ms |

![Benchmarks](assets/benchmarks.png)

### Honest Limits
- **MMLU / single-pass academic QA:** `jev-1.14.0` still leads on MMLU (89.7% vs 64.7% on 9B), accounting for 100% of the unseen OOD accuracy gap.
- **Long contexts & bursts:** Eager PyTorch on a single L40S is 3.1× slower than hosted Jev at 16k tokens and serializes requests behind a GPU lock. Production high-concurrency serving needs dynamic batching and fused kernels.
- **Primitives:** Supports `noul`, `choice` (2..255 options), `score`, and base64 `assets` images (`TypeSafe-Danger-Zone-Images: true`). Does not implement `box` or multipart/zstd uploads yet.

## Quickstart

### 1. Serve a `/v1/systemone` endpoint
```bash
uv pip install -e .
python serve.py \
  --model Qwen/Qwen3.5-9B \
  --mode pointer \
  --adapter ./runs/my-replica/adapter \
  --head ./runs/my-replica/pointer_head.pt \
  --port 8009
```

Call it with the exact Jev wire shape:
```bash
curl -X POST http://127.0.0.1:8009/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "open-systemone",
    "state": "Customer says their card was declined twice and they are mildly annoyed.",
    "questions": {
      "needs_escalation": {"type": "noul", "instructions": "Does this require urgent human escalation?"},
      "tone": {
        "type": "choice",
        "instructions": "Customer tone?",
        "criteria": {"calm": "Polite", "annoyed": "Mildly frustrated", "furious": "Hostile"}
      }
    }
  }'
```

### 2. Fine-tune on your own outcomes (~15 min on 1× L40S / 4090)
Prepare `data/train.jsonl` (each line: `id`, `state`, optional `images`, `questions`, `labels`) and optionally `data/train_jev_teacher.jsonl` for soft-label KL distillation, then run:
```bash
python train.py \
  --name my-domain-verifier \
  --model Qwen/Qwen3.5-9B \
  --mode pointer \
  --epochs 2 --lora-r 16 --lr 1e-4 --head-lr 1.5e-3 \
  --alpha-gt 0.5 --alpha-kl 0.5 --alpha-brier 0.5
```

## License
MIT
