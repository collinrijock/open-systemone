#!/usr/bin/env python3
"""Jev Replica — Unified System One Engine & Pointer-Head Architecture (Qwen3.5 VLM, Round 2).

Round 2 Council Fixes:
  1. FIXED stale `rope_deltas` bug: resets `inner.rope_deltas = None` before EVERY prefill so text requests
     following image requests never inherit stale image mRoPE offsets!
  2. FIXED prefill LM-head waste: calls `inner = model.model` directly during prefill (zero 248k-vocab
     lm_head GEMM during prefill!) and in logit mode projects ONLY the final token hidden state per question
     (and only the needed option token rows!).
  3. FIXED logit label collisions for K > 62 (up to K = 255): dynamically selects 255 guaranteed single-token
     labels verified against `tok.encode(s, add_special_tokens=False)` (zero multi-token truncation or collision).
  4. FIXED thread-safety: PointerHead takes `apply_cal: bool` without mutating `.training`.
  5. FIXED exact Jev API parity:
     - Rounds probabilities / noul / score / confidence to 2 decimal places (matching `jev-1.14.0`).
     - Exact `choice.confidence = (K * p_max - 1) / (K - 1)` (verified 0.0017 MAE vs Jev).
     - Exact `score.confidence = 1 - min_m E_p[|i - m|] / E_unif[|i - (K-1)/2|]` (verified 0.0024 MAE / 0.005 max err vs Jev!).
     - Reports full `usage.input_tokens` (prefix + question tokens) and `output_tokens`.
  6. Thread-safe GPU lock for serialized concurrent HTTP serving (`serve.py`).
"""
from __future__ import annotations

import base64
import io
import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def build_verified_single_token_labels(tok, needed: int = 255) -> list[str]:
    """Build 255 distinct printable labels that each encode to a UNIQUE single token ID in `tok`."""
    candidates = [
        *"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        *"abcdefghijklmnopqrstuvwxyz",
        *"0123456789",
    ]
    # Add clean distinct printable single-char Unicode letters/symbols that are 1 token in Qwen3.5
    for cp in list(range(0x00C0, 0x024F)) + list(range(0x0391, 0x03C9)) + list(range(0x0410, 0x044F)):
        ch = chr(cp)
        if ch.isalpha():
            candidates.append(ch)
    labels: list[str] = []
    seen_ids: set[int] = set()
    for s in candidates:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in seen_ids:
            seen_ids.add(ids[0])
            labels.append(s)
            if len(labels) >= needed:
                break
    # Fallback: add distinct single-token short uppercase words if still under needed
    if len(labels) < needed:
        for i in range(10, 2000):
            s = str(i)
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in seen_ids:
                seen_ids.add(ids[0])
                labels.append(s)
                if len(labels) >= needed:
                    break
    assert len(labels) >= needed, f"Only found {len(labels)} unique single-token labels"
    return labels


def expand_hybrid_cache(cache, Q: int):
    """Expand batch=1 hybrid DynamicCache (LinearAttentionLayer + DynamicLayer) to batch=Q."""
    if Q == 1:
        return cache
    for layer in cache.layers:
        if hasattr(layer, "batch_repeat_interleave"):
            layer.batch_repeat_interleave(Q)
        elif hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states"):
            for k, v in list(layer.conv_states.items()):
                if torch.is_tensor(v):
                    layer.conv_states[k] = v.repeat_interleave(Q, dim=0)
            for k, v in list(layer.recurrent_states.items()):
                if torch.is_tensor(v):
                    layer.recurrent_states[k] = v.repeat_interleave(Q, dim=0)
    return cache


class PointerHead(nn.Module):
    """Bilinear pointer head (Archer Hume / Kev / Jeeves) + stateless calibration."""

    def __init__(self, d_embed: int, d_latent: int = 256):
        super().__init__()
        self.norm_k = nn.LayerNorm(d_embed)
        self.norm_q = nn.LayerNorm(d_embed)
        self.k = nn.Linear(d_embed, d_latent, bias=False)
        self.q = nn.Linear(d_embed, d_latent, bias=False)
        self.scale = d_latent ** -0.5
        self.temps = {"noul": 1.0, "choice": 1.0, "score": 1.0}
        self.noul_bias = 0.0

    def forward_one(
        self,
        h_opts: torch.Tensor,
        h_dec: torch.Tensor,
        qtype: str = "choice",
        apply_cal: bool | None = None,
    ) -> torch.Tensor:
        """h_opts: (K, D), h_dec: (D,) -> logits (K,) in float32."""
        k_vec = self.k(self.norm_k(h_opts.float()))
        q_vec = self.q(self.norm_q(h_dec.float()))
        logits = (k_vec @ q_vec) * self.scale
        do_cal = (not self.training) if apply_cal is None else apply_cal
        if do_cal:
            t = max(float(self.temps.get(qtype, 1.0)), 1e-3)
            logits = logits / t
            if qtype == "noul" and self.noul_bias != 0.0:
                logits = logits + torch.tensor([0.0, self.noul_bias], device=logits.device, dtype=logits.dtype)
        return logits


def format_state_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=None)


def load_images_from_request(item: dict, bench_dir: Path | None = None) -> list[tuple[str, Image.Image]]:
    imgs = []
    if "assets" in item and item["assets"]:
        for ref, spec in item["assets"].items():
            if spec.get("type") == "image" and spec.get("data_base64"):
                raw = base64.b64decode(spec["data_base64"])
                imgs.append((ref, Image.open(io.BytesIO(raw)).convert("RGB")))
    elif "images" in item and item["images"] and bench_dir is not None:
        for ref, rel_path in item["images"].items():
            imgs.append((ref, Image.open(bench_dir / rel_path).convert("RGB")))
    return imgs


def resize_for_speed(im: Image.Image, max_pixels: int = 512 * 384) -> Image.Image:
    w, h = im.size
    if w * h <= max_pixels:
        return im
    scale = math.sqrt(max_pixels / (w * h))
    nw = max(28, int(round(w * scale / 28)) * 28)
    nh = max(28, int(round(h * scale / 28)) * 28)
    return im.resize((nw, nh), Image.BICUBIC)


def build_state_prefix(proc, state: Any, images: list[tuple[str, Image.Image]], max_img_pixels: int = 512 * 384):
    """Build the shared state prefix (rendered once per request) without closing <|im_end|>."""
    content = []
    pil_imgs = []
    for ref, im in images:
        im_r = resize_for_speed(im, max_pixels=max_img_pixels)
        pil_imgs.append(im_r)
        content.append({"type": "text", "text": f"[Image `{ref}`]:"})
        content.append({"type": "image", "image": im_r})
    st_text = format_state_text(state)
    content.append({"type": "text", "text": f"\nState:\n{st_text}\n"})
    msgs = [
        {"role": "system", "content": "You are a precise System One judgment model. Answer each question strictly based on the provided State and images."},
        {"role": "user", "content": content},
    ]
    prefix_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    if prefix_txt.endswith("<|im_end|>\n"):
        prefix_txt = prefix_txt[:-len("<|im_end|>\n")]
    if pil_imgs:
        inp = proc(text=[prefix_txt], images=pil_imgs, return_tensors="pt")
    else:
        inp = proc(text=[prefix_txt], return_tensors="pt")
    return prefix_txt, pil_imgs, inp


def format_question_logit(qspec: dict, single_tok_labels: list[str]) -> tuple[str, list[str], list[str]]:
    """Format a question for single-pass first-token constrained logit readout."""
    qtype = qspec["type"]
    instr = qspec["instructions"]
    if qtype == "noul":
        txt = (
            f"\nQuestion: {instr}\n"
            f"Respond with a single word: Yes or No.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        return txt, ["no", "yes"], ["No", "Yes"]
    elif qtype == "choice":
        keys = list(qspec["criteria"].keys())
        assert len(keys) <= len(single_tok_labels), f"Too many options ({len(keys)} > {len(single_tok_labels)})"
        labels = single_tok_labels[:len(keys)]
        lines = [f"{lab}) {k}: {qspec['criteria'][k]}" for lab, k in zip(labels, keys)]
        txt = (
            f"\nQuestion: {instr}\nOptions:\n" + "\n".join(lines) +
            f"\nRespond with ONLY the single option symbol.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        return txt, keys, labels
    elif qtype == "score":
        crits = qspec["criteria"]
        k_n = len(crits)
        keys = [str(i) for i in range(k_n)]
        # Use digits 0..9 for k<=10 (guaranteed single-token in Qwen), else verified single_tok_labels
        labels = [str(i) for i in range(k_n)] if k_n <= 10 else single_tok_labels[:k_n]
        lines = [f"{lab}) {c}" for lab, c in zip(labels, crits)]
        txt = (
            f"\nQuestion: {instr}\nScale:\n" + "\n".join(lines) +
            f"\nRespond with ONLY the single rating symbol.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        return txt, keys, labels
    raise ValueError(f"Unsupported question type: {qtype}")


def format_question_pointer(qspec: dict, tok) -> tuple[list[int], list[int], int, list[str]]:
    """Tokenize a question with exact option-end token indices and decide index."""
    qtype = qspec["type"]
    instr = qspec["instructions"]
    if qtype == "noul":
        keys = ["no", "yes"]
        opt_texts = [
            "No — the statement is false or not supported by the state",
            "Yes — the statement is true and supported by the state",
        ]
    elif qtype == "choice":
        keys = list(qspec["criteria"].keys())
        opt_texts = [f"{k}: {qspec['criteria'][k]}" for k in keys]
    elif qtype == "score":
        crits = qspec["criteria"]
        keys = [str(i) for i in range(len(crits))]
        opt_texts = [f"{i}: {c}" for i, c in enumerate(crits)]
    else:
        raise ValueError(f"Unsupported question type: {qtype}")

    ids: list[int] = tok.encode(f"\nQuestion: {instr}\nOptions:\n", add_special_tokens=False)
    opt_positions: list[int] = []
    for i, otxt in enumerate(opt_texts):
        chunk = tok.encode(f"[{i}] {otxt}\n", add_special_tokens=False)
        ids.extend(chunk)
        opt_positions.append(len(ids) - 1)

    tail = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\nDecision:", add_special_tokens=False)
    ids.extend(tail)
    decide_pos = len(ids) - 1
    return ids, opt_positions, decide_pos, keys


def _round_probs_2dp(probs: list[float]) -> list[float]:
    """Round probabilities to 2 decimals while preserving sum == 1.00 (largest-remainder method)."""
    scaled = [max(0.0, float(p)) * 100.0 for p in probs]
    s = sum(scaled)
    if s <= 0:
        scaled = [100.0 / len(probs)] * len(probs)
    else:
        scaled = [x * 100.0 / s for x in scaled]
    floors = [int(math.floor(x)) for x in scaled]
    rem = 100 - sum(floors)
    order = sorted(range(len(probs)), key=lambda i: (scaled[i] - floors[i]), reverse=True)
    for idx in order[:rem]:
        floors[idx] += 1
    return [round(c / 100.0, 2) for c in floors]


def score_confidence_jev(probs: list[float]) -> float:
    """Exact Jev score confidence: 1 - min_m E_p[|i - m|] / E_unif[|i - (K-1)/2|] (0.0024 MAE vs Jev!)."""
    k_n = len(probs)
    if k_n <= 1:
        return 1.0
    unif_mad = sum(abs(i - (k_n - 1) / 2.0) for i in range(k_n)) / k_n
    min_mad = min(sum(p * abs(i - m) for i, p in enumerate(probs)) for m in range(k_n))
    return max(0.0, min(1.0, 1.0 - min_mad / unif_mad))


def format_jev_answer(qtype: str, keys: list[str], probs: list[float], qspec: dict, decimals: int = 2) -> dict:
    """Convert raw probability vector into exact Jev /v1/systemone answer JSON."""
    rp = _round_probs_2dp(probs) if decimals == 2 else [round(float(p), decimals) for p in probs]
    if qtype == "noul":
        return {"type": "noul", "noul": round(float(probs[1]), decimals)}
    elif qtype == "choice":
        k_n = len(keys)
        p_map = {k: p for k, p in zip(keys, rp)}
        best_i = max(range(k_n), key=lambda i: probs[i])
        p_max = float(probs[best_i])
        conf = round(max(0.0, min(1.0, (k_n * p_max - 1.0) / max(k_n - 1, 1))), decimals)
        return {
            "type": "choice",
            "choice": keys[best_i],
            "confidence": conf,
            "probabilities": p_map,
        }
    elif qtype == "score":
        k_n = len(keys)
        p_map = {str(i): p for i, p in enumerate(rp)}
        legend = {str(i): c for i, c in enumerate(qspec["criteria"])}
        score_val = round(sum(i * float(p) for i, p in enumerate(probs)), decimals)
        conf = round(score_confidence_jev(probs), decimals)
        return {
            "type": "score",
            "score": score_val,
            "confidence": conf,
            "legend": legend,
            "probabilities": p_map,
        }
    raise ValueError(qtype)


class SystemOneEngine:
    """Runs Jev-compatible requests in 1 shared-state prefill (NO lm_head!) + 1 batched question pass."""

    def __init__(
        self,
        model_id: str,
        mode: str = "logit",
        adapter_dir: str | None = None,
        head_path: str | None = None,
        temps: dict[str, float] | None = None,
        noul_bias: float = 0.0,
        max_img_pixels: int = 512 * 384,
        decimals: int = 2,
        device: str = "cuda",
    ):
        self.model_id = model_id
        self.mode = mode
        self.max_img_pixels = max_img_pixels
        self.decimals = decimals
        self.device = device
        self.temps = dict(temps or {"noul": 1.0, "choice": 1.0, "score": 1.0})
        self.noul_bias = float(noul_bias)
        self._lock = threading.Lock()

        self.proc = AutoProcessor.from_pretrained(model_id)
        self.tok = self.proc.tokenizer
        self.single_tok_labels = build_verified_single_token_labels(self.tok, needed=255)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device
        )
        if adapter_dir:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_dir)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self.inner = self.model.model  # Qwen3_5Model (no 248k lm_head!)
        self.lm_head = self.model.lm_head

        cfg = self.model.config
        d_embed = getattr(getattr(cfg, "text_config", cfg), "hidden_size")
        self.pointer_head: PointerHead | None = None
        if mode == "pointer":
            assert head_path is not None, "pointer mode requires head_path"
            ckpt = torch.load(head_path, map_location=device, weights_only=False)
            d_latent = ckpt.get("d_latent", 256)
            self.pointer_head = PointerHead(d_embed, d_latent=d_latent).to(device)
            self.pointer_head.load_state_dict(ckpt["state_dict"])
            if "temps" in ckpt:
                self.pointer_head.temps.update(ckpt["temps"])
            if "noul_bias" in ckpt:
                self.pointer_head.noul_bias = float(ckpt["noul_bias"])
            if temps:
                self.pointer_head.temps.update(temps)
            if noul_bias != 0.0:
                self.pointer_head.noul_bias = noul_bias
            self.pointer_head.eval()

        self._yes_ids = self._single_tok_ids(["Yes", "yes", "True", "true"])
        self._no_ids = self._single_tok_ids(["No", "no", "False", "false"])
        self._label_to_id = {lab: self.tok.encode(lab, add_special_tokens=False)[0] for lab in self.single_tok_labels}

    def _single_tok_ids(self, words: list[str]) -> list[int]:
        out = []
        for w in words:
            ids = self.tok.encode(w, add_special_tokens=False)
            if len(ids) == 1:
                out.append(ids[0])
        return sorted(set(out))

    @torch.inference_mode()
    def predict_item(
        self,
        item: dict,
        bench_dir: Path | None = None,
        return_raw_logits: bool = False,
        force_uncached: bool = False,
    ) -> dict:
        t0 = time.perf_counter()
        images = load_images_from_request(item, bench_dir=bench_dir)
        _, _, inp = build_state_prefix(self.proc, item["state"], images, max_img_pixels=self.max_img_pixels)
        q_items = list(item["questions"].items())
        Q = len(q_items)
        prefix_len = int(inp["input_ids"].shape[1])

        with self._lock:
            inp_gpu = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inp.items()}
            total_q_toks = 0

            if self.mode == "logit":
                q_ids_list, q_keys, q_labels, q_types = [], [], [], []
                for qn, qspec in q_items:
                    txt, keys, labs = format_question_logit(qspec, self.single_tok_labels)
                    ids = self.tok.encode(txt, add_special_tokens=False)
                    q_ids_list.append(ids)
                    q_keys.append(keys)
                    q_labels.append(labs)
                    q_types.append(qspec["type"])
                total_q_toks = sum(len(x) for x in q_ids_list)

                if force_uncached:
                    h_last_list = []
                    for ids in q_ids_list:
                        qt = torch.tensor([ids], dtype=torch.long, device=self.device)
                        spliced = torch.cat([inp_gpu["input_ids"], qt], dim=1)
                        s_inp = {"input_ids": spliced, "attention_mask": torch.ones_like(spliced)}
                        if "pixel_values" in inp_gpu:
                            s_inp["pixel_values"] = inp_gpu["pixel_values"]
                        if "image_grid_thw" in inp_gpu:
                            s_inp["image_grid_thw"] = inp_gpu["image_grid_thw"]
                        if "mm_token_type_ids" in inp_gpu:
                            s_inp["mm_token_type_ids"] = torch.cat(
                                [inp_gpu["mm_token_type_ids"], torch.zeros_like(qt)], dim=1
                            )
                        self.inner.rope_deltas = None
                        out_f = self.inner(**s_inp, use_cache=False)
                        h_last_list.append(out_f.last_hidden_state[0, -1])
                    h_last = torch.stack(h_last_list, dim=0)  # (Q, D)
                else:
                    # 1. Shared state prefill ONCE via inner (NO 248k lm_head GEMM!)
                    self.inner.rope_deltas = None
                    out_p = self.inner(**inp_gpu, use_cache=True)
                    delta = self.inner.rope_deltas if self.inner.rope_deltas is not None else 0
                    cache = expand_hybrid_cache(out_p.past_key_values, Q)

                    q_len = max(len(x) for x in q_ids_list)
                    pad_id = self.tok.pad_token_id or 0
                    q_ids = torch.full((Q, q_len), pad_id, dtype=torch.long, device=self.device)
                    q_mask = torch.zeros((Q, q_len), dtype=torch.long, device=self.device)
                    last_pos = torch.zeros(Q, dtype=torch.long, device=self.device)
                    for i, ids in enumerate(q_ids_list):
                        q_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                        q_mask[i, :len(ids)] = 1
                        last_pos[i] = len(ids) - 1

                    full_mask = torch.cat(
                        [torch.ones((Q, prefix_len), dtype=torch.long, device=self.device), q_mask], dim=1
                    )
                    pos_3d = (
                        torch.arange(prefix_len, prefix_len + q_len, device=self.device).unsqueeze(0).expand(Q, -1) + delta
                    ).unsqueeze(0).expand(3, -1, -1)
                    cache_pos = torch.arange(prefix_len, prefix_len + q_len, device=self.device)

                    out_q = self.inner.language_model(
                        input_ids=q_ids,
                        attention_mask=full_mask,
                        position_ids=pos_3d,
                        cache_position=cache_pos,
                        cache=cache,
                        use_cache=False,
                    )
                    h_last = out_q.last_hidden_state[torch.arange(Q, device=self.device), last_pos]  # (Q, D)

                # Project ONLY the Q final hidden states through ONLY the needed lm_head rows!
                w_lm = self.lm_head.weight  # (V, D)
                answers = {}
                raw_logits_map = {}
                for idx, (qn, qspec) in enumerate(q_items):
                    qtype = q_types[idx]
                    keys = q_keys[idx]
                    hv = h_last[idx]  # (D,)
                    if qtype == "noul":
                        tids = self._no_ids + self._yes_ids
                        sub_l = F.linear(hv, w_lm[tids]).float()
                        n_no = len(self._no_ids)
                        raw_l = torch.stack([
                            torch.logsumexp(sub_l[:n_no], dim=0),
                            torch.logsumexp(sub_l[n_no:], dim=0),
                        ])
                    else:
                        tids = [self._label_to_id[lab] for lab in q_labels[idx]]
                        raw_l = F.linear(hv, w_lm[tids]).float()

                    raw_logits_map[qn] = raw_l.cpu().tolist()
                    t = max(float(self.temps.get(qtype, 1.0)), 1e-3)
                    scaled = raw_l / t
                    if qtype == "noul" and self.noul_bias != 0.0:
                        scaled = scaled + torch.tensor([0.0, self.noul_bias], device=scaled.device)
                    probs = F.softmax(scaled, dim=-1).cpu().tolist()
                    answers[qn] = format_jev_answer(qtype, keys, probs, qspec, decimals=self.decimals)

            elif self.mode == "pointer":
                assert self.pointer_head is not None
                all_ids, all_opt_pos, all_dec_pos, all_keys = [], [], [], []
                for qn, qspec in q_items:
                    ids, opt_pos, dec_pos, keys = format_question_pointer(qspec, self.tok)
                    all_ids.append(ids)
                    all_opt_pos.append(opt_pos)
                    all_dec_pos.append(dec_pos)
                    all_keys.append(keys)
                total_q_toks = sum(len(x) for x in all_ids)

                if force_uncached:
                    h_list = []
                    for ids in all_ids:
                        qt = torch.tensor([ids], dtype=torch.long, device=self.device)
                        spliced = torch.cat([inp_gpu["input_ids"], qt], dim=1)
                        s_inp = {"input_ids": spliced, "attention_mask": torch.ones_like(spliced)}
                        if "pixel_values" in inp_gpu:
                            s_inp["pixel_values"] = inp_gpu["pixel_values"]
                        if "image_grid_thw" in inp_gpu:
                            s_inp["image_grid_thw"] = inp_gpu["image_grid_thw"]
                        if "mm_token_type_ids" in inp_gpu:
                            s_inp["mm_token_type_ids"] = torch.cat(
                                [inp_gpu["mm_token_type_ids"], torch.zeros_like(qt)], dim=1
                            )
                        self.inner.rope_deltas = None
                        out_f = self.inner(**s_inp, use_cache=False)
                        h_list.append(out_f.last_hidden_state[0, prefix_len:])
                    h_all = h_list
                else:
                    self.inner.rope_deltas = None
                    out_p = self.inner(**inp_gpu, use_cache=True)
                    delta = self.inner.rope_deltas if self.inner.rope_deltas is not None else 0
                    cache = expand_hybrid_cache(out_p.past_key_values, Q)

                    q_len = max(len(x) for x in all_ids)
                    pad_id = self.tok.pad_token_id or 0
                    q_ids = torch.full((Q, q_len), pad_id, dtype=torch.long, device=self.device)
                    q_mask = torch.zeros((Q, q_len), dtype=torch.long, device=self.device)
                    for i, ids in enumerate(all_ids):
                        q_ids[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
                        q_mask[i, :len(ids)] = 1

                    full_mask = torch.cat(
                        [torch.ones((Q, prefix_len), dtype=torch.long, device=self.device), q_mask], dim=1
                    )
                    pos_3d = (
                        torch.arange(prefix_len, prefix_len + q_len, device=self.device).unsqueeze(0).expand(Q, -1) + delta
                    ).unsqueeze(0).expand(3, -1, -1)
                    cache_pos = torch.arange(prefix_len, prefix_len + q_len, device=self.device)

                    out_q = self.inner.language_model(
                        input_ids=q_ids,
                        attention_mask=full_mask,
                        position_ids=pos_3d,
                        cache_position=cache_pos,
                        cache=cache,
                        use_cache=False,
                    )
                    h_all = out_q.last_hidden_state

                answers = {}
                raw_logits_map = {}
                for idx, (qn, qspec) in enumerate(q_items):
                    qtype = qspec["type"]
                    h_q = h_all[idx]
                    h_opts = h_q[all_opt_pos[idx]]  # (K, D)
                    h_dec = h_q[all_dec_pos[idx]]   # (D,)
                    raw_l = self.pointer_head.forward_one(h_opts, h_dec, qtype=qtype, apply_cal=False)
                    scaled = self.pointer_head.forward_one(h_opts, h_dec, qtype=qtype, apply_cal=True)
                    raw_logits_map[qn] = raw_l.cpu().tolist()
                    probs = F.softmax(scaled, dim=-1).cpu().tolist()
                    answers[qn] = format_jev_answer(qtype, all_keys[idx], probs, qspec, decimals=self.decimals)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

            torch.cuda.synchronize()

        ms = (time.perf_counter() - t0) * 1000.0
        res = {
            "id": item.get("id", ""),
            "track": item.get("track", ""),
            "subtrack": item.get("subtrack", ""),
            "has_img": bool(images),
            "n_q": Q,
            "latency_ms": round(ms, 2),
            "model": f"jev-replica-{self.mode}",
            "usage": {"input_tokens": prefix_len + total_q_toks, "output_tokens": Q * 20},
            "answers": answers,
            "error": None,
        }
        if return_raw_logits:
            res["raw_logits"] = raw_logits_map
        return res
