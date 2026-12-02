#!/usr/bin/env python3
"""Train Jev Replica variants on Qwen3.5 VLM (LoRA + optional PointerHead).

Supports:
  --mode logit:   LoRA fine-tuning of single-pass first-token constrained logits (Yes/No, option labels A..Z, score 0..K)
  --mode pointer: LoRA + Archer-Hume / Kev / Jeeves bilinear PointerHead over last-layer hidden states
                  (no lm_head GEMM at inference; supports arbitrary K options 2..255!)

Loss = alpha_gt * CE(logits, y_gt) + alpha_kl * KL(p_jev || softmax(logits)) + alpha_brier * Brier(softmax(logits), y_target)
where y_target blends ground truth and Jev's soft calibrated distribution!

All training uses strictly disjoint `train.jsonl` + `train_jev_teacher.jsonl` (zero overlap with cal.jsonl or eval.jsonl).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import (
    PointerHead,
    build_state_prefix,
    format_question_logit,
    format_question_pointer,
    load_images_from_request,
)


def parse_teacher_dist(qspec: dict, teacher_ans: dict | None) -> list[float] | None:
    if not isinstance(teacher_ans, dict):
        return None
    qtype = qspec["type"]
    if qtype == "noul" and "noul" in teacher_ans:
        p1 = min(max(float(teacher_ans["noul"]), 1e-4), 1.0 - 1e-4)
        return [1.0 - p1, p1]
    elif qtype == "choice" and isinstance(teacher_ans.get("probabilities"), dict):
        keys = list(qspec["criteria"].keys())
        probs = [max(float(teacher_ans["probabilities"].get(k, 0.0)), 1e-4) for k in keys]
        s = sum(probs)
        return [x / s for x in probs]
    elif qtype == "score" and isinstance(teacher_ans.get("probabilities"), dict):
        k_n = len(qspec["criteria"])
        probs = [max(float(teacher_ans["probabilities"].get(str(i), 0.0)), 1e-4) for i in range(k_n)]
        s = sum(probs)
        return [x / s for x in probs]
    return None


def gt_index(qspec: dict, label) -> int:
    qtype = qspec["type"]
    if qtype == "noul":
        return 1 if bool(label) else 0
    elif qtype == "choice":
        return list(qspec["criteria"].keys()).index(label)
    elif qtype == "score":
        return int(label)
    raise ValueError(qtype)


def compute_loss(
    logits: torch.Tensor,  # (K,) float32
    y_idx: int,
    p_jev: list[float] | None,
    alpha_gt: float,
    alpha_kl: float,
    alpha_brier: float,
    kl_temp: float = 1.0,
) -> torch.Tensor:
    K = logits.shape[0]
    y_t = torch.tensor(y_idx, dtype=torch.long, device=logits.device)
    loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if alpha_gt > 0:
        loss = loss + alpha_gt * F.cross_entropy(logits.unsqueeze(0), y_t.unsqueeze(0))

    probs = F.softmax(logits, dim=-1)
    if alpha_kl > 0 and p_jev is not None:
        pt = torch.tensor(p_jev, dtype=torch.float32, device=logits.device)
        # KL(p_jev || softmax(logits / kl_temp))
        log_ps = F.log_softmax(logits / kl_temp, dim=-1)
        kl = F.kl_div(log_ps, pt, reduction="sum") * (kl_temp ** 2)
        loss = loss + alpha_kl * kl

    if alpha_brier > 0:
        if p_jev is not None and alpha_kl > 0:
            # Target soft distribution blended with GT (50/50 if both active, else pure GT or pure Jev)
            onehot = F.one_hot(y_t, num_classes=K).float()
            pt = torch.tensor(p_jev, dtype=torch.float32, device=logits.device)
            w_gt = alpha_gt / max(alpha_gt + alpha_kl, 1e-6)
            target = w_gt * onehot + (1.0 - w_gt) * pt
        else:
            target = F.one_hot(y_t, num_classes=K).float()
        brier = ((probs - target) ** 2).sum()
        loss = loss + alpha_brier * brier

    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--mode", choices=["logit", "pointer"], required=True)
    ap.add_argument("--bench-dir", default="./data")
    ap.add_argument("--out-dir", default="./runs")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--alpha-gt", type=float, default=0.5)
    ap.add_argument("--alpha-kl", type=float, default=0.5)
    ap.add_argument("--alpha-brier", type=float, default=0.5)
    ap.add_argument("--d-latent", type=int, default=256)
    ap.add_argument("--max-img-pixels", type=int, default=512 * 384)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--train-vision", action="store_true", help="Also apply LoRA to vision merger/proj layers")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    bench_dir = Path(args.bench_dir)
    save_dir = Path(args.out_dir) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    train_items = [json.loads(l) for l in open(bench_dir / "train.jsonl")]
    teacher_by_id = {r["id"]: r for r in (json.loads(l) for l in open(bench_dir / "train_jev_teacher.jsonl"))}
    if args.max_items > 0:
        train_items = train_items[:args.max_items]

    # Flatten into (item, qname) training examples for clean gradient flow without KV-cache detach issues
    # (At inference we still use shared-state 1-prefill batching; during training each forward is exact!)
    examples = []
    for it in train_items:
        t_ans = (teacher_by_id.get(it["id"]) or {}).get("answers") or {}
        for qn in it["questions"]:
            examples.append((it, qn, t_ans.get(qn)))

    print(f"[{args.name}] model={args.model} mode={args.mode} items={len(train_items)} q_examples={len(examples)} epochs={args.epochs}", flush=True)

    proc = AutoProcessor.from_pretrained(args.model)
    tok = proc.tokenizer
    base = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    base.config.use_cache = False

    # Target language model linears (both full-attn q/k/v/o + linear-attn in_proj/out_proj + MLP gate/up/down)
    # Inspect actual linear names dynamically so it works on both Qwen3.5 and Qwen3-VL!
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"]
    # Filter to modules that actually exist in language_model (and optionally visual)
    existing_suffixes = set()
    for n, m in base.named_modules():
        if isinstance(m, nn.Linear):
            if ("language_model" in n) or (args.train_vision and "visual" in n):
                suf = n.split(".")[-1]
                if suf in target_modules:
                    existing_suffixes.add(suf)
    # Use regex to restrict to language_model (unless train_vision)
    if args.train_vision:
        target_regex = r".*\.(" + "|".join(sorted(existing_suffixes)) + r")$"
    else:
        target_regex = r".*language_model.*\.(" + "|".join(sorted(existing_suffixes)) + r")$"
    print(f"[{args.name}] LoRA targets: {target_regex}", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_regex,
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    cfg = base.config
    d_embed = getattr(getattr(cfg, "text_config", cfg), "hidden_size")
    pointer_head = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    if args.mode == "pointer":
        pointer_head = PointerHead(d_embed, d_latent=args.d_latent).to("cuda")
        param_groups.append({"params": list(pointer_head.parameters()), "lr": args.head_lr})
        print(f"[{args.name}] PointerHead params: {sum(p.numel() for p in pointer_head.parameters()):,}", flush=True)

    # Precompute logit-mode token IDs
    yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["Yes", "yes", "True", "true"] if len(tok.encode(w, add_special_tokens=False)) == 1})
    no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ["No", "no", "False", "false"] if len(tok.encode(w, add_special_tokens=False)) == 1})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.01)
    total_steps = math.ceil(len(examples) * args.epochs / args.accum)
    warmup_steps = max(10, int(0.06 * total_steps))

    def lr_scale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    # Cache loaded/resized images in RAM so epochs are fast
    img_cache: dict[str, list] = {}
    def get_imgs(it):
        iid = it["id"]
        if iid not in img_cache:
            img_cache[iid] = load_images_from_request(it, bench_dir=bench_dir)
        return img_cache[iid]

    model.train()
    if pointer_head is not None:
        pointer_head.train()

    opt_step = 0
    t_start = time.perf_counter()
    for ep in range(args.epochs):
        order = list(range(len(examples)))
        random.shuffle(order)
        ep_loss = 0.0
        ep_corr = 0
        ep_n = 0
        opt.zero_grad(set_to_none=True)

        for step_i, idx in enumerate(order):
            it, qn, t_ans = examples[idx]
            qspec = it["questions"][qn]
            qtype = qspec["type"]
            y_idx = gt_index(qspec, it["labels"][qn])
            p_jev = parse_teacher_dist(qspec, t_ans)
            imgs = get_imgs(it)
            prefix_txt, pil_imgs, _ = build_state_prefix(proc, it["state"], imgs, max_img_pixels=args.max_img_pixels)

            if args.mode == "logit":
                q_txt, keys, labs = format_question_logit(qspec)
                full_txt = prefix_txt + q_txt
                if pil_imgs:
                    inp = proc(text=[full_txt], images=pil_imgs, return_tensors="pt")
                else:
                    inp = proc(text=[full_txt], return_tensors="pt")
                inp = {k: v.to("cuda") if torch.is_tensor(v) else v for k, v in inp.items()}
                # Forward through inner model + only last token through lm_head to save huge VRAM!
                inner = model.base_model.model.model
                out = inner(**inp, use_cache=False)
                h_last = out.last_hidden_state[:, -1:, :]  # (1, 1, D)
                lm_head = model.base_model.model.lm_head
                logits_v = lm_head(h_last)[0, 0].float()
                if qtype == "noul":
                    l_no = torch.logsumexp(logits_v[no_ids], dim=0)
                    l_yes = torch.logsumexp(logits_v[yes_ids], dim=0)
                    raw_l = torch.stack([l_no, l_yes])
                else:
                    tids = [tok.encode(lab, add_special_tokens=False)[0] for lab in labs]
                    raw_l = logits_v[tids]
            else:
                # Pointer mode: tokenize prefix + exact question tokens, splice into input_ids
                if pil_imgs:
                    p_inp = proc(text=[prefix_txt], images=pil_imgs, return_tensors="pt")
                else:
                    p_inp = proc(text=[prefix_txt], return_tensors="pt")
                p_len = int(p_inp["input_ids"].shape[1])
                q_ids_list, opt_pos, dec_pos, keys = format_question_pointer(qspec, tok)
                q_ids = torch.tensor([q_ids_list], dtype=torch.long)
                full_ids = torch.cat([p_inp["input_ids"], q_ids], dim=1)
                full_mask = torch.ones_like(full_ids)
                inp = {"input_ids": full_ids.to("cuda"), "attention_mask": full_mask.to("cuda")}
                if "pixel_values" in p_inp:
                    inp["pixel_values"] = p_inp["pixel_values"].to("cuda")
                if "image_grid_thw" in p_inp:
                    inp["image_grid_thw"] = p_inp["image_grid_thw"].to("cuda")
                if "mm_token_type_ids" in p_inp:
                    mm_q = torch.zeros((1, len(q_ids_list)), dtype=p_inp["mm_token_type_ids"].dtype)
                    inp["mm_token_type_ids"] = torch.cat([p_inp["mm_token_type_ids"], mm_q], dim=1).to("cuda")

                inner = model.base_model.model.model
                out = inner(**inp, use_cache=False)
                h = out.last_hidden_state[0]  # (L, D)
                h_opts = h[[p_len + o for o in opt_pos]]  # (K, D)
                h_dec = h[p_len + dec_pos]                 # (D,)
                raw_l = pointer_head.forward_one(h_opts, h_dec, qtype=qtype)

            loss = compute_loss(raw_l, y_idx, p_jev, args.alpha_gt, args.alpha_kl, args.alpha_brier)
            (loss / args.accum).backward()

            ep_loss += float(loss.item())
            ep_corr += int(int(raw_l.argmax().item()) == y_idx)
            ep_n += 1

            if (step_i + 1) % args.accum == 0 or (step_i + 1) == len(order):
                all_p = [p for g in param_groups for p in g["params"] if p.grad is not None]
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

            if (step_i + 1) % 300 == 0 or (step_i + 1) == len(order):
                el = time.perf_counter() - t_start
                print(
                    f"  ep={ep+1}/{args.epochs} step={step_i+1}/{len(order)} "
                    f"loss={ep_loss/ep_n:.4f} acc={ep_corr/ep_n:.3f} lr={sched.get_last_lr()[0]:.2e} ({el:.0f}s)",
                    flush=True,
                )

    # Save LoRA adapter + pointer head + config
    adapter_dir = save_dir / "adapter"
    model.save_pretrained(adapter_dir)
    if pointer_head is not None:
        torch.save(
            {
                "d_embed": d_embed,
                "d_latent": args.d_latent,
                "state_dict": pointer_head.state_dict(),
                "temps": pointer_head.temps,
                "noul_bias": pointer_head.noul_bias,
            },
            save_dir / "pointer_head.pt",
        )
    (save_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[{args.name}] SAVED to {save_dir} in {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
