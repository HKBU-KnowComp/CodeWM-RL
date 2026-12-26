#!/usr/bin/env python3
"""Single- or multi-GPU (DDP) LoRA SFT for factored Python world models.

Matches `scripts/train_dsl_sft.py` Volta kernels (fp16 base + reference linear
attention + fp32 LoRA adapters + answer-only `logits_to_keep` cross-entropy),
extended with PyTorch DDP (`torchrun --nproc_per_node=4`) and per-epoch
checkpoints so 6,000-10,000 examples train in a few hours on 4x V100.

Examples:
  # Single GPU:
  python3.11 scripts/train_py_sft.py --data D --out O --epochs 2 --max-len 4608
  # 4-GPU DDP:
  torchrun --nproc_per_node=4 scripts/train_py_sft.py --data D --out O --epochs 2 --max-len 4608
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.utils.checkpoint

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def encode(tok, messages: list, max_len: int, thinking: bool = False) -> dict | None:
    prompt = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    full = tok.apply_chat_template(messages, tokenize=False, enable_thinking=thinking)
    assert full.startswith(prompt), "the chat template does not extend the generation prompt"
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(full[len(prompt) :].rstrip("\n"), add_special_tokens=False)["input_ids"]
    if not a_ids or len(p_ids) + len(a_ids) > max_len:
        return None
    return {"input_ids": p_ids + a_ids, "n_ans": len(a_ids)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0, help="stop after this many local microsteps (0 = all)")
    p.add_argument("--grad-accum", type=int, default=4, help="microsteps per optimizer step per GPU")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--max-len", type=int, default=4608)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--loss-chunk", type=int, default=512, help="answer tokens per checkpointed lm_head + CE chunk")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--longest-first", action="store_true")
    p.add_argument("--save-every", type=int, default=0, help="save mid-epoch checkpoint every N optimizer steps (0 = off)")
    p.add_argument("--val-data", type=Path, default=None, help="optional validation JSONL evaluated at --save-every & epoch end")
    p.add_argument("--max-val-examples", type=int, default=200, help="cap validation set size for fast sharded DDP eval (0 = all)")
    args = p.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    random.seed(args.seed)
    torch.manual_seed(args.seed + rank)

    from codewm_rl.student_load import LORA_TARGETS, load_student_model, prepare_student_kernels

    prepare_student_kernels()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None) or proc

    rows = [json.loads(x) for x in args.data.read_text().splitlines() if x.strip()]
    data = [e for e in (encode(tok, r["messages"], args.max_len, bool(r.get("thinking"))) for r in rows) if e is not None]
    val_data: list[dict] = []
    if args.val_data is not None and args.val_data.exists():
        vrows = [json.loads(x) for x in args.val_data.read_text().splitlines() if x.strip()]
        val_data = [e for e in (encode(tok, r["messages"], args.max_len, bool(r.get("thinking"))) for r in vrows) if e is not None]
        if args.max_val_examples and len(val_data) > args.max_val_examples:
            rng_val = random.Random(args.seed + 7777)
            idxs = list(range(len(val_data)))
            rng_val.shuffle(idxs)
            val_data = [val_data[j] for j in sorted(idxs[: args.max_val_examples])]
    if rank == 0:
        print(
            f"[rank0] world_size={world_size} examples={len(data)}/{len(rows)} "
            f"(dropped>{args.max_len}) max_tok={max(len(e['input_ids']) for e in data)} val={len(val_data)}",
            flush=True,
        )

    raw_model = load_student_model(args.base_model, device_map={"": local_rank})
    raw_model.config.use_cache = False
    raw_model.gradient_checkpointing_enable()
    raw_model.enable_input_require_grads()
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
    )
    raw_model = get_peft_model(raw_model, lora, autocast_adapter_dtype=True)
    for q in raw_model.parameters():
        if q.requires_grad:
            q.data = q.data.float()
    if rank == 0:
        raw_model.print_trainable_parameters()
    # The forward returns final-norm hidden states; the frozen lm_head is applied in checkpointed
    # chunks so answer logits never materialize at full vocab x answer length.
    inner = raw_model.get_base_model()
    lm_head = inner.lm_head
    inner.lm_head = torch.nn.Identity()

    def _ce_sum(h: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        logits = lm_head(h).float()
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum")

    def answer_loss(net: torch.nn.Module, ids: torch.Tensor, n_ans: int) -> torch.Tensor:
        h = net(input_ids=ids, logits_to_keep=n_ans + 1).logits[:, :-1]
        tgt = ids[:, -n_ans:]
        total = h.new_zeros((), dtype=torch.float32)
        for s in range(0, n_ans, args.loss_chunk):
            hc, tc = h[:, s : s + args.loss_chunk], tgt[:, s : s + args.loss_chunk]
            total = total + (torch.utils.checkpoint.checkpoint(_ce_sum, hc, tc, use_reentrant=False) if torch.is_grad_enabled() else _ce_sum(hc, tc))
        return total / n_ans

    model = (
        torch.nn.parallel.DistributedDataParallel(
            raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
        )
        if is_ddp
        else raw_model
    )

    params = [q for q in raw_model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    # Equal per-rank steps so DDP all-reduce never deadlocks
    per_rank = len(data) // world_size
    total_micro = (per_rank * args.epochs) if not args.max_steps else args.max_steps
    total_opt = max(1, total_micro // args.grad_accum)
    warmup = max(5, min(30, total_opt // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / warmup) * max(0.05, 1.0 - k / max(1, total_opt))
    )

    def _eval_val() -> float | None:
        if not val_data:
            return None
        raw_model.eval()
        tot_loss = 0.0
        cnt = 0
        my_val = val_data[rank::world_size] if is_ddp else val_data
        with torch.no_grad():
            for vex in my_val:
                vids = torch.tensor([vex["input_ids"]], device=device)
                vn = vex["n_ans"]
                vloss = answer_loss(raw_model, vids, vn)
                tot_loss += float(vloss)
                cnt += 1
        raw_model.train()
        if is_ddp:
            stats = torch.tensor([tot_loss, float(cnt)], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            tot_loss, cnt = float(stats[0].item()), int(stats[1].item())
        return tot_loss / max(1, cnt)

    model.train()
    log: list[dict] = []
    val_log: list[dict] = []
    step = 0
    opt_step = 0
    best_val: tuple[float, int] | None = None
    t0 = time.time()

    for epoch in range(args.epochs):
        rng_ep = random.Random(args.seed + epoch * 1009)
        order = list(range(len(data)))
        rng_ep.shuffle(order)
        if args.longest_first and epoch == 0:
            order.sort(key=lambda j: -len(data[j]["input_ids"]))
        order = order[: per_rank * world_size]
        my_order = order[rank::world_size]

        for i in my_order:
            ex = data[i]
            ids = torch.tensor([ex["input_ids"]], device=device)
            n_ans = ex["n_ans"]
            step += 1
            sync_now = (step % args.grad_accum == 0) or (args.max_steps and step >= args.max_steps)
            ctx = model.no_sync() if (is_ddp and not sync_now) else contextlib.nullcontext()
            with ctx:
                loss = answer_loss(model, ids, n_ans)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"rank {rank}: non-finite loss at step {step} ({ids.shape[1]} tokens)")
                (loss / args.grad_accum).backward()

            if sync_now:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if args.save_every and opt_step % args.save_every == 0:
                    vloss = _eval_val()
                    if is_ddp:
                        dist.barrier()
                    if rank == 0:
                        ckpt_dir = args.out / f"adapter_opt{opt_step}"
                        raw_model.save_pretrained(ckpt_dir)
                        tok.save_pretrained(ckpt_dir)
                        if vloss is not None:
                            val_log.append({"opt_step": opt_step, "step": step, "val_loss": round(vloss, 5)})
                            print(f"[rank0] opt_step={opt_step} val_loss={vloss:.4f} saved {ckpt_dir}", flush=True)
                            if best_val is None or vloss < best_val[0]:
                                best_val = (vloss, opt_step)
                                best_dir = args.out / "adapter_best_val"
                                raw_model.save_pretrained(best_dir)
                                tok.save_pretrained(best_dir)
                        else:
                            print(f"[rank0] opt_step={opt_step} saved {ckpt_dir}", flush=True)
                    if is_ddp:
                        dist.barrier()

            if rank == 0:
                log.append({"step": step, "epoch": epoch, "loss": float(loss), "tokens": int(ids.shape[1])})
                if step % 25 == 0 or step == 1:
                    peak = torch.cuda.max_memory_allocated(device) / 2**30 if torch.cuda.is_available() else 0.0
                    print(
                        f"step {step}/{total_micro} (x{world_size}) epoch {epoch} loss {float(loss):.4f} "
                        f"tokens {ids.shape[1]} lr {sched.get_last_lr()[0]:.2e} peak {peak:.1f} GiB {time.time() - t0:.0f}s",
                        flush=True,
                    )
            if args.max_steps and step >= args.max_steps:
                break

        if is_ddp:
            dist.barrier()
        if rank == 0 and not args.max_steps and epoch < args.epochs - 1:
            ep_dir = args.out / f"adapter_ep{epoch + 1}"
            raw_model.save_pretrained(ep_dir)
            tok.save_pretrained(ep_dir)
            print(f"[rank0] saved checkpoint {ep_dir}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    final_val = _eval_val()
    if is_ddp:
        dist.barrier()
    if rank == 0:
        if final_val is not None:
            val_log.append({"opt_step": opt_step, "step": step, "val_loss": round(final_val, 5)})
            if best_val is None or final_val < best_val[0]:
                best_val = (final_val, opt_step)
                raw_model.save_pretrained(args.out / "adapter_best_val")
                tok.save_pretrained(args.out / "adapter_best_val")
        raw_model.save_pretrained(args.out / "adapter")
        tok.save_pretrained(args.out / "adapter")
        (args.out / "train_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log))
        if val_log:
            (args.out / "val_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in val_log))
        last = [x["loss"] for x in log[-per_rank:]]
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if torch.cuda.is_available() else 0.0
        summary = {
            "base_model": args.base_model,
            "data": str(args.data),
            "world_size": world_size,
            "examples": len(data),
            "local_steps": step,
            "opt_steps": opt_step,
            "epochs": args.epochs,
            "lr": args.lr,
            "lora_r": args.lora_r,
            "grad_accum": args.grad_accum,
            "effective_batch": world_size * args.grad_accum,
            "max_len": args.max_len,
            "mean_loss_last_epoch": sum(last) / max(1, len(last)),
            "best_val": {"loss": round(best_val[0], 5), "opt_step": best_val[1]} if best_val else None,
            "seconds": round(time.time() - t0),
            "peak_gib": round(peak, 2),
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2), flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
