#!/usr/bin/env python3
"""Standalone trainer for LaBSE + explicit <NULL> gate head (NullGateHead).

Key features:
  - Appends learned <NULL> logits per source/target token to softly reject unalignable tokens.
  - Coverage-gated <NULL> loss (--null-cov-gate): only supervises unannotated tokens toward
    <NULL> on high-coverage sentences so sparse silver annotations never drop real content words.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent


class NullGateHead(nn.Module):
    def __init__(self, hidden: int = 768):
        super().__init__()
        self.s_null = nn.Linear(hidden, 1)
        self.t_null = nn.Linear(hidden, 1)
        nn.init.zeros_(self.s_null.weight)
        nn.init.constant_(self.s_null.bias, 0.5)
        nn.init.zeros_(self.t_null.weight)
        nn.init.constant_(self.t_null.bias, 0.5)


def load_records(path: Path) -> list[dict]:
    recs: list[dict] = []
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            recs.append(json.loads(line))
    return recs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LaBSE + explicit <NULL> alignment model.")
    p.add_argument("--data", required=True, help="Path to cleaned silver JSONL dataset (with src, tgt, spans, optional han_cov)")
    p.add_argument("--base", default="sentence-transformers/LaBSE", help="Base HuggingFace encoder model")
    p.add_argument("--output", default=str(REPO_ROOT / "models" / "labse-qwen4-sft-14l"), help="Output checkpoint directory")
    p.add_argument("--layers", default="6,7,8,9", help="Comma-separated hidden layer indices to average")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--null-lr", type=float, default=2e-4)
    p.add_argument("--w-null", type=float, default=0.25)
    p.add_argument("--null-cov-gate", type=float, default=0.70, help="Only apply <NULL> loss when han_cov >= threshold")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--seed", type=int, default=1400)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    records = load_records(Path(args.data))
    out_dir = Path(args.output)
    n_gate = sum(1 for r in records if r.get("han_cov", 1.0) >= args.null_cov_gate)
    print(
        f"Training LaBSE + <NULL> | records={len(records)} | null_gate>={args.null_cov_gate}: {n_gate} | "
        f"layers={layers} | w_null={args.w_null} | device={device}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.base, use_fast=True)
    enc = AutoModel.from_pretrained(args.base, dtype=torch.float32).to(device)
    null_head = NullGateHead(hidden=enc.config.hidden_size).to(device)

    opt = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": args.lr, "weight_decay": 0.01},
        {"params": null_head.parameters(), "lr": args.null_lr, "weight_decay": 0.01},
    ])
    total_steps = max(1, ((len(records) + args.batch_size - 1) // args.batch_size) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.perf_counter()
    for ep in range(args.epochs):
        enc.train()
        null_head.train()
        random.Random(args.seed + ep).shuffle(records)
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(records), args.batch_size):
            batch = records[i:i + args.batch_size]
            es = tok([r["src"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=args.max_length, return_offsets_mapping=True)
            et = tok([r["tgt"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=args.max_length, return_offsets_mapping=True)
            s_offs = es.pop("offset_mapping").tolist()
            t_offs = et.pop("offset_mapping").tolist()
            es = {k: v.to(device) for k, v in es.items()}
            et = {k: v.to(device) for k, v in et.items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                hs_s = enc(**es, output_hidden_states=True).hidden_states
                hs_t = enc(**et, output_hidden_states=True).hidden_states
                out_s = torch.stack([hs_s[l] for l in layers], dim=0).mean(dim=0)
                out_t = torch.stack([hs_t[l] for l in layers], dim=0).mean(dim=0)

                loss_sum = None
                valid_ex = 0
                for b_idx, rec in enumerate(batch):
                    sv = [k for k, (a, c) in enumerate(s_offs[b_idx]) if c > a]
                    tv = [k for k, (a, c) in enumerate(t_offs[b_idx]) if c > a]
                    if not sv or not tv:
                        continue
                    tgt_mat = torch.zeros((len(sv), len(tv)), dtype=torch.float32, device=device)
                    for sp_s0, sp_s1, sp_t0, sp_t1 in rec["spans"]:
                        s_hits = [ii for ii, ti in enumerate(sv) if s_offs[b_idx][ti][1] > sp_s0 and s_offs[b_idx][ti][0] < sp_s1]
                        t_hits = [jj for jj, tj in enumerate(tv) if t_offs[b_idx][tj][1] > sp_t0 and t_offs[b_idx][tj][0] < sp_t1]
                        if s_hits and t_hits and len(s_hits) * len(t_hits) <= 400:
                            w = 1.0 / (len(s_hits) * len(t_hits)) ** 0.3
                            for ii in s_hits:
                                for jj in t_hits:
                                    tgt_mat[ii, jj] = max(float(tgt_mat[ii, jj].item()), w)
                    row_has = tgt_mat.sum(dim=1) > 0
                    col_has = tgt_mat.sum(dim=0) > 0
                    if not row_has.any() or not col_has.any():
                        continue
                    vs = out_s[b_idx, sv, :].float()
                    vt = out_t[b_idx, tv, :].float()
                    dot = torch.matmul(vs, vt.transpose(0, 1))
                    ns = null_head.s_null(vs)
                    nt = null_head.t_null(vt)

                    lp_st = F.log_softmax(torch.cat([dot, ns], dim=1), dim=-1)
                    lp_ts = F.log_softmax(torch.cat([dot.transpose(0, 1), nt], dim=1), dim=-1)

                    row_tgt = tgt_mat[row_has] / tgt_mat[row_has].sum(dim=1, keepdim=True)
                    l_st_pos = -(row_tgt * lp_st[row_has, :-1]).sum(dim=-1).mean()
                    col_sub = tgt_mat[:, col_has].transpose(0, 1)
                    col_tgt = col_sub / col_sub.sum(dim=1, keepdim=True)
                    l_ts_pos = -(col_tgt * lp_ts[col_has, :-1]).sum(dim=-1).mean()

                    ex_loss = 0.5 * (l_st_pos + l_ts_pos)
                    if rec.get("han_cov", 1.0) >= args.null_cov_gate:
                        if (~row_has).any():
                            ex_loss = ex_loss + 0.5 * args.w_null * (-lp_st[~row_has, -1].mean())
                        if (~col_has).any():
                            ex_loss = ex_loss + 0.5 * args.w_null * (-lp_ts[~col_has, -1].mean())

                    loss_sum = ex_loss if loss_sum is None else (loss_sum + ex_loss)
                    valid_ex += 1

            if loss_sum is not None and valid_ex > 0:
                loss = loss_sum / valid_ex
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(null_head.parameters()), 1.0)
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prev:
                    sched.step()
                ep_loss += float(loss.item())
                steps += 1
        print(f"  [ep {ep+1}/{args.epochs}] avg_loss={ep_loss/max(steps,1):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    enc.half().save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    torch.save(null_head.state_dict(), out_dir / "null_head.pt")
    print(f"Saved LaBSE+<NULL> checkpoint to {out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
