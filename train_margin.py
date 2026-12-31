#!/usr/bin/env python3
"""Train LaBSE v6 with Margin Ranking Loss + BASE Anchoring + Detached BCE NullGateHead.

Key architectural fixes over v5:
  1. Replaces never-saturating log_softmax with HARD-NEGATIVE MARGIN LOSS (m=0.15):
     stops gradient as soon as cos(pos) - cos(hard_neg) >= 0.15 -> preserves repeated
     words (莫1 vs 莫2) and rare transliterated names at BASE LaBSE's healthy geometry!
  2. Strengthens BASE LaBSE anchoring (w_cls=1.0 on pooler, w_tok=0.5 on layers 6-9).
  3. DETACHES NullGateHead inputs (vs.detach(), vt.detach()) and trains it with BCE
     -> ZERO <NULL> gradient flows back into the LaBSE encoder!
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, r"d:\Inteyvat-Wiki-data\alignments")
sys.path.insert(0, r"C:\Users\zz274\.gemini\antigravity\brain\9805b0f0-fa0f-489f-a68a-e73564681b97\scratch")
import build_alignments as ba  # noqa: E402
import train_alignments as ta  # noqa: E402
import eval_expanded_14l as ev14  # noqa: E402
import eval_stress_pareto as esp  # noqa: E402

DATA_PATH = Path(r"d:\Inteyvat-Wiki-data\.cache\alignments\silver-v4.jsonl")
OUT_DIR = Path(r"C:\Users\zz274\.gemini\antigravity\brain\9805b0f0-fa0f-489f-a68a-e73564681b97\scratch\labse_v6b_margin")
LAYERS = [6, 7, 8, 9]
NULL_COV_GATE = 0.70
MARGIN = 0.20
W_CLS_ANC = 1.0
W_TOK_ANC = 0.30
SCALE_EVAL = 12.0


class DetachedNullHead(nn.Module):
    """Binary alignability classifier operating on detached token embeddings."""
    def __init__(self, hidden: int = 768):
        super().__init__()
        self.s_head = nn.Linear(hidden, 1)
        self.t_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.s_head.weight)
        nn.init.constant_(self.s_head.bias, 1.0)
        nn.init.zeros_(self.t_head.weight)
        nn.init.constant_(self.t_head.bias, 1.0)


def pairwise_margin_loss(cos_mat: torch.Tensor, tgt_mat: torch.Tensor, margin: float = MARGIN) -> torch.Tensor:
    """Bi-directional hard-negative margin loss on cosine similarity matrix.

    For each row i with positive mask pos_mask[i], pulls min_pos or mean_pos above
    hardest negative (max_neg) by at least `margin`. Gradient is EXACTLY 0 once
    cos_pos - cos_hard_neg >= margin.
    """
    pos_mask = tgt_mat > 0
    neg_mask = ~pos_mask

    # Source -> Target
    l_st = cos_mat.new_tensor(0.0)
    row_valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if row_valid.any():
        cm = cos_mat[row_valid]
        pm = pos_mask[row_valid]
        nm = neg_mask[row_valid]
        # Weighted positive cosine per row (handles 1:N spans cleanly)
        w = tgt_mat[row_valid]
        w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pos_c = (cm * w_norm).sum(dim=1)
        # Hardest negative per row
        hard_neg_c = cm.masked_fill(~nm, -1e4).max(dim=1).values
        l_st = F.relu(margin - (pos_c - hard_neg_c)).mean()

    # Target -> Source
    l_ts = cos_mat.new_tensor(0.0)
    col_valid = pos_mask.any(dim=0) & neg_mask.any(dim=0)
    if col_valid.any():
        cm = cos_mat[:, col_valid].transpose(0, 1)
        pm = pos_mask[:, col_valid].transpose(0, 1)
        nm = neg_mask[:, col_valid].transpose(0, 1)
        w = tgt_mat[:, col_valid].transpose(0, 1)
        w_norm = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pos_c = (cm * w_norm).sum(dim=1)
        hard_neg_c = cm.masked_fill(~nm, -1e4).max(dim=1).values
        l_ts = F.relu(margin - (pos_c - hard_neg_c)).mean()

    return 0.5 * (l_st + l_ts)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = [json.loads(l) for l in DATA_PATH.read_text("utf-8").splitlines() if l.strip()]
    n_gate = sum(1 for r in records if r.get("han_cov", 0.0) >= NULL_COV_GATE)
    print(f"Training LaBSE v6 (Margin={MARGIN} + Anchor + Detached BCE Null) | recs={len(records)} | gate={n_gate} | device={device}", flush=True)

    base_id = "sentence-transformers/LaBSE"
    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    enc = AutoModel.from_pretrained(base_id, dtype=torch.float32).to(device)
    base_enc = AutoModel.from_pretrained(base_id, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    for p in base_enc.parameters():
        p.requires_grad_(False)
    null_head = DetachedNullHead(hidden=enc.config.hidden_size).to(device)

    epochs = 4
    bs = 12
    opt = torch.optim.AdamW([
        {"params": enc.parameters(), "lr": 1.0e-5, "weight_decay": 0.01},
        {"params": null_head.parameters(), "lr": 5.0e-4, "weight_decay": 0.01},
    ])
    total_steps = max(1, ((len(records) + bs - 1) // bs) * epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1.0e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.perf_counter()
    for ep in range(epochs):
        enc.train()
        null_head.train()
        random.Random(1600 + ep).shuffle(records)
        ep_m = ep_anc = ep_nl = 0.0
        steps = 0
        for i in range(0, len(records), bs):
            batch = records[i:i + bs]
            es = tok([r["src"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=256, return_offsets_mapping=True)
            et = tok([r["tgt"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=256, return_offsets_mapping=True)
            s_offs = es.pop("offset_mapping").tolist()
            t_offs = et.pop("offset_mapping").tolist()
            es = {k: v.to(device) for k, v in es.items()}
            et = {k: v.to(device) for k, v in et.items()}

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                bs_out = base_enc(**es, output_hidden_states=True)
                bt_out = base_enc(**et, output_hidden_states=True)
                b_s_tok = F.normalize(torch.stack([bs_out.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
                b_t_tok = F.normalize(torch.stack([bt_out.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
                b_s_cls = F.normalize(bs_out.pooler_output.float(), dim=-1)
                b_t_cls = F.normalize(bt_out.pooler_output.float(), dim=-1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                s_out = enc(**es, output_hidden_states=True)
                t_out = enc(**et, output_hidden_states=True)
                out_s = F.normalize(torch.stack([s_out.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
                out_t = F.normalize(torch.stack([t_out.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
                s_cls = F.normalize(s_out.pooler_output.float(), dim=-1)
                t_cls = F.normalize(t_out.pooler_output.float(), dim=-1)

                l_cls_anc = 0.5 * ((1.0 - (s_cls * b_s_cls).sum(dim=-1)).mean() + (1.0 - (t_cls * b_t_cls).sum(dim=-1)).mean())

                m_sum = ta_sum = nl_sum = None
                valid_ex = nl_ex = 0
                for b_idx, rec in enumerate(batch):
                    sv = [k for k, (a, c) in enumerate(s_offs[b_idx]) if c > a]
                    tv = [k for k, (a, c) in enumerate(t_offs[b_idx]) if c > a]
                    if not sv or not tv:
                        continue
                    src_txt = rec["src"]
                    tgt_mat = torch.zeros((len(sv), len(tv)), dtype=torch.float32, device=device)
                    pos_s_words = set()
                    for sp_s0, sp_s1, sp_t0, sp_t1 in rec["spans"]:
                        zw = src_txt[sp_s0:sp_s1].strip()
                        if len(zw) >= 2:
                            pos_s_words.add(zw)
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

                    vs = out_s[b_idx, sv, :]
                    vt = out_t[b_idx, tv, :]
                    cos_mat = torch.matmul(vs, vt.transpose(0, 1))
                    lm = pairwise_margin_loss(cos_mat, tgt_mat, margin=MARGIN)
                    lt = 0.5 * (
                        (1.0 - (vs * b_s_tok[b_idx, sv, :]).sum(dim=-1)).mean()
                        + (1.0 - (vt * b_t_tok[b_idx, tv, :]).sum(dim=-1)).mean()
                    )
                    m_sum = lm if m_sum is None else (m_sum + lm)
                    ta_sum = lt if ta_sum is None else (ta_sum + lt)
                    valid_ex += 1

                    # Detached BCE alignability classifier (ZERO gradient to encoder!)
                    if rec.get("han_cov", 0.0) >= NULL_COV_GATE:
                        s_rep = torch.zeros(len(sv), dtype=torch.bool, device=device)
                        for w in pos_s_words:
                            pos = src_txt.find(w)
                            while pos >= 0:
                                for ii, ti in enumerate(sv):
                                    if s_offs[b_idx][ti][1] > pos and s_offs[b_idx][ti][0] < pos + len(w):
                                        s_rep[ii] = True
                                pos = src_txt.find(w, pos + 1)
                        s_use = row_has | (~s_rep)
                        s_logit = null_head.s_head(vs.detach()).squeeze(-1)[s_use]
                        s_y = row_has[s_use].float()
                        t_logit = null_head.t_head(vt.detach()).squeeze(-1)
                        t_y = col_has.float()
                        lnl = 0.5 * (
                            F.binary_cross_entropy_with_logits(s_logit, s_y)
                            + F.binary_cross_entropy_with_logits(t_logit, t_y)
                        )
                        nl_sum = lnl if nl_sum is None else (nl_sum + lnl)
                        nl_ex += 1

            if m_sum is not None and valid_ex > 0:
                l_m = m_sum / valid_ex
                l_ta = ta_sum / valid_ex
                l_nl = (nl_sum / nl_ex) if (nl_sum is not None and nl_ex > 0) else l_m.new_tensor(0.0)
                loss = l_m + W_CLS_ANC * l_cls_anc + W_TOK_ANC * l_ta + l_nl
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(null_head.parameters()), 1.0)
                prev = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prev:
                    sched.step()
                ep_m += float(l_m.item())
                ep_anc += float(l_cls_anc.item())
                ep_nl += float(l_nl.item())
                steps += 1
        print(f"  [ep {ep+1}/{epochs}] margin={ep_m/max(steps,1):.4f} cls_anc={ep_anc/max(steps,1):.4f} null_bce={ep_nl/max(steps,1):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    del base_enc
    if device == "cuda":
        torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enc.half().save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    torch.save({"state_dict": null_head.state_dict(), "mode": "detached_bce"}, OUT_DIR / "null_head.pt")
    print(f"Saved v6 to {OUT_DIR} in {time.perf_counter()-t0:.1f}s", flush=True)

    # === Immediate diagnostics ===
    enc.eval()
    null_head.eval()
    zh2 = ba.read_json(ev14.DATA_ROOT / "zh_hans/book/items/general_history_of_snezhnaya_ii.json")["info"][2]["description"]
    en2 = ba.read_json(ev14.DATA_ROOT / "en/book/items/general_history_of_snezhnaya_ii.json")["info"][2]["description"]
    ht2 = ba.read_json(ev14.DATA_ROOT / "zh_hant/book/items/general_history_of_snezhnaya_ii.json")["info"][2]["description"]

    # 1. [CLS] health
    segs = [(s, t) for _, s, _, t in ba.split_into_segments(zh2, en2) if len(s) > 15][:10]
    es = tok([s for s, _ in segs], return_tensors="pt", padding=True, truncation=True, max_length=256)
    et = tok([t for _, t in segs], return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        se = F.normalize(enc(**{k: v.to(device) for k, v in es.items()}).pooler_output.float(), dim=-1)
        te = F.normalize(enc(**{k: v.to(device) for k, v in et.items()}).pooler_output.float(), dim=-1)
        rm = (se @ te.T).max(dim=1).values
    print(f"\n[CLS] pooler_output sim1 row-max: min={rm.min():.3f}, med={rm.median():.3f}, max={rm.max():.3f}", flush=True)

    # 2. Vol II line 18 zh_hant Monomakh diagnostic
    zl = zh2.split("\n")[18]; tl = ht2.split("\n")[18]
    es = tok([zl], return_tensors="pt", return_offsets_mapping=True)
    et = tok([tl], return_tensors="pt", return_offsets_mapping=True)
    so = es.pop("offset_mapping").tolist()[0]; to = et.pop("offset_mapping").tolist()[0]
    with torch.no_grad():
        hs_s = enc(**{k: v.to(device) for k, v in es.items()}, output_hidden_states=True).hidden_states
        hs_t = enc(**{k: v.to(device) for k, v in et.items()}, output_hidden_states=True).hidden_states
        os_ = F.normalize(torch.stack([hs_s[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
        ot_ = F.normalize(torch.stack([hs_t[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
    sv = [k for k, (a, c) in enumerate(so) if c > a]; tv = [k for k, (a, c) in enumerate(to) if c > a]
    vs = os_[0, sv, :]; vt = ot_[0, tv, :]
    s_sp = [tuple(so[k]) for k in sv]; t_sp = [tuple(to[k]) for k in tv]
    cos_m = (vs @ vt.T).cpu()
    p_s = torch.sigmoid(null_head.s_head(vs).squeeze(-1)).cpu()
    p_t = torch.sigmoid(null_head.t_head(vt).squeeze(-1)).cpu()
    print(f"\n=== Vol II line 18 zh_hant cos stats: mean={cos_m.mean():.3f} std={cos_m.std():.3f} max={cos_m.max():.3f} ===")
    p_m1 = zl.find("莫诺马赫"); p_m2 = zl.find("莫诺马赫", p_m1 + 1); p_f = zl.find("菲利波夫")
    p_de = zl.find("的")
    for lbl, st, ln in [("菲利波夫", p_f, 4), ("莫1", p_m1, 4), ("莫2", p_m2, 4), ("的", p_de, 1)]:
        vals = []
        for idx, (a, c) in enumerate(s_sp):
            if c > st and a < st + ln:
                j = int(cos_m[idx].argmax().item())
                vals.append(f"{zl[a:c]}->{tl[t_sp[j][0]:t_sp[j][1]]} cos={float(cos_m[idx,j]):.3f} p_al={float(p_s[idx]):.2f}")
        print(f"  {lbl}: " + " | ".join(vals))
    im1 = [i for i, (a, c) in enumerate(s_sp) if c > p_m1 and a < p_m1 + 4]
    im2 = [i for i, (a, c) in enumerate(s_sp) if c > p_m2 and a < p_m2 + 4]
    tm1 = tl.find("莫諾馬赫"); tm2 = tl.find("莫諾馬赫", tm1 + 1)
    jm1 = [j for j, (a, c) in enumerate(t_sp) if c > tm1 and a < tm1 + 4]
    jm2 = [j for j, (a, c) in enumerate(t_sp) if c > tm2 and a < tm2 + 4]
    print("  occ1->t1:", [round(float(cos_m[im1[k], jm1[k]]), 3) for k in range(4)], "| occ1->t2:", [round(float(cos_m[im1[k], jm2[k]]), 3) for k in range(4)])
    print("  occ2->t1:", [round(float(cos_m[im2[k], jm1[k]]), 3) for k in range(4)], "| occ2->t2:", [round(float(cos_m[im2[k], jm2[k]]), 3) for k in range(4)])

    # 3. Standard benchmark (14l, Coll, Cov, SN, FW_drp, CW_drp, 莫1/莫2, 赫斯珀利德斯)
    def get_mats(pairs):
        out = []
        for i in range(0, len(pairs), 24):
            batch = pairs[i:i+24]
            es = tok([p[0] for p in batch], return_tensors="pt", padding=True, truncation=True, max_length=512, return_offsets_mapping=True)
            et = tok([p[1] for p in batch], return_tensors="pt", padding=True, truncation=True, max_length=512, return_offsets_mapping=True)
            so = es.pop("offset_mapping").tolist(); to = et.pop("offset_mapping").tolist()
            es = {k: v.to(device) for k, v in es.items()}; et = {k: v.to(device) for k, v in et.items()}
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                s_o = enc(**es, output_hidden_states=True); t_o = enc(**et, output_hidden_states=True)
                os_ = F.normalize(torch.stack([s_o.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
                ot_ = F.normalize(torch.stack([t_o.hidden_states[l] for l in LAYERS], dim=0).mean(dim=0).float(), dim=-1)
            for b in range(len(batch)):
                sv = [k for k, (a, c) in enumerate(so[b]) if c > a]; tv = [k for k, (a, c) in enumerate(to[b]) if c > a]
                vs = os_[b, sv, :]; vt = ot_[b, tv, :]
                out.append(((SCALE_EVAL * (vs @ vt.T)).cpu(), torch.sigmoid(null_head.s_head(vs).squeeze(-1)).cpu(), torch.sigmoid(null_head.t_head(vt).squeeze(-1)).cpu(), [tuple(so[b][k]) for k in sv], [tuple(to[b][k]) for k in tv]))
        return out

    train_keys = {(r["lang"], r["src"], r["tgt"]) for r in records}
    pos_rows = [json.loads(l) for l in Path(r"C:\Users\zz274\.gemini\antigravity\brain\9805b0f0-fa0f-489f-a68a-e73564681b97\scratch\audit_pos_v3.jsonl").read_text("utf-8").splitlines() if l.strip()]
    pos_rows = [r for r in pos_rows if r.get("ok")]
    eval_items, texts_map, _, _ = ev14.collect_eval_sets()
    unseen_lists = esp.collect_unseen_lists(train_keys, limit=560)
    zh_line = ba.to_visible_text(ba.read_json(ev14.DATA_ROOT / "zh_hans/book/items/general_history_of_snezhnaya_i.json")["info"][2]["description"]).split("\n")[1]
    en_line = ba.to_visible_text(ba.read_json(ev14.DATA_ROOT / "en/book/items/general_history_of_snezhnaya_i.json")["info"][2]["description"]).split("\n")[1]
    h_zh, h_en = next((zl_, el_) for zl_, el_ in zip(zh2.split("\n"), en2.split("\n")) if "赫斯珀利德斯" in zl_)

    ev_m = get_mats([(it["sl"], it["tl"]) for it in eval_items])
    ul_m = get_mats([(it["sl"], it["tl"]) for it in unseen_lists])
    sn_m = get_mats([(zh_line, en_line)])[0]
    pr_m = get_mats([(r["src"], r["tgt"]) for r in pos_rows])
    pb_m = get_mats([(h_zh, h_en), (zl, tl)])

    def decode(logits, ps_al, pt_al, s_sp, t_sp, sl, tl, lang, p_thr=0.5, bidir=True, temp=0.7):
        sc = ba._decode_uot_scores(logits, tau=5.0, temp=temp, iters=12)
        ks = (ps_al >= p_thr).unsqueeze(1)
        kt = (pt_al >= p_thr).unsqueeze(0)
        keep = (ks & kt) if bidir else ks
        ps = torch.where(keep, sc, torch.zeros_like(sc))
        pt = torch.where(kt, sc, torch.zeros_like(sc))
        e2f_edges = ba._dedup_list_collisions(ps, s_sp, t_sp, sl, tl, 2.0, lang)
        s2i = {sp: i for i, sp in enumerate(s_sp)}; t2i = {sp: j for j, sp in enumerate(t_sp)}
        e2f = {(s2i[(a, c)], t2i[(x, y)]) for a, c, x, y in e2f_edges}
        f2e = set(); cv, ci = torch.topk(pt, k=1, dim=0)
        for j in range(pt.shape[1]):
            if float(cv[0, j].item()) > 2.0: f2e.add((int(ci[0, j].item()), j))
        sym = ba.symmetrize_gdfa(e2f, f2e, final_mode="and")
        edges = [(s_sp[i][0], s_sp[i][1], t_sp[j][0], t_sp[j][1]) for i, j in sym]
        return ba.fill_same_target_gaps(ba.combine_hybrid([], edges, sl, tl, "zh_hans", lang, [], []), sl, 2)

    idx_lookup = {(it["cat"], it["id"], it["fkey"], it["lang"], it["li"]): i for i, it in enumerate(eval_items)}
    print("\n=== LaBSE v6 (Margin + Anchor + Detached BCE Null) Benchmark ===")
    print(f"{'Config':<20} {'14l':>15} {'Coll':>14} {'Cov':>5} {'SN':>5} | {'FW_drp':>6} {'CW_drp':>6} | 莫1/莫2(ht) | 赫斯珀")
    print("-" * 116)
    for label, p_thr, bd in [
        ("no_gate (p=0.0)",   0.00, False),
        ("uni p=0.35",        0.35, False),
        ("uni p=0.50",        0.50, False),
        ("uni p=0.65",        0.65, False),
        ("bi  p=0.35",        0.35, True),
        ("bi  p=0.50",        0.50, True),
        ("bi  p=0.65",        0.65, True),
    ]:
        ev_e = [decode(*m, it["sl"], it["tl"], it["lang"], p_thr, bd) for m, it in zip(ev_m, eval_items)]
        hits = tot = 0
        for cat, item_id, fkey, queries in ta.DEFAULT_EVAL_QUERIES:
            zv = texts_map[(cat, item_id, fkey, "zh_hans")]
            for q in queries:
                pos = zv.find(q)
                if pos < 0: continue
                li = zv[:pos].count("\n")
                for lang in ev14.ALL_LANGS:
                    idx = idx_lookup.get((cat, item_id, fkey, lang, li))
                    if idx is None: continue
                    sl_, tl_ = eval_items[idx]["sl"], eval_items[idx]["tl"]
                    q0 = sl_.find(q)
                    if q0 < 0: continue
                    tot += 1
                    if ta._merge_spans([(t0, t1) for s0, s1, t0, t1 in ev_e[idx] if s1 > q0 and s0 < q0 + len(q)], tl_, lang): hits += 1
        coll = chk = ch = cn = 0
        for m, it in zip(ul_m, unseen_lists):
            e = decode(*m, it["sl"], it["tl"], it["lang"], p_thr, bd)
            cc, kk = ev14.eval_collapse(e, it["sl"], it["tl"])
            coll += cc; chk += kk
            a, b = ev14.eval_char_cov(e, it["sl"]); ch += a; cn += b
        e_sn = decode(*sn_m, zh_line, en_line, "en", p_thr, bd)
        sn_ok = sum(sum(1 for pos in range(zh_line.find(w), zh_line.find(w) + len(w)) if exp in {en_line[t0:t1] for a, b, t0, t1 in e_sn if a <= pos < b}) for w, exp in [("至冬堡", "Snezhnograd"), ("格鲁波夫", "Glupov"), ("基捷", "Kitezh"), ("贝洛沃迪", "Belovodye"), ("费奥多罗夫娜", "Feodorovna")])
        fw_drop = fw_tot = cw_drop = cw_tot = 0
        for m, r in zip(pr_m, pos_rows):
            e = decode(*m, r["src"], r["tgt"], r["lang"], p_thr, bd)
            cov = {p for s0, s1, _, _ in e for p in range(s0, s1)}
            for er in r["errors"]:
                if er["kind"] != "wrong_target" or not er["zh"]: continue
                qi = r["src"].find(er["zh"])
                if qi < 0: continue
                dropped = not any(p in cov for p in range(qi, qi + len(er["zh"])))
                if er["pos"] == "function_word":
                    fw_tot += 1; fw_drop += int(dropped)
                elif er["pos"] in {"proper_noun", "noun", "verb", "adj_adv"}:
                    cw_tot += 1; cw_drop += int(dropped)
        e_h = decode(*pb_m[0], h_zh, h_en, "en", p_thr, bd)
        qi_h = h_zh.find("赫斯珀利德斯")
        h_txt = "".join(h_en[a:b] for a, b in ta._merge_spans([(t0, t1) for s0, s1, t0, t1 in e_h if s1 > qi_h and s0 < qi_h + 6], h_en, "en"))
        e_m = decode(*pb_m[1], zl, tl, "zh_hant", p_thr, bd)
        m1 = "".join(tl[a:b] for a, b in ta._merge_spans([(t0, t1) for s0, s1, t0, t1 in e_m if s1 > p_m1 and s0 < p_m1 + 4], tl, "zh_hant"))
        m2 = "".join(tl[a:b] for a, b in ta._merge_spans([(t0, t1) for s0, s1, t0, t1 in e_m if s1 > p_m2 and s0 < p_m2 + 4], tl, "zh_hant"))
        print(f"{label:<20} {hits:>3}/{tot}({hits/tot*100:4.1f}%) {coll:>2}/{chk}({coll/max(chk,1)*100:4.2f}%) {ch/max(cn,1)*100:4.1f}% {sn_ok:>2}/19 | {fw_drop/max(fw_tot,1)*100:5.1f}% {cw_drop/max(cw_tot,1)*100:5.1f}% | {m1 or '-'}/{m2 or '-'} | {h_txt or '-'}")


if __name__ == "__main__":
    main()

