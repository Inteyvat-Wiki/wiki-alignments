#!/usr/bin/env python3
"""Unified multilingual alignment distillation & training CLI for Inteyvat-Wiki-data.

Subcommands:
  label   Generate verbatim-verified silver phrase/word alignments from an OpenAI-compatible LLM.
  train   Supervised fine-tuning of XLM-R Large (or compatible backbone) on JSONL silver labels.
  eval    Evaluate a trained checkpoint on a held-out lore query set with Top-K pruning.

Reuses text normalization and post-processing directly from build_alignments.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
EXPORT_DIR = REPO_ROOT
sys.path.insert(0, str(EXPORT_DIR))
import build_alignments as ba  # noqa: E402

DEFAULT_DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUTPUT_MODEL = REPO_ROOT / "models" / "labse-qwen4-sft-14l"

CLAUSE_PUNCT_RE = re.compile(r"[，。！？；,.!?;]")
LONG_NAME_HINT_RE = re.compile(r"·|[\u4e00-\u9fff]{6,}(?:王|公|帝|使|城|堡|部|族)|[「『《][^」』》]{6,18}[」』》]")
LIST_OR_NAME_HINT_RE = re.compile(r"、|·")

DEFAULT_HELD_OUT = {
    ("book", "general_history_of_snezhnaya_i"),
    ("book", "general_history_of_snezhnaya_ii"),
    ("book", "general_history_of_snezhnaya_supplement_iii"),
    ("book", "hymns_of_the_far_north_i"),
    ("book", "hymns_of_the_far_north_ii"),
    ("book", "hymns_of_the_far_north_iii"),
    ("artifact", "blizzard_strayer"),
    ("weapon", "staff_of_homa"),
}

DEFAULT_EVAL_QUERIES = [
    ("book", "general_history_of_snezhnaya_i", "info.2.description", [
        "安娜丝塔夏·费奥多罗夫娜·雪奈茨娜娅", "亥珀波瑞亚", "圣丝翠维莎歌本", "苍星",
    ]),
    ("book", "general_history_of_snezhnaya_ii", "info.2.description", [
        "雅莉亚涅·莫蕾芙娜", "基捷城", "冬契军", "森奈莫斯",
    ]),
    ("book", "general_history_of_snezhnaya_supplement_iii", "info.2.description", [
        "木乃马禾思乃真", "抹奴靺鞨雪泥真", "爱黎烈哥力野里思烈兀赤", "密赤思老王", "花思老也赤弼里保",
    ]),
    ("book", "hymns_of_the_far_north_i", "info.2.description", [
        "瑟达沃宁", "雅尼奎宁", "波赫尤拉", "派凯蒙宁",
    ]),
    ("book", "hymns_of_the_far_north_ii", "info.2.description", [
        "塔科贾·雅尼奎宁", "执祭安洛丝", "科伊塔尔",
    ]),
    ("book", "hymns_of_the_far_north_iii", "info.2.description", [
        "乌莱库塔尔", "银炬", "虚假的光明",
    ]),
    ("artifact", "blizzard_strayer", "flower.story", ["勇士"]),
    ("artifact", "blizzard_strayer", "circlet.story", ["英雄"]),
    ("weapon", "staff_of_homa", "story.0", ["烈火"]),
]

SYSTEM_PROMPT = (
    "You are a precise bilingual WORD and SHORT-PHRASE aligner for game lore texts. "
    "Given a Simplified Chinese source sentence and its official translation, output ONLY a JSON object "
    '{"pairs": [["zh_substr", "tgt_substr"], ...]}. '
    "Strict rules:\n"
    "1. Every zh_substr MUST appear verbatim in the source, and every tgt_substr MUST appear verbatim in the target.\n"
    "2. Keep ordinary content words and short phrases FINE-GRAINED (split clauses into separate pairs).\n"
    "3. Keep indivisible PROPER NAMES and full transliterated names/titles (e.g. names containing '·' or multi-syllable foreign names) INTACT as one pair.\n"
    "4. Skip punctuation-only pairs and explanations."
)


def _get_at(doc: Any, fkey: str) -> str:
    cur = doc
    for k in fkey.split("."):
        if isinstance(cur, list):
            cur = cur[int(k)] if k.isdigit() and int(k) < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(k)
        else:
            return ""
    return cur if isinstance(cur, str) else ""


def _parse_langs(raw: str, hub: str) -> list[str]:
    if raw == "all":
        return [l for l in ba.ALL_LOCALES if l != hub]
    return [l.strip() for l in raw.split(",") if l.strip() and l.strip() != hub]


def _parse_layers(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _load_silver(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Silver dataset not found: {p}")
        for line in p.read_text("utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def _collect_label_pool(
    data_root: Path,
    hub: str,
    langs: list[str],
    categories: list[str],
    per_lang: int,
    seed: int,
    long_names_only: bool,
    lists_only: bool = False,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = {l: [] for l in langs}
    for cat in categories:
        zh_dir = data_root / hub / cat / "items"
        if not zh_dir.exists():
            continue
        for fn in sorted(os.listdir(zh_dir)):
            if not fn.endswith(".json"):
                continue
            item_id = fn[:-5]
            if (cat, item_id) in DEFAULT_HELD_OUT:
                continue
            zh_doc = ba.read_json(zh_dir / fn)
            if not isinstance(zh_doc, dict):
                continue
            for lang in langs:
                t_doc = ba.read_json(data_root / lang / cat / "items" / fn)
                if not isinstance(t_doc, dict):
                    continue
                fields: list[tuple[str, str | None, str, str]] = []
                ba.collect_parallel_fields(zh_doc, t_doc, [], {}, {}, fields)
                for _, _, hv, tv in fields:
                    for _, sl, _, tl in ba.split_into_segments(hv, tv):
                        if not (12 <= len(sl) <= 160 and 12 <= len(tl) <= 480) or "{#" in sl or "{#" in tl:
                            continue
                        if long_names_only and not LONG_NAME_HINT_RE.search(sl):
                            continue
                        if lists_only and not LIST_OR_NAME_HINT_RE.search(sl):
                            continue
                        by_lang[lang].append({"cat": cat, "id": item_id, "lang": lang, "src": sl, "tgt": tl})
    out: list[dict[str, Any]] = []
    for lang in langs:
        pool = by_lang[lang]
        rng.shuffle(pool)
        picked = pool[:per_lang]
        print(f"  Pool {lang:<7}: {len(pool)} available -> picked {len(picked)}", flush=True)
        out.extend(picked)
    return out


def _label_one(item: dict[str, Any], llm_url: str, llm_model: str, timeout: int) -> dict[str, Any] | None:
    payload = {
        "model": llm_model,
        "temperature": 0.0,
        "max_tokens": 768,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Target language: {item['lang']}\nSource (zh_hans): {item['src']}\nTarget ({item['lang']}): {item['tgt']}",
            },
        ],
    }
    req = urllib.request.Request(
        llm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            res = json.loads(r.read().decode("utf-8"))
        content = (res["choices"][0]["message"].get("content") or "").strip()
        m = re.search(r"\{[\s\S]*\}", content)
        raw_pairs = json.loads(m.group(0) if m else content).get("pairs", [])
    except Exception:
        return None

    src, tgt = item["src"], item["tgt"]
    spans: list[list[int]] = []
    for p in raw_pairs:
        if not isinstance(p, list) or len(p) != 2:
            continue
        zs, ts = str(p[0]).strip(), str(p[1]).strip()
        if not zs or not ts or len(zs) > 28 or len(ts) > 80:
            continue
        if CLAUSE_PUNCT_RE.search(zs) or CLAUSE_PUNCT_RE.search(ts):
            continue
        if src.count(zs) != 1 or tgt.count(ts) != 1:
            continue
        if not ba.HAS_CONTENT_CHAR_RE.search(zs) or not ba.HAS_CONTENT_CHAR_RE.search(ts):
            continue
        s0 = src.index(zs)
        t0 = tgt.index(ts)
        spans.append([s0, s0 + len(zs), t0, t0 + len(ts)])

    if not spans:
        return None
    return {
        "cat": item["cat"],
        "id": item["id"],
        "lang": item["lang"],
        "src": src,
        "tgt": tgt,
        "spans": spans,
        "raw_count": len(raw_pairs),
    }


def cmd_label(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    langs = _parse_langs(args.langs, args.hub)
    categories = [c.strip() for c in args.categories.split(",") if c.strip()]

    seen: set[tuple[str, str, str]] = set()
    for ep in [p.strip() for p in (args.exclude_silver or "").split(",") if p.strip()]:
        ep_path = Path(ep)
        if ep_path.exists():
            for line in ep_path.read_text("utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                seen.add((obj["lang"], obj["src"], obj["tgt"]))
    kept = 0
    if out_path.exists():
        for line in out_path.read_text("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            seen.add((obj["lang"], obj["src"], obj["tgt"]))
            kept += 1

    pool = _collect_label_pool(
        data_root,
        args.hub,
        langs,
        categories,
        args.per_lang,
        args.seed,
        args.long_names_only,
        args.lists_only,
    )
    todo = [x for x in pool if (x["lang"], x["src"], x["tgt"]) not in seen]
    print(f"Cached: {kept} | To label: {len(todo)} (workers={args.workers})", flush=True)
    if not todo:
        return

    t0 = time.perf_counter()
    done = 0
    failed = 0
    with open(out_path, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_label_one, item, args.llm_url, args.llm_model, args.timeout) for item in todo]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res:
                kept += 1
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                fout.flush()
            else:
                failed += 1
            if done % 50 == 0 or done == len(todo):
                dt = time.perf_counter() - t0
                rate = done / max(dt, 1e-6)
                eta = (len(todo) - done) / max(rate, 1e-6)
                print(
                    f"  Labeled {done}/{len(todo)} ({dt:.0f}s, {dt/done:.2f}s/sent, kept={kept}, fail={failed}, ETA={eta/60:.1f}m)",
                    flush=True,
                )


def cmd_train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    records = _load_silver([Path(p.strip()) for p in args.silver.split(",") if p.strip()])
    if not records:
        raise ValueError("No training records loaded.")
    layers = _parse_layers(args.layers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training {args.base_model} -> {args.out} | records={len(records)} | layers={layers} | device={device}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    model = AutoModel.from_pretrained(args.base_model, torch_dtype=torch.float32).to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(records) + args.batch_size - 1) // args.batch_size * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.perf_counter()
    for ep in range(args.epochs):
        random.Random(args.seed + ep).shuffle(records)
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(records), args.batch_size):
            batch = records[i:i + args.batch_size]
            enc_s = tok([r["src"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=256, return_offsets_mapping=True)
            enc_t = tok([r["tgt"] for r in batch], return_tensors="pt", padding=True, truncation=True, max_length=256, return_offsets_mapping=True)
            s_offs = enc_s.pop("offset_mapping").tolist()
            t_offs = enc_t.pop("offset_mapping").tolist()
            enc_s = {k: v.to(device) for k, v in enc_s.items()}
            enc_t = {k: v.to(device) for k, v in enc_t.items()}

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                hs_s = model(**enc_s, output_hidden_states=True).hidden_states
                hs_t = model(**enc_t, output_hidden_states=True).hidden_states
                if len(layers) == 1:
                    out_s, out_t = hs_s[layers[0]], hs_t[layers[0]]
                else:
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
                        s_hits = [ii for ii, tok_i in enumerate(sv) if s_offs[b_idx][tok_i][1] > sp_s0 and s_offs[b_idx][tok_i][0] < sp_s1]
                        t_hits = [jj for jj, tok_j in enumerate(tv) if t_offs[b_idx][tok_j][1] > sp_t0 and t_offs[b_idx][tok_j][0] < sp_t1]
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
                    row_tgt = tgt_mat[row_has] / tgt_mat[row_has].sum(dim=1, keepdim=True)
                    col_sub = tgt_mat[:, col_has].transpose(0, 1)
                    col_tgt = col_sub / col_sub.sum(dim=1, keepdim=True)
                    l_st = -(row_tgt * F.log_softmax(dot[row_has], dim=-1)).sum(dim=-1).mean()
                    l_ts = -(col_tgt * F.log_softmax(dot[:, col_has].transpose(0, 1), dim=-1)).sum(dim=-1).mean()
                    ex_loss = 0.5 * (l_st + l_ts)
                    loss_sum = ex_loss if loss_sum is None else (loss_sum + ex_loss)
                    valid_ex += 1

            if loss_sum is not None and valid_ex > 0:
                loss = loss_sum / valid_ex
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                prev_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    sched.step()
                ep_loss += float(loss.item())
                steps += 1
        print(f"  [epoch {ep+1}/{args.epochs}] avg_loss={ep_loss/max(steps,1):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device == "cuda":
        model.half()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"Saved checkpoint to {out_dir} in {time.perf_counter()-t0:.1f}s", flush=True)


def _merge_spans(spans: list[tuple[int, int]], text: str, lang: str) -> list[tuple[int, int]]:
    if not spans:
        return []
    snapped = sorted({ba.snap_span_to_word(a, b, text, lang) for a, b in spans if b > a})
    snapped = [(a, b) for a, b in snapped if b > a]
    if not snapped:
        return []
    max_gap = 1 if lang in {"zh_hans", "zh_hant", "ja", "ko"} else 2
    gap_re = re.compile(r"^[\s\-—·・'’/]*$")
    merged = [snapped[0]]
    for a, b in snapped[1:]:
        pa, pb = merged[-1]
        if a <= pb or (a - pb <= max_gap and gap_re.match(text[pb:a])):
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def cmd_eval(args: argparse.Namespace) -> None:
    data_root = Path(args.data_root)
    langs = _parse_langs(args.langs, args.hub)
    layers = _parse_layers(args.layers)
    tok, model, device, layer_list = ba.load_neural_aligner(args.model, layers)

    eval_items: list[dict[str, Any]] = []
    texts_map: dict[tuple[str, str, str, str], str] = {}
    for cat, item_id, fkey, queries in DEFAULT_EVAL_QUERIES:
        zh_vis = ba.to_visible_text(_get_at(ba.read_json(data_root / args.hub / cat / "items" / f"{item_id}.json"), fkey))
        texts_map[(cat, item_id, fkey, args.hub)] = zh_vis
        zh_lines = zh_vis.split("\n")
        for lang in langs:
            t_vis = ba.to_visible_text(_get_at(ba.read_json(data_root / lang / cat / "items" / f"{item_id}.json"), fkey))
            texts_map[(cat, item_id, fkey, lang)] = t_vis
            t_lines = t_vis.split("\n")
            if len(zh_lines) != len(t_lines):
                continue
            needed = {zh_vis[:zh_vis.find(q)].count("\n") for q in queries if zh_vis.find(q) >= 0}
            for li in sorted(needed):
                sl, tl = zh_lines[li], t_lines[li]
                if sl.strip() and tl.strip():
                    eval_items.append({"cat": cat, "id": item_id, "fkey": fkey, "lang": lang, "li": li, "sl": sl, "tl": tl})

    pairs = [(it["sl"], it["tl"]) for it in eval_items]
    t0 = time.perf_counter()
    raw_edges = []
    for i in range(0, len(pairs), args.batch_size):
        raw_edges.extend(ba.neural_align_batch(pairs[i:i + args.batch_size], tok, model, device, layer_list, threshold=args.threshold, top_k=args.top_k))
    dt = time.perf_counter() - t0
    edges = [ba.combine_hybrid([], e, it["sl"], it["tl"], args.hub, it["lang"], [], []) for e, it in zip(raw_edges, eval_items)]
    idx_lookup = {(it["cat"], it["id"], it["fkey"], it["lang"], it["li"]): i for i, it in enumerate(eval_items)}

    hits = 0
    total = 0
    for cat, item_id, fkey, queries in DEFAULT_EVAL_QUERIES:
        zh_vis = texts_map[(cat, item_id, fkey, args.hub)]
        for q in queries:
            pos = zh_vis.find(q)
            if pos < 0:
                continue
            li = zh_vis[:pos].count("\n")
            for lang in langs:
                idx = idx_lookup.get((cat, item_id, fkey, lang, li))
                if idx is None:
                    continue
                total += 1
                sl, tl = eval_items[idx]["sl"], eval_items[idx]["tl"]
                q0 = sl.find(q)
                if q0 < 0:
                    continue
                q1 = q0 + len(q)
                sp = _merge_spans([(t0, t1) for s0, s1, t0, t1 in edges[idx] if s1 > q0 and s0 < q1], tl, lang)
                if sp:
                    hits += 1

    avg_edges = sum(len(e) for e in edges) / max(len(edges), 1)
    print(
        json.dumps(
            {
                "model": args.model,
                "layers": layer_list,
                "threshold": args.threshold,
                "top_k": args.top_k,
                "eval_pairs": len(pairs),
                "eval_sec": round(dt, 2),
                "avg_edges": round(avg_edges, 1),
                "recall": f"{hits}/{total} ({hits / max(total, 1) * 100:.1f}%)",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inteyvat-Wiki-data multilingual alignment training CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("label", help="Generate verbatim-verified silver labels with an OpenAI-compatible LLM")
    pl.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    pl.add_argument("--hub", default="zh_hans")
    pl.add_argument("--langs", default="all", help="Comma-separated locales or 'all'")
    pl.add_argument("--categories", default="book,artifact,weapon,readable")
    pl.add_argument("--per-lang", type=int, default=200)
    pl.add_argument("--long-names-only", action="store_true")
    pl.add_argument("--lists-only", action="store_true", help="Filter to sentences containing enumeration commas '、' or name dots '·'")
    pl.add_argument("--exclude-silver", default="", help="Comma-separated JSONL files whose (lang, src, tgt) pairs should be skipped")
    pl.add_argument("--workers", type=int, default=4)
    pl.add_argument("--seed", type=int, default=2029)
    pl.add_argument("--timeout", type=int, default=180)
    pl.add_argument("--llm-url", default="http://localhost:12434/v1/chat/completions")
    pl.add_argument("--llm-model", default="qwen4-35b-a3b-ud-q4_k_xl")
    pl.add_argument("--out", default=str(REPO_ROOT / ".cache" / "alignments" / "silver.jsonl"))
    pl.set_defaults(func=cmd_label)

    pt = sub.add_parser("train", help="Supervised fine-tune backbone on JSONL silver labels")
    pt.add_argument("--silver", required=True, help="Comma-separated JSONL silver dataset paths")
    pt.add_argument("--base-model", default="xlm-roberta-large")
    pt.add_argument("--layers", default="12,13,14,15,16")
    pt.add_argument("--epochs", type=int, default=3)
    pt.add_argument("--batch-size", type=int, default=8)
    pt.add_argument("--lr", type=float, default=1e-5)
    pt.add_argument("--seed", type=int, default=1200)
    pt.add_argument("--out", default=str(DEFAULT_OUTPUT_MODEL))
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser("eval", help="Evaluate checkpoint on the held-out lore benchmark")
    pe.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    pe.add_argument("--hub", default="zh_hans")
    pe.add_argument("--langs", default="en,ja,ru,ko,de,fr")
    pe.add_argument("--model", default=str(DEFAULT_OUTPUT_MODEL))
    pe.add_argument("--layers", default="12,13,14,15,16")
    pe.add_argument("--threshold", type=float, default=0.015)
    pe.add_argument("--top-k", type=int, default=1)
    pe.add_argument("--batch-size", type=int, default=16)
    pe.set_defaults(func=cmd_eval)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
