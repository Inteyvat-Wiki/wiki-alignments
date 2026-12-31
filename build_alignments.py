#!/usr/bin/env python3
"""Offline multilingual alignment builder for Inteyvat-Wiki.

Uses batched awesome-align-with-co neural word alignment with word-boundary snapping
(Latin/Cyrillic/Vietnamese/Korean words, Japanese katakana runs, and Thai combining marks).

Dynamic placeholders ({NICKNAME}, {REALNAME[ID(1|2)...]}) are normalized to atomic
{#0}/{#1}/{#2} template slots (matching server/search/names.ts) so the server can
shift offsets cleanly per user settings without splitting placeholders. Fields with
{M#}/{F#}/{MATEAVATAR#}/{PLAYERAVATAR#} store separate aether/lumine variants.

Outputs UTF-16 visible-text offset edges relative to the hub locale (default: zh_hans):
  <data-root>/alignments/<category>/<id>.json[.gz]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

ALL_LOCALES = [
    "de", "en", "es", "fr", "id", "it", "ja", "ko",
    "pt", "ru", "th", "tr", "vi", "zh_hans", "zh_hant",
]
ALL_CATEGORIES = [
    "character", "weapon", "artifact", "material", "book", "readable",
    "living_being", "geography", "chapter_group", "task", "npc",
    "quest_item", "serenitea", "tcg", "miliastra", "misc", "outfit",
]

TRAVELLER_BRANCH_RE = re.compile(
    r"\{(?:M#|F#|MATEAVATAR#SEXPRO|PLAYERAVATAR#SEXPRO)",
    re.IGNORECASE,
)
REALNAME_RE = re.compile(
    r"\{REALNAME\[ID\((1|2)\)(?:\|(?:HOSTONLY|SHOWHOST|DELAYHANDLE)\((?:true|false)\))*\]\}"
)
SLOT_TOKEN_RE = re.compile(r"\{#([012])\}")
ATOMIC_PLACEHOLDER_RE = re.compile(r"\{(?:#[012]|\d+|param\d+:[A-Za-z0-9]+)\}")
DOLLAR_MARKER_RE = re.compile(r"^\$[A-Z][A-Z0-9_]*(?![A-Za-z0-9_])")
WORD_CHAR_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u0400-\u04FF\u1E00-\u1EFF\uAC00-\uD7AF']")
KATAKANA_CHAR_RE = re.compile(r"[\u30A1-\u30FA\u30FC-\u30FF]")
THAI_COMBINING_RE = re.compile(r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]")
HAS_CONTENT_CHAR_RE = re.compile(
    r"[0-9A-Za-z\u00C0-\u024F\u0400-\u04FF\u0E00-\u0E7F\u1E00-\u1EFF\u3040-\u309F\u30A1-\u30FA\u30FC-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)
SKIP_FIELD_KEYS = {"id", "icon", "url", "image", "images", "element", "weapon", "type", "category", "key", "kind", "path"}
DEFAULT_LOCALES_DIR = Path(__file__).resolve().parent.parent.parent.parent / "Inteyvat-Wiki" / "i18n" / "locales"


def read_json(path: Path) -> Any:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_locale_text_map(lang: str, locales_dir: Path | None = None) -> dict[str, str]:
    base = locales_dir or DEFAULT_LOCALES_DIR
    data = read_json(base / f"{lang}.json")
    if isinstance(data, dict) and isinstance(data.get("text"), dict):
        return {str(k): str(v) for k, v in data["text"].items()}
    return {}


def strip_dollar_markers(text: str) -> str:
    if "$" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "$":
            out.append(text[i])
            i += 1
            continue
        m = DOLLAR_MARKER_RE.match(text[i:])
        if not m:
            out.append(text[i])
            i += 1
            continue
        marker = m.group(0)
        i += len(marker)
        if marker != "$END":
            continue
        while i < n and text[i] == "[":
            depth = 0
            while i < n:
                if text[i] == "[":
                    depth += 1
                elif text[i] == "]":
                    depth -= 1
                    i += 1
                    if depth == 0:
                        break
                    continue
                i += 1
    return "".join(out)


def to_visible_text(
    text: str,
    traveller: str = "aether",
    i18n_text: dict[str, str] | None = None,
) -> str:
    """Convert raw exported field text into visible template text matching server/utils/text.ts + visible_text."""
    if not text:
        return ""
    s = strip_dollar_markers(text)
    if s.startswith("#"):
        s = s[1:]
    s = s.replace("\\n", "\n")
    s = re.sub(r"\r\n?", "\n", s)
    s = re.sub(
        r"\{LAYOUT_MOBILE#[^{}]*\}\{LAYOUT_PC#([^{}]*)\}\{LAYOUT_PS#[^{}]*\}",
        r"\1",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\{LAYOUT_(?:MOBILE|PC|PS)#([^{}]*)\}", r"\1", s, flags=re.IGNORECASE)
    s = s.replace("{NON_BREAK_SPACE}", " ")
    s = re.sub(r"\{SPRITE_PRESET.*?\}", "", s, flags=re.IGNORECASE)
    s = s.replace("{TIMEZONE}", "")
    s = re.sub(r"\{RUBY#\[[DS]\][^{}]+\}", "", s)
    s = re.sub(r"\{LINK#[^}]+\}", "", s)
    s = s.replace("{/LINK}", "")

    # Traveller branch resolution (matches server/utils/text.ts)
    tr = i18n_text or {}
    s = re.sub(r"\{M#([^{}]*)\}", lambda m: m.group(1) if traveller == "aether" else "", s)
    s = re.sub(r"\{F#([^{}]*)\}", lambda m: m.group(1) if traveller == "lumine" else "", s)
    s = s.replace(
        "{MATEAVATAR#SEXPRO[INFO_MALE_PRONOUN_BOYD|INFO_FEMALE_PRONOUN_GIRLD]}",
        tr.get("prince", "") if traveller == "lumine" else tr.get("princess", ""),
    )
    s = s.replace(
        "{MATEAVATAR#SEXPRO[INFO_MALE_PRONOUN_BOYFIRST|INFO_FEMALE_PRONOUN_GIRLFIRST]}",
        tr.get("mate_first_male", "") if traveller == "lumine" else tr.get("mate_first_female", ""),
    )
    s = s.replace(
        "{PLAYERAVATAR#SEXPRO[INFO_MALE_PRONOUN_HE|INFO_FEMALE_PRONOUN_SHE]}",
        tr.get("pronoun_she", "") if traveller == "lumine" else tr.get("pronoun_he", ""),
    )

    # Atomic name placeholder slots (matching server/search/names.ts)
    s = s.replace("{NICKNAME}", "{#0}")
    s = REALNAME_RE.sub(lambda m: "{#" + m.group(1) + "}", s)

    # Inline links render as a single placeholder character in visible_text
    s = re.sub(r"\[\[iw:[^\]]+\]\]", " ", s)
    # HTML tags: <br> -> \n, block tags -> \n, others stripped
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"</?(?:p|div|li|center|right)(?:\s[^<>]*)?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^<>]+>", "", s)
    s = html.unescape(s)
    return s


def cp_to_utf16_table(text: str) -> list[int]:
    table = [0] * (len(text) + 1)
    pos = 0
    for i, ch in enumerate(text):
        pos += 2 if ord(ch) > 0xFFFF else 1
        table[i + 1] = pos
    return table


def find_slot_occurrences_utf16(text: str, u16_table: list[int]) -> list[list[int]]:
    return [[u16_table[m.start()], int(m.group(1))] for m in SLOT_TOKEN_RE.finditer(text)]


def find_slot_spans(text: str) -> dict[str, list[tuple[int, int]]]:
    by_token: dict[str, list[tuple[int, int]]] = {}
    for m in ATOMIC_PLACEHOLDER_RE.finditer(text):
        by_token.setdefault(m.group(0), []).append(m.span())
    return by_token


def find_slot_anchors(
    src_text: str,
    tgt_text: str,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    src_map = find_slot_spans(src_text)
    tgt_map = find_slot_spans(tgt_text)
    blocked_src = [sp for spans in src_map.values() for sp in spans]
    blocked_tgt = [sp for spans in tgt_map.values() for sp in spans]
    anchors: list[tuple[int, int, int, int]] = []
    for tok, s_spans in src_map.items():
        t_spans = tgt_map.get(tok, [])
        if len(s_spans) == len(t_spans) and len(s_spans) > 0:
            for (s0, s1), (t0, t1) in zip(s_spans, t_spans):
                anchors.append((s0, s1, t0, t1))
    return anchors, blocked_src, blocked_tgt


def _overlaps_any(span: tuple[int, int], blocked: list[tuple[int, int]]) -> bool:
    a, b = span
    return any(a < ub and b > ua for ua, ub in blocked)


def snap_span_to_word(start: int, end: int, text: str, lang: str) -> tuple[int, int]:
    s = max(0, min(len(text), start))
    e = max(0, min(len(text), end))
    if e <= s:
        return s, e
    if WORD_CHAR_RE.search(text[s:e]):
        if WORD_CHAR_RE.match(text[s]):
            while s > 0 and WORD_CHAR_RE.match(text[s - 1]):
                s -= 1
        if WORD_CHAR_RE.match(text[e - 1]):
            while e < len(text) and WORD_CHAR_RE.match(text[e]):
                e += 1
    if lang == "ja" and KATAKANA_CHAR_RE.search(text[s:e]):
        if KATAKANA_CHAR_RE.match(text[s]):
            while s > 0 and KATAKANA_CHAR_RE.match(text[s - 1]):
                s -= 1
        if KATAKANA_CHAR_RE.match(text[e - 1]):
            while e < len(text) and KATAKANA_CHAR_RE.match(text[e]):
                e += 1
    if lang == "th":
        while s > 0 and THAI_COMBINING_RE.match(text[s]):
            s -= 1
        while e < len(text) and THAI_COMBINING_RE.match(text[e]):
            e += 1
    return s, e


def combine_hybrid(
    anchors: list[tuple[int, int, int, int]],
    neural_edges: list[tuple[int, int, int, int]],
    src_text: str,
    tgt_text: str,
    src_lang: str,
    tgt_lang: str,
    blocked_src: list[tuple[int, int]],
    blocked_tgt: list[tuple[int, int]],
) -> list[tuple[int, int, int, int]]:
    result = list(anchors)
    seen = set(anchors)
    anchor_src = [(a0, a1) for a0, a1, _, _ in anchors] + blocked_src
    anchor_tgt = [(t0, t1) for _, _, t0, t1 in anchors] + blocked_tgt
    for s0, s1, t0, t1 in neural_edges:
        if _overlaps_any((s0, s1), anchor_src) or _overlaps_any((t0, t1), anchor_tgt):
            continue
        ns0, ns1 = snap_span_to_word(s0, s1, src_text, src_lang)
        nt0, nt1 = snap_span_to_word(t0, t1, tgt_text, tgt_lang)
        if ns1 <= ns0 or nt1 <= nt0:
            continue
        if not HAS_CONTENT_CHAR_RE.search(src_text[ns0:ns1]) or not HAS_CONTENT_CHAR_RE.search(tgt_text[nt0:nt1]):
            continue
        # Ensure snapping didn't expand onto an anchor or placeholder slot
        if _overlaps_any((ns0, ns1), anchor_src) or _overlaps_any((nt0, nt1), anchor_tgt):
            continue
        edge = (ns0, ns1, nt0, nt1)
        if edge not in seen:
            seen.add(edge)
            result.append(edge)
    result.sort()
    return result


def load_neural_aligner(model_id: str = "aneuraz/awesome-align-with-co", layers: list[int] | int = 8):
    import torch
    from transformers import AutoModel, AutoTokenizer

    layer_list = [layers] if isinstance(layers, int) else list(layers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        free_b, total_b = torch.cuda.mem_get_info()
        print(f"CUDA free memory: {free_b / 1024**2:.0f} MiB / {total_b / 1024**2:.0f} MiB", flush=True)
        if free_b < 1500 * 1024**2:
            print("Less than 1.5 GiB free VRAM; falling back to CPU.", flush=True)
            device = "cpu"
    print(f"Loading {model_id} (layers={layer_list}) on {device}...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    model.to(device).eval()
    print(f"Loaded {model_id} in {time.perf_counter() - t0:.1f}s", flush=True)
    return tok, model, device, layer_list


ENUM_LIST_RE = re.compile(r"[\u4e00-\u9fff]{2,10}(?:、[\u4e00-\u9fff]{2,10}){1,}")
LIST_PUNCT_GAP_RE = re.compile(r"^[\s,.;:!?()\[\]{}\"'，。；：！？、·—\-«»“”‘’]+$")
LIST_CONJ_STOP = {"and", "or", "et", "und", "y", "e", "и", "ve", "dan", "và", "และ"}


def _decode_uot_scores(dot: Any, tau: float = 2.0, temp: float = 1.5, iters: int = 12) -> Any:
    """Unbalanced Optimal Transport (KL-relaxed Sinkhorn-Knopp) score matrix.

    Relaxes mass conservation so unequal-length translations can leave unmatched words
    null-aligned while discouraging many source tokens from collapsing onto one target token.
    """
    import torch

    n, m = dot.shape
    M = dot / max(temp, 1e-6)
    r = tau / (tau + 1.0)
    log_a = torch.zeros(n, dtype=dot.dtype, device=dot.device)
    log_b = torch.full((m,), float(torch.log(torch.tensor(float(n) / max(m, 1)))), dtype=dot.dtype, device=dot.device)
    log_K = M - M.max()
    u = torch.zeros(n, dtype=dot.dtype, device=dot.device)
    v = torch.zeros(m, dtype=dot.dtype, device=dot.device)
    for _ in range(iters):
        u = r * (log_a - torch.logsumexp(log_K + v.unsqueeze(0), dim=1))
        v = r * (log_b - torch.logsumexp(log_K + u.unsqueeze(1), dim=0))
    P = torch.exp(log_K + u.unsqueeze(1) + v.unsqueeze(0))
    return P / (P.mean() + 1e-8)


def _dedup_list_collisions(
    score: Any,
    s_spans: list[tuple[int, int]],
    t_spans: list[tuple[int, int]],
    sl: str,
    tl: str,
    threshold: float,
    tgt_lang: str,
) -> list[tuple[int, int, int, int]]:
    """Top-1 decode with local collision relief for '、'-separated enumeration lists."""
    import torch

    n, m = score.shape
    top_vals, top_idxs = torch.topk(score, k=1, dim=1)
    chosen = [
        int(top_idxs[i, 0].item()) if float(top_vals[i, 0].item()) > threshold else -1
        for i in range(n)
    ]

    def word_key(j: int) -> tuple[int, int]:
        return snap_span_to_word(t_spans[j][0], t_spans[j][1], tl, tgt_lang)

    for lm in ENUM_LIST_RE.finditer(sl):
        items = lm.group(0).split("、")
        pos = lm.start()
        item_toks: list[list[int]] = []
        for it in items:
            s0, s1 = pos, pos + len(it)
            pos = s1 + 1
            item_toks.append([i for i, (a, b) in enumerate(s_spans) if b > s0 and a < s1])

        all_j = [chosen[i] for ts in item_toks for i in ts if chosen[i] >= 0]
        if len(all_j) < 2:
            continue
        j_lo, j_hi = min(all_j), max(all_j)
        for k in range(len(item_toks) - 1):
            t_cur, t_nxt = item_toks[k], item_toks[k + 1]
            if not t_cur or not t_nxt:
                continue
            w_cur = {word_key(chosen[i]) for i in t_cur if chosen[i] >= 0}
            w_nxt = {word_key(chosen[i]) for i in t_nxt if chosen[i] >= 0}
            if w_cur and w_nxt and w_cur == w_nxt:
                used = {word_key(chosen[i]) for ts in item_toks for i in ts if chosen[i] >= 0}
                prev_max = max((chosen[i] for i in t_cur if chosen[i] >= 0), default=j_lo)
                nxt_min = (
                    min((chosen[i] for i in item_toks[k + 2] if chosen[i] >= 0), default=j_hi + 1)
                    if k + 2 < len(item_toks)
                    else j_hi + 1
                )
                cands: list[int] = []
                for j in range(max(0, prev_max), min(m, nxt_min + 1)):
                    txt = tl[t_spans[j][0]:t_spans[j][1]].strip()
                    if not txt or LIST_PUNCT_GAP_RE.match(txt) or txt.lower() in LIST_CONJ_STOP:
                        continue
                    if word_key(j) not in used:
                        cands.append(j)
                if cands:
                    best_j = max(cands, key=lambda j: float(score[t_nxt, j].mean().item()))
                    for i in t_nxt:
                        if float(score[i, best_j].item()) > threshold * 0.25:
                            chosen[i] = best_j

    return [
        (s_spans[i][0], s_spans[i][1], t_spans[chosen[i]][0], t_spans[chosen[i]][1])
        for i in range(n)
        if chosen[i] >= 0
    ]


def fill_same_target_gaps(
    edges: list[tuple[int, int, int, int]],
    sl: str,
    max_gap: int = 2,
) -> list[tuple[int, int, int, int]]:
    """Bridge 1-2 char non-punctuation gaps when both sides map to the exact same target span."""
    if not edges:
        return edges
    by_src: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for s0, s1, t0, t1 in edges:
        by_src.setdefault((s0, s1), set()).add((t0, t1))
    ss = sorted(by_src.keys())
    added: list[tuple[int, int, int, int]] = []
    for k in range(len(ss) - 1):
        a0, a1 = ss[k]
        b0, b1 = ss[k + 1]
        if 0 < b0 - a1 <= max_gap and not LIST_PUNCT_GAP_RE.search(sl[a1:b0]):
            common = by_src[(a0, a1)] & by_src[(b0, b1)]
            for t0, t1 in common:
                added.append((a1, b0, t0, t1))
    return edges + added if added else edges


def _encode_sentence_embeddings(texts: list[str], tok: Any, model: Any, device: str, layer_list: list[int]) -> Any:
    """L2-normalized mean-pooled embeddings for sentence-level DP alignment."""
    import torch
    import torch.nn.functional as F

    if not texts:
        return torch.empty((0, 1))
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
    attn = enc["attention_mask"].unsqueeze(-1).float().to(device)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
        # Prefer pooler_output when available (LaBSE was pretrained for cosine similarity on pooler_output)
        if getattr(out, "pooler_output", None) is not None:
            emb = out.pooler_output.float()
        else:
            hs = out.hidden_states
            seq = hs[layer_list[0]].float() if len(layer_list) == 1 else torch.stack([hs[l] for l in layer_list], dim=0).mean(dim=0).float()
            emb = (seq * attn).sum(dim=1) / attn.sum(dim=1).clamp_min(1e-6)
    return F.normalize(emb, dim=-1).cpu()


PUNCT_ONLY_RE = re.compile(r"^[\s.,;:!?…·・—\-–\"'“”‘’«»「」『』《》【】\[\]()（）]+$")


def load_sentence_splitter(model_name: str, device: str) -> Any | None:
    """Load optional wtpsplit SaT neural sentence splitter (returns None if unavailable)."""
    try:
        from wtpsplit import SaT
    except ImportError:
        print("wtpsplit not installed; falling back to regex sentence splitting.", flush=True)
        return None
    t0 = time.perf_counter()
    sat = SaT(model_name)
    if device == "cuda":
        sat.half().to("cuda")
    print(f"Loaded sentence splitter {model_name} on {device} in {time.perf_counter() - t0:.1f}s", flush=True)
    return sat


def sat_split_with_offsets(text: str, sat_model: Any, merge_punct: bool = True) -> list[tuple[int, str]]:
    """Split text using SaT preserving code-point offsets, merging lone punctuation fragments."""
    raw_parts = sat_model.split(text)
    spans: list[tuple[int, str]] = []
    cursor = 0
    for part in raw_parts:
        if not part:
            continue
        pos = text.find(part, cursor)
        if pos < 0:
            stripped = part.strip()
            if not stripped:
                continue
            pos = text.find(stripped, cursor)
            if pos < 0:
                continue
            part = stripped
        if part.strip():
            spans.append((pos, part))
        cursor = pos + len(part)

    if not merge_punct or len(spans) <= 1:
        return spans

    merged: list[tuple[int, str]] = []
    pending_prefix: int | None = None
    for pos, part in spans:
        if PUNCT_ONLY_RE.match(part):
            if merged:
                p0, _ = merged[-1]
                merged[-1] = (p0, text[p0:pos + len(part)])
            else:
                pending_prefix = pos if pending_prefix is None else pending_prefix
        else:
            start = pending_prefix if pending_prefix is not None else pos
            pending_prefix = None
            merged.append((start, text[start:pos + len(part)]))
    if pending_prefix is not None and merged:
        p0, _ = merged[-1]
        merged[-1] = (p0, text[p0:len(text)])
    return merged


def neural_sentence_align_dp(
    sl: str,
    tl: str,
    tok: Any,
    model: Any,
    device: str,
    layer_list: list[int],
    sat_model: Any | None = None,
    lam_split: float = 0.15,
    lam_cross: float = 0.30,
    len_gamma: float = 0.25,
    min_src_len: int = 100,
    min_tgt_len: int = 300,
    max_sents: int = 24,
) -> list[tuple[int, str, int, str]]:
    """Unrestricted monotonic DP sentence alignment with orthogonal split/cross penalties.

    Allows any positive integer bead (di, dj) constrained purely by math:
        gain = cos * min(rs/rt, rt/rs)^len_gamma * (di+dj)/2 - (lam_split*|di-dj| + lam_cross*(min(di,dj)-1))
    Uses SaT neural sentence splitting when provided, otherwise falls back to regex.
    """
    if len(sl) <= min_src_len and len(tl) <= min_tgt_len:
        return [(0, sl, 0, tl)]
    if sat_model is not None:
        s_sents = sat_split_with_offsets(sl, sat_model, merge_punct=True)
        t_sents = sat_split_with_offsets(tl, sat_model, merge_punct=True)
    else:
        s_sents = _split_sentences_with_offsets(sl)
        t_sents = _split_sentences_with_offsets(tl)
    n, m = len(s_sents), len(t_sents)
    if n < 2 or m < 2 or n > max_sents or m > max_sents:
        return [(0, sl, 0, tl)]

    s_cands: dict[tuple[int, int], tuple[int, str]] = {}
    for i in range(n):
        for j in range(i + 1, n + 1):
            a0 = s_sents[i][0]
            b_off, b_txt = s_sents[j - 1]
            s_cands[(i, j)] = (a0, sl[a0:b_off + len(b_txt)])
    t_cands: dict[tuple[int, int], tuple[int, str]] = {}
    for i in range(m):
        for j in range(i + 1, m + 1):
            a0 = t_sents[i][0]
            b_off, b_txt = t_sents[j - 1]
            t_cands[(i, j)] = (a0, tl[a0:b_off + len(b_txt)])

    s_keys = list(s_cands.keys())
    t_keys = list(t_cands.keys())
    s_emb = _encode_sentence_embeddings([s_cands[k][1] for k in s_keys], tok, model, device, layer_list)
    t_emb = _encode_sentence_embeddings([t_cands[k][1] for k in t_keys], tok, model, device, layer_list)
    s_idx = {k: idx for idx, k in enumerate(s_keys)}
    t_idx = {k: idx for idx, k in enumerate(t_keys)}
    sim = (s_emb @ t_emb.transpose(0, 1)).tolist()

    s_total_len = max(sum(len(txt) for _, txt in s_sents), 1)
    t_total_len = max(sum(len(txt) for _, txt in t_sents), 1)
    neg_inf = -1e9
    dp = [[neg_inf] * (m + 1) for _ in range(n + 1)]
    back: dict[tuple[int, int], tuple[int, int]] = {}
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            for pi in range(i):
                di = i - pi
                s_row = sim[s_idx[(pi, i)]]
                rs = max(len(s_cands[(pi, i)][1]), 1) / s_total_len
                for pj in range(j):
                    prev = dp[pi][pj]
                    if prev <= neg_inf / 2:
                        continue
                    dj = j - pj
                    rt = max(len(t_cands[(pj, j)][1]), 1) / t_total_len
                    len_factor = (min(rs / rt, rt / rs) ** len_gamma) if len_gamma > 0 else 1.0
                    penalty = lam_split * abs(di - dj) + lam_cross * (min(di, dj) - 1)
                    cand = prev + s_row[t_idx[(pj, j)]] * len_factor * (di + dj) * 0.5 - penalty
                    if cand > dp[i][j]:
                        dp[i][j] = cand
                        back[(i, j)] = (pi, pj)

    beads: list[tuple[int, str, int, str]] = []
    ci, cj = n, m
    while (ci, cj) != (0, 0):
        pi, pj = back[(ci, cj)]
        so, ss = s_cands[(pi, ci)]
        to, ts = t_cands[(pj, cj)]
        beads.append((so, ss, to, ts))
        ci, cj = pi, pj
    beads.reverse()
    return beads


def load_null_head(model_id: str, hidden_size: int, device: str) -> Any | None:
    """Load optional learned <NULL> gate head (null_head.pt) alongside a checkpoint.

    Supports both:
      - mode="detached_bce" (v6/v6b Margin + Detached BCE alignability classifier: s_head / t_head)
      - legacy raw-dot NullGateHead (s_null / t_null)
    """
    head_path = Path(model_id) / "null_head.pt"
    if not head_path.exists():
        return None
    import torch
    import torch.nn as nn

    raw = torch.load(head_path, map_location=device)
    if isinstance(raw, dict) and raw.get("mode") == "detached_bce":
        class _DetachedNullHead(nn.Module):
            def __init__(self, hidden: int):
                super().__init__()
                self.mode = "detached_bce"
                self.s_head = nn.Linear(hidden, 1)
                self.t_head = nn.Linear(hidden, 1)

        head = _DetachedNullHead(hidden_size).to(device).eval()
        head.load_state_dict(raw["state_dict"])
        print(f"Loaded detached BCE <NULL> gate head from {head_path}", flush=True)
        return head

    class _NullGateHead(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.mode = "legacy_dot"
            self.s_null = nn.Linear(hidden, 1)
            self.t_null = nn.Linear(hidden, 1)

    head = _NullGateHead(hidden_size).to(device).eval()
    state = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    head.load_state_dict(state)
    print(f"Loaded explicit <NULL> gate head from {head_path}", flush=True)
    return head


def symmetrize_gdfa(
    e2f: set[tuple[int, int]],
    f2e: set[tuple[int, int]],
    final_mode: str = "and",
) -> list[tuple[int, int]]:
    """Standard Koehn et al. (2005) grow-diag-final(-and) alignment symmetrization.

    Starts from the bidirectional intersection (high precision), expands diagonally to
    neighboring union points where at least one endpoint is unaligned (recovers multi-word
    proper names cleanly without over-widening), then optionally adds final unaligned pairs.
    """
    alignment: set[tuple[int, int]] = set(e2f & f2e)
    union: set[tuple[int, int]] = set(e2f | f2e)
    aligned_s: set[int] = {i for i, _ in alignment}
    aligned_t: set[int] = {j for _, j in alignment}

    neighbors = ((-1, 0), (0, -1), (1, 0), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    changed = True
    while changed:
        changed = False
        for i, j in sorted(union - alignment):
            if i in aligned_s and j in aligned_t:
                continue
            if any((i + di, j + dj) in alignment for di, dj in neighbors):
                alignment.add((i, j))
                aligned_s.add(i)
                aligned_t.add(j)
                changed = True

    if final_mode == "and":
        for i, j in sorted(union - alignment):
            if i not in aligned_s and j not in aligned_t:
                alignment.add((i, j))
                aligned_s.add(i)
                aligned_t.add(j)
    elif final_mode == "or":
        for i, j in sorted(union - alignment):
            if i not in aligned_s or j not in aligned_t:
                alignment.add((i, j))
                aligned_s.add(i)
                aligned_t.add(j)

    return sorted(alignment)


def neural_align_batch(
    pairs: list[tuple[str, str]],
    tok: Any,
    model: Any,
    device: str,
    layers: list[int] | int,
    threshold: float = 0.005,
    top_k: int = 0,
    decode_mode: str = "softmax",
    uot_tau: float = 2.0,
    uot_temp: float = 1.5,
    uot_iters: int = 12,
    tgt_langs: list[str] | None = None,
    null_head: Any | None = None,
    null_bias: float = 0.0,
    null_bidir: bool = False,
    null_prob: float = 0.75,
    null_scale: float = 12.0,
    expand_ratio: float = 0.0,
) -> list[list[tuple[int, int, int, int]]]:
    import torch
    import torch.nn.functional as F

    layer_list = [layers] if isinstance(layers, int) else list(layers)
    enc_src = tok(
        [p[0] for p in pairs],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
    )
    enc_tgt = tok(
        [p[1] for p in pairs],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
    )

    src_offsets = enc_src.pop("offset_mapping").tolist()
    tgt_offsets = enc_tgt.pop("offset_mapping").tolist()
    enc_src = {k: v.to(device) for k, v in enc_src.items()}
    enc_tgt = {k: v.to(device) for k, v in enc_tgt.items()}

    with torch.no_grad():
        hs_src = model(**enc_src, output_hidden_states=True).hidden_states
        hs_tgt = model(**enc_tgt, output_hidden_states=True).hidden_states
        if len(layer_list) == 1:
            out_src = hs_src[layer_list[0]]
            out_tgt = hs_tgt[layer_list[0]]
        else:
            out_src = torch.stack([hs_src[l] for l in layer_list], dim=0).mean(dim=0)
            out_tgt = torch.stack([hs_tgt[l] for l in layer_list], dim=0).mean(dim=0)

    all_edges: list[list[tuple[int, int, int, int]]] = []
    for b in range(len(pairs)):
        s_off = src_offsets[b]
        t_off = tgt_offsets[b]
        s_valid = [i for i, (a, c) in enumerate(s_off) if c > a]
        t_valid = [j for j, (a, c) in enumerate(t_off) if c > a]
        if not s_valid or not t_valid:
            all_edges.append([])
            continue
        vs = out_src[b, s_valid, :].float()
        vt = out_tgt[b, t_valid, :].float()
        use_detached = null_head is not None and getattr(null_head, "mode", "") == "detached_bce"
        if use_detached:
            vs = F.normalize(vs, dim=-1)
            vt = F.normalize(vt, dim=-1)
            dot = null_scale * torch.matmul(vs, vt.transpose(0, 1))
        else:
            dot = torch.matmul(vs, vt.transpose(0, 1))
        if decode_mode in ("uot", "gdfa", "grow_diag"):
            prod = _decode_uot_scores(dot, tau=uot_tau, temp=uot_temp, iters=uot_iters)
            keep_s = None
            keep_t = None
            if null_head is not None:
                with torch.no_grad():
                    if use_detached:
                        p_s = torch.sigmoid(null_head.s_head(vs).squeeze(-1))
                        p_t = torch.sigmoid(null_head.t_head(vt).squeeze(-1))
                        keep_s = (p_s >= null_prob).unsqueeze(1)
                        keep_t = (p_t >= null_prob).unsqueeze(0)
                    else:
                        ns = null_head.s_null(vs).squeeze(-1)
                        nt = null_head.t_null(vt).squeeze(-1)
                        keep_s = dot >= (ns.unsqueeze(1) + null_bias)
                        keep_t = dot >= (nt.unsqueeze(0) + null_bias)
                    keep = (keep_s & keep_t) if null_bidir else keep_s
                prod_s = torch.where(keep, prod, torch.zeros_like(prod))
                prod_t = torch.where(keep_t, prod, torch.zeros_like(prod))
            else:
                keep = None
                prod_s = prod
                prod_t = prod
            if decode_mode in ("gdfa", "grow_diag"):
                s_spans = [(s_off[i][0], s_off[i][1]) for i in s_valid]
                t_spans = [(t_off[j][0], t_off[j][1]) for j in t_valid]
                tlang = tgt_langs[b] if tgt_langs and b < len(tgt_langs) else "en"
                # Forward e2f (with list collision relief on '、' enumerations)
                e2f_edges = _dedup_list_collisions(prod_s, s_spans, t_spans, pairs[b][0], pairs[b][1], threshold, tlang)
                s_to_pos = {sp: idx_s for idx_s, sp in enumerate(s_spans)}
                t_to_pos = {sp: idx_t for idx_t, sp in enumerate(t_spans)}
                e2f_set = {(s_to_pos[(a, c)], t_to_pos[(x, y)]) for a, c, x, y in e2f_edges}
                # Reverse f2e (each target token picks its strongest source token above threshold)
                f2e_set: set[tuple[int, int]] = set()
                col_vals, col_idxs = torch.topk(prod_t, k=1, dim=0)
                for jj in range(prod_t.shape[1]):
                    if float(col_vals[0, jj].item()) > threshold:
                        f2e_set.add((int(col_idxs[0, jj].item()), jj))
                final_mode = "and" if decode_mode == "gdfa" else "none"
                sym_pairs = symmetrize_gdfa(e2f_set, f2e_set, final_mode=final_mode)
                all_edges.append([
                    (s_spans[ii][0], s_spans[ii][1], t_spans[jj][0], t_spans[jj][1])
                    for ii, jj in sym_pairs
                ])
                continue
            prod = prod_s
            if top_k == 1:
                s_spans = [(s_off[i][0], s_off[i][1]) for i in s_valid]
                t_spans = [(t_off[j][0], t_off[j][1]) for j in t_valid]
                tlang = tgt_langs[b] if tgt_langs and b < len(tgt_langs) else "en"
                edges = _dedup_list_collisions(prod, s_spans, t_spans, pairs[b][0], pairs[b][1], threshold, tlang)
                if expand_ratio > 0 and edges:
                    s_to_pos = {sp: idx_s for idx_s, sp in enumerate(s_spans)}
                    t_to_pos = {sp: idx_t for idx_t, sp in enumerate(t_spans)}
                    extra: list[tuple[int, int, int, int]] = []
                    m_len = dot.shape[1]
                    for s0, s1, t0, t1 in edges:
                        ii = s_to_pos.get((s0, s1))
                        jj = t_to_pos.get((t0, t1))
                        if ii is None or jj is None:
                            continue
                        best = float(prod[ii, jj].item())
                        if best <= 0:
                            continue
                        for nj in (jj - 1, jj + 1):
                            if 0 <= nj < m_len and (keep is None or bool(keep[ii, nj].item())) and float(prod[ii, nj].item()) >= expand_ratio * best:
                                extra.append((s0, s1, t_spans[nj][0], t_spans[nj][1]))
                    if extra:
                        edges = list(dict.fromkeys(edges + extra))
                all_edges.append(edges)
                continue
        else:
            prod = torch.softmax(dot, dim=-1) * torch.softmax(dot, dim=0)
        edges: list[tuple[int, int, int, int]] = []
        if top_k > 0:
            k = min(top_k, prod.shape[1])
            vals, idxs = torch.topk(prod, k=k, dim=1)
            for ii in range(vals.shape[0]):
                for rank in range(k):
                    if float(vals[ii, rank].item()) > threshold:
                        jj = int(idxs[ii, rank].item())
                        s0, s1 = s_off[s_valid[ii]]
                        t0, t1 = t_off[t_valid[jj]]
                        edges.append((s0, s1, t0, t1))
        else:
            for ii, jj in (prod > threshold).nonzero(as_tuple=False).tolist():
                s0, s1 = s_off[s_valid[ii]]
                t0, t1 = t_off[t_valid[jj]]
                edges.append((s0, s1, t0, t1))
        all_edges.append(edges)
    return all_edges


def collect_parallel_fields(
    hub_val: Any,
    tgt_val: Any,
    path: list[str],
    hub_i18n: dict[str, str],
    tgt_i18n: dict[str, str],
    out: list[tuple[str, str | None, str, str]],
) -> None:
    if isinstance(hub_val, str) and isinstance(tgt_val, str):
        if len(hub_val) < 2 or len(tgt_val) < 2:
            return
        has_branch = bool(TRAVELLER_BRANCH_RE.search(hub_val) or TRAVELLER_BRANCH_RE.search(tgt_val))
        variants: list[str | None] = ["aether", "lumine"] if has_branch else [None]
        for variant in variants:
            tr = variant or "aether"
            hv = to_visible_text(hub_val, tr, hub_i18n)
            tv = to_visible_text(tgt_val, tr, tgt_i18n)
            if not hv.strip() or not tv.strip() or hv.strip() == tv.strip():
                continue
            out.append((".".join(path), variant, hv, tv))
    elif isinstance(hub_val, list) and isinstance(tgt_val, list):
        for i in range(min(len(hub_val), len(tgt_val))):
            collect_parallel_fields(hub_val[i], tgt_val[i], [*path, str(i)], hub_i18n, tgt_i18n, out)
    elif isinstance(hub_val, dict) and isinstance(tgt_val, dict):
        for k, v in hub_val.items():
            if k in SKIP_FIELD_KEYS or k not in tgt_val:
                continue
            collect_parallel_fields(v, tgt_val[k], [*path, k], hub_i18n, tgt_i18n, out)


CJK_SENT_SPLIT_RE = re.compile(r"[。！？!?][”」』》）)]*")
LATIN_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])[\"”»)\]]*\s+")


def _split_sentences_with_offsets(text: str) -> list[tuple[int, str]]:
    """Split text into non-empty sentence spans preserving original code-point offsets."""
    is_cjk = len(re.findall(r"[\u3040-\u30FF\u4E00-\u9FFF]", text)) >= max(1, len(text) // 5)
    splitter = CJK_SENT_SPLIT_RE if is_cjk else LATIN_SENT_SPLIT_RE
    spans: list[tuple[int, str]] = []
    pos = 0
    for m in splitter.finditer(text):
        end = m.end() if is_cjk else m.start()
        seg = text[pos:end]
        if seg.strip():
            spans.append((pos, seg))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        spans.append((pos, text[pos:]))
    return spans


def _snap_boundary(text: str, target: int, min_pos: int, max_pos: int) -> int:
    if target <= min_pos:
        return min_pos
    if target >= max_pos:
        return max_pos
    slot_spans = [m.span() for m in ATOMIC_PLACEHOLDER_RE.finditer(text)]
    window = max(20, (max_pos - min_pos) // 6)
    lo = max(min_pos, target - window)
    hi = min(max_pos, target + window)
    best = target
    best_score = (99, window + 1)
    for i in range(lo, hi):
        ch = text[i]
        if ch in "。！？!?\n":
            prio = 0
            cand = i + 1
        elif ch in "；;，,、：:":
            prio = 1
            cand = i + 1
        elif ch.isspace():
            prio = 2
            cand = i + 1
        else:
            continue
        if cand <= min_pos or cand >= max_pos:
            continue
        if any(s0 < cand < s1 for s0, s1 in slot_spans):
            continue
        dist = abs(cand - target)
        score = (prio, dist)
        if score < best_score:
            best_score = score
            best = cand
    # Guarantee we never cut inside a {#N} placeholder token even on fallback
    for s0, s1 in slot_spans:
        if s0 < best < s1:
            return s1 if s1 < max_pos else max(min_pos, s0)
    return best


def chunk_long_pair(
    s_base: int,
    sl: str,
    t_base: int,
    tl: str,
    max_src: int = 420,
    max_tgt: int = 1400,
    _depth: int = 0,
) -> list[tuple[int, str, int, str]]:
    """Ensure oversized parallel paragraphs are split cleanly instead of dropped."""
    if not sl.strip() or not tl.strip():
        return []
    if len(sl) <= max_src and len(tl) <= max_tgt:
        return [(s_base, sl, t_base, tl)]
    if _depth < 2:
        s_sents = _split_sentences_with_offsets(sl)
        t_sents = _split_sentences_with_offsets(tl)
        if len(s_sents) == len(t_sents) and len(s_sents) > 1:
            out: list[tuple[int, str, int, str]] = []
            for (so, ss), (to, ts) in zip(s_sents, t_sents):
                out.extend(chunk_long_pair(s_base + so, ss, t_base + to, ts, max_src, max_tgt, _depth + 1))
            return out
    k = max(2, math.ceil(len(sl) / 300), math.ceil(len(tl) / 1000))
    s_cuts = [0]
    t_cuts = [0]
    for i in range(1, k):
        s_target = round(len(sl) * i / k)
        t_target = round(len(tl) * i / k)
        s_cuts.append(_snap_boundary(sl, s_target, s_cuts[-1] + 1, len(sl)))
        t_cuts.append(_snap_boundary(tl, t_target, t_cuts[-1] + 1, len(tl)))
    s_cuts.append(len(sl))
    t_cuts.append(len(tl))
    out = []
    for i in range(k):
        ss = sl[s_cuts[i]:s_cuts[i + 1]]
        ts = tl[t_cuts[i]:t_cuts[i + 1]]
        if ss.strip() and ts.strip():
            out.append((s_base + s_cuts[i], ss, t_base + t_cuts[i], ts))
    return out


def _lines_with_offsets(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    pos = 0
    for line in text.split("\n"):
        out.append((pos, line))
        pos += len(line) + 1
    return out


def split_into_segments(src: str, tgt: str) -> list[tuple[int, str, int, str]]:
    """Split parallel multiline strings into aligned chunks with original code-point base offsets."""
    if "\n" not in src and "\n" not in tgt:
        return chunk_long_pair(0, src, 0, tgt)
    src_lines = _lines_with_offsets(src)
    tgt_lines = _lines_with_offsets(tgt)
    if len(src_lines) == len(tgt_lines) and len(src_lines) > 1:
        segs: list[tuple[int, str, int, str]] = []
        for (s_off, sl), (t_off, tl) in zip(src_lines, tgt_lines):
            segs.extend(chunk_long_pair(s_off, sl, t_off, tl))
        return segs
    src_nonempty = [(o, l) for o, l in src_lines if l.strip()]
    tgt_nonempty = [(o, l) for o, l in tgt_lines if l.strip()]
    if len(src_nonempty) == len(tgt_nonempty) and len(src_nonempty) > 1:
        segs = []
        for (s_off, sl), (t_off, tl) in zip(src_nonempty, tgt_nonempty):
            segs.extend(chunk_long_pair(s_off, sl, t_off, tl))
        return segs
    return chunk_long_pair(0, src, 0, tgt)


def pair_hash(hub: str, lang: str, src: str, tgt: str) -> str:
    h = hashlib.sha1()
    h.update(f"{hub}\0{lang}\0{src}\0{tgt}".encode("utf-8"))
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build multilingual word-alignment JSON files for Inteyvat-Wiki.")
    p.add_argument("--data-root", default=r"d:\Inteyvat-Wiki\data")
    p.add_argument("--locales-dir", default="", help="Optional path to Inteyvat-Wiki/i18n/locales for traveller pronoun text")
    p.add_argument("--hub", default="zh_hans")
    p.add_argument("--langs", default="en,ja", help="Comma-separated locale codes or 'all'")
    p.add_argument("--categories", default="all", help="Comma-separated categories or 'all'")
    p.add_argument("--items", default="", help="Optional comma-separated category/id filters")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--model", default="aneuraz/awesome-align-with-co", help="HuggingFace model ID or local checkpoint directory")
    p.add_argument("--layers", default="8", help="Single layer index or comma-separated indices to average (e.g. '12,13,14,15,16')")
    p.add_argument("--threshold", type=float, default=0.005)
    p.add_argument("--top-k", type=int, default=0, help="If > 0, keep at most top-K target subwords per source subword")
    p.add_argument("--decode", choices=("softmax", "uot", "gdfa", "grow_diag"), default="softmax", help="Similarity matrix decoding mode")
    p.add_argument("--uot-tau", type=float, default=2.0, help="KL relaxation strength for UOT decoding")
    p.add_argument("--uot-temp", type=float, default=1.5, help="Temperature for UOT decoding")
    p.add_argument("--uot-iters", type=int, default=12, help="Sinkhorn-Knopp iterations for UOT decoding")
    p.add_argument("--null-bias", type=float, default=0.0, help="Additive margin on legacy <NULL> logit when null_head.pt is present")
    p.add_argument("--null-bidir", action="store_true", help="Require both source and target tokens to pass the <NULL> gate")
    p.add_argument("--null-prob", type=float, default=0.75, help="Alignability probability threshold for detached_bce null_head.pt")
    p.add_argument("--null-scale", type=float, default=12.0, help="Cosine logit scale for detached_bce null_head.pt")
    p.add_argument("--expand-ratio", type=float, default=0.0, help="Adjacent target multi-word expansion ratio (e.g. 0.45)")
    p.add_argument("--sentence-splitter", choices=("sat", "regex"), default="sat", help="Sentence splitter for long-paragraph DP")
    p.add_argument("--sat-model", default="sat-3l-sm", help="wtpsplit SaT model name when --sentence-splitter=sat")
    p.add_argument("--sent-model", default="", help="Optional decoupled encoder for sentence-level DP (empty reuses --model)")
    p.add_argument("--gzip", action="store_true", help="Write .json.gz files instead of .json")
    p.add_argument("--cache", default="", help="Optional SHA-1 cache JSON path for incremental builds")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    hub: str = args.hub
    target_langs = (
        [l for l in ALL_LOCALES if l != hub]
        if args.langs == "all"
        else [l.strip() for l in args.langs.split(",") if l.strip() and l.strip() != hub]
    )
    categories = (
        ALL_CATEGORIES
        if args.categories == "all"
        else [c.strip() for c in args.categories.split(",") if c.strip()]
    )

    locales_dir = Path(args.locales_dir) if args.locales_dir else DEFAULT_LOCALES_DIR
    i18n_maps = {lang: load_locale_text_map(lang, locales_dir) for lang in [hub, *target_langs]}

    item_targets: list[tuple[str, str]] = []
    if args.items:
        for entry in args.items.split(","):
            entry = entry.strip()
            if "/" not in entry:
                continue
            cat, item_id = entry.split("/", 1)
            item_targets.append((cat.strip(), item_id.strip()))
    else:
        for cat in categories:
            cdir = data_root / hub / cat / "items"
            if not cdir.exists():
                continue
            for fn in sorted(os.listdir(cdir)):
                if fn.endswith(".json"):
                    item_targets.append((cat, fn[:-5]))

    item_targets = list(dict.fromkeys(item_targets))
    print(f"Hub: {hub} | Target langs: {target_langs} | Items: {len(item_targets)}", flush=True)

    cache_path = Path(args.cache) if args.cache else None
    cache: dict[str, list[list[int]]] = {}
    if cache_path and cache_path.exists():
        cache = read_json(cache_path) or {}
        print(f"Loaded cache with {len(cache)} entries from {cache_path}", flush=True)

    pending: list[dict[str, Any]] = []
    # field_store[(cat, id)][fkey][variant_key] -> {"pairs": {lang: []}, "slots": {lang: [[off, id]]}}
    field_store: dict[tuple[str, str], dict[str, dict[str, dict[str, Any]]]] = {}

    for cat, item_id in item_targets:
        hub_doc = read_json(data_root / hub / cat / "items" / f"{item_id}.json")
        if not isinstance(hub_doc, dict):
            continue
        item_fields = field_store.setdefault((cat, item_id), {})
        hub_i18n = i18n_maps.get(hub, {})

        for lang in target_langs:
            tgt_doc = read_json(data_root / lang / cat / "items" / f"{item_id}.json")
            if not isinstance(tgt_doc, dict):
                continue
            tgt_i18n = i18n_maps.get(lang, {})
            fields: list[tuple[str, str | None, str, str]] = []
            collect_parallel_fields(hub_doc, tgt_doc, [], hub_i18n, tgt_i18n, fields)
            for fkey, variant, hv, tv in fields:
                segs = split_into_segments(hv, tv)
                if not segs:
                    continue
                h_u16 = cp_to_utf16_table(hv)
                t_u16 = cp_to_utf16_table(tv)
                h_slots = find_slot_occurrences_utf16(hv, h_u16)
                t_slots = find_slot_occurrences_utf16(tv, t_u16)
                vkey = variant or "base"
                bucket = item_fields.setdefault(fkey, {}).setdefault(vkey, {"pairs": {}, "slots": {}})
                bucket["pairs"][lang] = []
                if h_slots:
                    bucket["slots"][hub] = h_slots
                if t_slots:
                    bucket["slots"][lang] = t_slots
                for s_base, sl, t_base, tl in segs:
                    key = pair_hash(hub, lang, sl, tl)
                    pending.append({
                        "cat": cat,
                        "id": item_id,
                        "fkey": fkey,
                        "vkey": vkey,
                        "lang": lang,
                        "sl": sl,
                        "tl": tl,
                        "s_base": s_base,
                        "t_base": t_base,
                        "h_u16": h_u16,
                        "t_u16": t_u16,
                        "key": key,
                    })

    print(f"Collected {len(pending)} parallel segments across {len(field_store)} items.", flush=True)
    seen_keys = set(cache.keys())
    to_compute: list[dict[str, Any]] = []
    for p in pending:
        if p["key"] not in seen_keys:
            seen_keys.add(p["key"])
            to_compute.append(p)
    print(f"Cache/dedup skipped: {len(pending) - len(to_compute)} | Unique to compute: {len(to_compute)}", flush=True)

    if to_compute:
        layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
        tok, model, device, layer_list = load_neural_aligner(args.model, layers)
        null_head = load_null_head(args.model, model.config.hidden_size, device)
        sat_model = load_sentence_splitter(args.sat_model, device) if args.sentence_splitter == "sat" else None
        bs = max(1, args.batch_size)
        t0 = time.perf_counter()

        # Expand long segments via decoupled sentence encoder + SaT + unrestricted orthogonal-penalty DP
        sub_jobs: list[dict[str, Any]] = []
        parent_acc: dict[str, list[list[int]]] = {}
        dp_split_count = 0
        has_long = any(len(b["sl"]) > 100 or len(b["tl"]) > 300 for b in to_compute)
        sent_tok, sent_model_obj, sent_device, sent_layers = tok, model, device, layer_list
        decoupled_sent = False
        if has_long and args.sent_model and args.sent_model != args.model:
            sent_tok, sent_model_obj, sent_device, sent_layers = load_neural_aligner(args.sent_model, layers)
            decoupled_sent = True
        for b in to_compute:
            beads = (
                neural_sentence_align_dp(b["sl"], b["tl"], sent_tok, sent_model_obj, sent_device, sent_layers, sat_model=sat_model)
                if (len(b["sl"]) > 100 or len(b["tl"]) > 300)
                else [(0, b["sl"], 0, b["tl"])]
            )
            if len(beads) > 1:
                dp_split_count += 1
            parent_acc[b["key"]] = []
            for s_off, s_sub, t_off, t_sub in beads:
                sub_jobs.append({
                    "parent_key": b["key"],
                    "lang": b["lang"],
                    "sl": s_sub,
                    "tl": t_sub,
                    "s_off": s_off,
                    "t_off": t_off,
                })
        if decoupled_sent:
            del sent_model_obj, sent_tok
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
        if dp_split_count:
            print(f"  Neural sentence DP split {dp_split_count} long segments -> {len(sub_jobs)} total word-align beads", flush=True)

        for i in range(0, len(sub_jobs), bs):
            batch = sub_jobs[i:i + bs]
            neural_batch = neural_align_batch(
                [(b["sl"], b["tl"]) for b in batch],
                tok, model, device, layer_list,
                threshold=args.threshold,
                top_k=args.top_k,
                decode_mode=args.decode,
                uot_tau=args.uot_tau,
                uot_temp=args.uot_temp,
                uot_iters=args.uot_iters,
                tgt_langs=[b["lang"] for b in batch],
                null_head=null_head,
                null_bias=args.null_bias,
                null_bidir=args.null_bidir,
                null_prob=args.null_prob,
                null_scale=args.null_scale,
                expand_ratio=args.expand_ratio,
            )
            for b, neu_edges in zip(batch, neural_batch):
                slot_anc, blocked_s, blocked_t = find_slot_anchors(b["sl"], b["tl"])
                combined = combine_hybrid(slot_anc, neu_edges, b["sl"], b["tl"], hub, b["lang"], blocked_s, blocked_t)
                if args.decode in ("uot", "gdfa", "grow_diag"):
                    combined = fill_same_target_gaps(combined, b["sl"], max_gap=2)
                so, to = b["s_off"], b["t_off"]
                parent_acc[b["parent_key"]].extend([s0 + so, s1 + so, t0_ + to, t1_ + to] for s0, s1, t0_, t1_ in combined)
            if (i // bs) % 50 == 0 and i > 0:
                elapsed = time.perf_counter() - t0
                print(f"  Aligned {i + len(batch)}/{len(sub_jobs)} ({(i + len(batch)) / elapsed:.1f} bead/s)", flush=True)
        for key, edges in parent_acc.items():
            cache[key] = edges
        elapsed = time.perf_counter() - t0
        print(f"Finished neural alignment: {len(to_compute)} segments ({len(sub_jobs)} beads) in {elapsed:.2f}s ({len(sub_jobs) / max(elapsed, 1e-6):.1f} bead/s)", flush=True)

    # Assemble UTF-16 edges back into each bucket
    for p in pending:
        edges = cache.get(p["key"]) or []
        out_edges = field_store[(p["cat"], p["id"])][p["fkey"]][p["vkey"]]["pairs"][p["lang"]]
        h_u16 = p["h_u16"]
        t_u16 = p["t_u16"]
        sb = p["s_base"]
        tb = p["t_base"]
        for s0, s1, t0, t1 in edges:
            out_edges.append([
                h_u16[sb + s0],
                h_u16[sb + s1],
                t_u16[tb + t0],
                t_u16[tb + t1],
            ])

    # Write output files
    written = 0
    total_bytes = 0
    for (cat, item_id), item_fields in field_store.items():
        cleaned_fields: dict[str, Any] = {}
        for fkey, variants in item_fields.items():
            base = variants.get("base")
            has_traveller = "aether" in variants or "lumine" in variants
            if has_traveller:
                traveller_out: dict[str, Any] = {}
                for tr in ("aether", "lumine"):
                    spec = variants.get(tr)
                    merged_pairs: dict[str, Any] = {}
                    merged_slots: dict[str, Any] = {}
                    if base:
                        merged_pairs.update({l: e for l, e in base["pairs"].items() if e})
                        merged_slots.update({l: s for l, s in base["slots"].items() if s})
                    if spec:
                        merged_pairs.update({l: e for l, e in spec["pairs"].items() if e})
                        merged_slots.update({l: s for l, s in spec["slots"].items() if s})
                    if merged_pairs:
                        entry: dict[str, Any] = {"pairs": merged_pairs}
                        if merged_slots:
                            entry["slots"] = merged_slots
                        traveller_out[tr] = entry
                if traveller_out:
                    cleaned_fields[fkey] = {"pairs": {}, "traveller": traveller_out}
            elif base:
                pairs = {l: e for l, e in base["pairs"].items() if e}
                if pairs:
                    entry = {"pairs": pairs}
                    slots = {l: s for l, s in base["slots"].items() if s}
                    if slots:
                        entry["slots"] = slots
                    cleaned_fields[fkey] = entry
        if not cleaned_fields:
            continue
        out_doc = {"version": 1, "hub": hub, "fields": cleaned_fields}
        payload = json.dumps(out_doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        out_dir = data_root / "alignments" / cat
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.gzip:
            payload = gzip.compress(payload, compresslevel=9)
            out_file = out_dir / f"{item_id}.json.gz"
        else:
            out_file = out_dir / f"{item_id}.json"
        out_file.write_bytes(payload)
        written += 1
        total_bytes += len(payload)

    print(f"Wrote {written} alignment files ({total_bytes / 1024:.1f} KiB total) to {data_root / 'alignments'}", flush=True)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")), "utf-8")
        print(f"Saved cache ({len(cache)} entries) to {cache_path}", flush=True)


if __name__ == "__main__":
    main()
