"""Датасет: диалог -> строки-кандидаты (label = совпадение текста спана с таргетом).

Фичи: текст спана/контекста/сообщения, ранги значений, категории (вертикаль, kind).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .candidates import Candidate, extract_candidates, extract_dialogue

# слова, часто стоящие прямо перед ценой
_LEFT_MARKERS = [
    "за", "до", "от", "максимум", "макс", "готов", "предлагаю", "предложу",
    "отдадите", "отдам", "отдадите?", "рассмотрите", "рассматриваете",
    "продадите", "продам", "бюджет", "сколько", "дорого", "дешево", "торг",
    "скидк", "доставк", "доплат", "обмен", "наличн", "купл", "возьм",
    "забер", "отдашь", "отдадиш", "сним", "аренд", "плачу", "заплачу",
]


def build_features(
    cands: list[Candidate],
    messages: list[dict],
    vertical: str,
    chat_id: str,
) -> list[dict]:
    """Фичи всех кандидатов одного диалога."""
    buyer_cands = [c for c in cands if not c.side]
    seller_cands = [c for c in cands if c.side]

    bvals = [c.value for c in buyer_cands if not np.isnan(c.value)]
    svals = [c.value for c in seller_cands if not np.isnan(c.value)]
    bmax = max(bvals) if bvals else np.nan
    bmin = min(bvals) if bvals else np.nan
    smax = max(svals) if svals else np.nan
    smin = min(svals) if svals else np.nan

    texts = [m.get("text", "") for m in messages]
    n_msgs = len(messages)
    n_buyer_msgs = sum(1 for m in messages if not m.get("side", False))
    buyer_msg_idx = {}
    k = 0
    for i, m in enumerate(messages):
        if not m.get("side", False):
            buyer_msg_idx[i] = k
            k += 1

    rows = []
    for c in cands:
        text = texts[c.msg_idx]
        raw = text  # контекст из сырого текста (маска \uXXXX согласована)
        left = raw[max(0, c.start - 45): c.start].replace("\u00a0", " ")
        right = raw[c.end: c.end + 25].replace("\u00a0", " ")
        left_l = left.lower()
        lwords = re.findall(r"[а-яёa-z]+", left_l)

        prev_word = lwords[-1] if lwords else ""
        prev2_word = lwords[-2] if len(lwords) > 1 else ""
        right_l = right.lower().strip()
        rwords = re.findall(r"[а-яёa-z]+", right_l)
        next_word = rwords[0] if rwords else ""
        next_char = right[:1]

        value = c.value
        row = {
            "chat_id": chat_id,
            "vertical": vertical,
            "cand_start": c.start,
            "cand_end": c.end,
            "span_text": c.text,
            "side": int(c.side),
            "kind": c.kind,
            # --- форма спана ---
            "span_len": len(c.text),
            "span_has_space": int(" " in c.text),
            "span_has_dot": int("." in c.text),
            "span_has_comma": int("," in c.text),
            "span_digits": sum(ch.isdigit() for ch in c.text),
            "ends_with_digit": int(c.text[-1].isdigit()),
            "has_ext": int(
                bool(
                    re.search(
                        r"максимум|макс|нал|мес|квадрат|куб|метр|счётчик|счетчик|ндс|ку$|камен",
                        c.text.lower(),
                    )
                )
            ),
            # --- значение ---
            "value": value,
            "value_log": float(np.log10(value)) if value and value > 0 else np.nan,
            "is_year_like": int(
                bool(re.fullmatch(r"(19[5-9]\d|20[0-3]\d)", c.text))
            ),
            "is_phone_like": int(
                bool(re.fullmatch(r"[78]\d{10}", re.sub(r"\D", "", c.text)))
            ),
            # --- ранг среди кандидатов покупателя (приор "максимум") ---
            "n_cands": len(cands),
            "n_buyer_cands": len(buyer_cands),
            "n_seller_cands": len(seller_cands),
            "value_rank_desc": float("nan"),
            "is_max_buyer": int(
                not np.isnan(value) and not np.isnan(bmax) and value >= bmax
            ),
            "is_min_buyer": int(
                not np.isnan(value) and not np.isnan(bmin) and value <= bmin
            ),
            "gap_to_bmax": float("nan"),
            "buyer_max_log": float(np.log10(bmax)) if bmax and bmax > 0 else np.nan,
            "seller_max_log": float(np.log10(smax)) if smax and smax > 0 else np.nan,
            "seller_min_log": float(np.log10(smin)) if smin and smin > 0 else np.nan,
            "ratio_to_seller_max": (
                value / smax if (value and smax and value > 0 and smax > 0) else np.nan
            ),
            "ratio_to_seller_min": (
                value / smin if (value and smin and value > 0 and smin > 0) else np.nan
            ),
            # --- контекст сообщения ---
            "msg_idx": c.msg_idx,
            "msg_pos_frac": c.msg_idx / max(n_msgs, 1),
            "is_last_buyer_msg": int(
                c.msg_idx in buyer_msg_idx
                and buyer_msg_idx[c.msg_idx] == max(n_buyer_msgs - 1, 0)
            ),
            "msg_len": len(text),
            "msg_is_question": int("?" in text),
            "cand_followed_by_q": int(next_char == "?"),
            "cand_preceded_by_zna": int(prev_word == "за"),
            "cand_preceded_by_do": int(prev_word == "до"),
            "cand_preceded_by_max": int(
                prev_word.startswith("макс") or prev2_word.startswith("макс")
            ),
            "prev_word": prev_word,
            "next_word": next_word,
            "ctx_left": left,
            "ctx_right": right,
            "msg_text": text[:600],
        }
        rows.append(row)

    # ранг по убыванию значения среди кандидатов покупателя
    if buyer_cands:
        order = sorted(
            range(len(buyer_cands)),
            key=lambda i: -buyer_cands[i].value,
        )
        rank_of = {}
        for rnk, i in enumerate(order):
            rank_of.setdefault(buyer_cands[i].key, rnk)
        for row, c in zip(rows, cands):
            if not c.side and c.key in rank_of:
                row["value_rank_desc"] = rank_of[c.key]
                if not np.isnan(value := c.value) and bmax and not np.isnan(bmax):
                    row["gap_to_bmax"] = (bmax - value) / bmax if bmax else np.nan
    return rows


def build_dataset(
    df: pd.DataFrame,
    include_target: bool = True,
    max_cands: int | None = None,
) -> pd.DataFrame:
    """df [chat_id, vertical, payload(, target)] -> строки-кандидаты."""
    rows: list[dict] = []
    for _, r in df.iterrows():
        messages = json.loads(r["payload"])
        cands = extract_dialogue(messages)  # обе стороны; остальное учит модель
        if max_cands is not None and len(cands) > max_cands:
            # совпадающие с таргетом оставляем, остальные сэмплируем
            target = r.get("target", "NONE") if include_target else "NONE"
            keep = [c for c in cands if include_target and c.text == target]
            rest = [c for c in cands if c not in keep]
            n_rest = max(max_cands - len(keep), 0)
            if n_rest < len(rest):
                step = len(rest) / n_rest
                rest = [rest[int(i * step)] for i in range(n_rest)]
            cands = keep + rest
        feats = build_features(cands, messages, r["vertical"], r["chat_id"])
        target = r.get("target", None) if include_target else None
        for f in feats:
            f["target_text"] = target if target is not None else ""
            f["label"] = int(target is not None and f["span_text"] == target)
        rows.extend(feats)
    return pd.DataFrame(rows)
