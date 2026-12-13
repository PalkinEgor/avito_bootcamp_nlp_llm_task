"""Входы listwise-кросс-энкодера: по входу на кандидата (спан в « » после
[CAND]) + виртуальный [NONE]; софтмакс по группе -> listwise CE."""

from __future__ import annotations

import json
import re

import pandas as pd

VERTICAL_STR = {
    "Goods": "товары",
    "Transport": "транспорт",
    "Realty": "недвижимость",
    "Services": "услуги",
}

MAX_CHARS = 2400  # лимит длины отформатированного диалога


def format_dialogue(
    messages: list[dict],
    cand_msg_idx: int | None = None,
    cand_start: int | None = None,
    cand_end: int | None = None,
    vertical: str = "Goods",
    is_none: bool = False,
) -> str:
    """Форматирует диалог; по желанию помечает спан кавычками « »."""
    lines = []
    for i, m in enumerate(messages):
        side = bool(m.get("side", False))
        prefix = "П:" if not side else "ПР:"
        t = str(m.get("text", ""))
        if (
            cand_msg_idx is not None
            and i == cand_msg_idx
            and cand_start is not None
        ):
            t = t[:cand_start] + "«" + t[cand_start:cand_end] + "»" + t[cand_end:]
        lines.append(prefix + " " + t)
    body = "\n".join(lines)

    # длинные диалоги: начало + окно вокруг кандидата + конец
    if len(body) > MAX_CHARS:
        if cand_start is not None and cand_msg_idx is not None:
            pos = sum(len(l) + 1 for l in lines[:cand_msg_idx]) + (cand_start + 3)
            lo = max(0, pos - MAX_CHARS // 2)
            hi = min(len(body), pos + MAX_CHARS // 2)
            body = body[:400] + "\n…\n" + body[lo:hi] + "\n…\n" + body[-400:]
        else:
            body = body[:MAX_CHARS // 2] + "\n…\n" + body[-MAX_CHARS // 2:]

    tag = "[NONE]" if is_none else "[CAND]"
    vert = VERTICAL_STR.get(vertical, vertical)
    return f"{tag} Вертикаль: {vert}\n{body}"


def build_groups(
    ds: pd.DataFrame, messages_by_chat: dict[str, list[dict]]
) -> list[dict]:
    """Группы по chat_id: {chat_id, vertical, inputs: [{text, span, label}], target}."""
    groups = []
    for chat_id, d in ds.groupby("chat_id", sort=False):
        msgs = messages_by_chat[chat_id]
        vertical = d["vertical"].iloc[0]
        target = d["target_text"].iloc[0] if "target_text" in d else ""
        inputs = []
        for _, r in d.iterrows():
            inputs.append(
                {
                    "text": format_dialogue(
                        msgs,
                        cand_msg_idx=int(r["msg_idx"]),
                        cand_start=int(r["cand_start"]),
                        cand_end=int(r["cand_end"]),
                        vertical=vertical,
                    ),
                    "span": r["span_text"],
                    "label": int(r["label"]),
                    "side": int(r["side"]),
                }
            )
        # виртуальный вход NONE
        inputs.append(
            {
                "text": format_dialogue(msgs, vertical=vertical, is_none=True),
                "span": "NONE",
                "label": 1 if target == "NONE" else 0,
                "side": -1,
            }
        )
        groups.append(
            {
                "chat_id": chat_id,
                "vertical": vertical,
                "target": target,
                "inputs": inputs,
            }
        )
    return groups


def load_messages(df: pd.DataFrame) -> dict[str, list[dict]]:
    out = {}
    for _, r in df.iterrows():
        try:
            out[str(r["chat_id"])] = json.loads(r["payload"])
        except (json.JSONDecodeError, TypeError):
            out[str(r["chat_id"])] = []
    return out


def make_batches(groups: list[dict], max_rows: int, shuffle: bool, rng=None):
    """Батчи = целые группы, упакованные до ~max_rows входов."""
    order = list(range(len(groups)))
    if shuffle:
        rng.shuffle(order)
    batch, size = [], 0
    for g in (groups[i] for i in order):
        n = len(g["inputs"])
        if batch and size + n > max_rows:
            yield batch
            batch, size = [], 0
        # слишком большая группа — отдельным батчем
        if n > max_rows:
            yield [g]
            continue
        batch.append(g)
        size += n
    if batch:
        yield batch
