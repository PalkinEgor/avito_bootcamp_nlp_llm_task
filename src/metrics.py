"""Точная копия формулы проверки Stepik: F1 по вертикалям
(посимвольное совпадение спана, пары NONE/NONE не считаются), макро-усреднение."""

from __future__ import annotations

import pandas as pd


def f1_by_vertical(df: pd.DataFrame, pred: pd.Series | dict) -> dict[str, float]:
    """df: колонки [chat_id, vertical, target]; pred: chat_id -> спан или NONE."""
    if not isinstance(pred, dict):
        pred = dict(pred)

    f1s: dict[str, float] = {}
    for vert, d in df.groupby("vertical"):
        P = T = C = 0
        for _, r in d.iterrows():
            t = r["target"]
            p = pred.get(r["chat_id"], "NONE")
            if t == "NONE" and p == "NONE":
                continue
            if p != "NONE":
                P += 1
            if t != "NONE":
                T += 1
            if t != "NONE" and p == t:
                C += 1
        f1s[vert] = 2 * C / (P + T) if (P + T) > 0 else 0.0
    return f1s


def macro_f1(df: pd.DataFrame, pred: pd.Series | dict) -> tuple[float, dict[str, float]]:
    """Возвращает (macro-F1, F1 по вертикалям)."""
    f1s = f1_by_vertical(df, pred)
    return sum(f1s.values()) / len(f1s), f1s
