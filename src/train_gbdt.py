"""Обучение CatBoost-селектора кандидатов + подбор NONE-порогов по вертикалям на val."""

from __future__ import annotations

import argparse
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .features import build_dataset
from .metrics import macro_f1

TEXT_FEATURES = ["span_text", "ctx_left", "ctx_right", "msg_text"]
CAT_FEATURES = ["vertical", "kind", "prev_word", "next_word"]

FEATS_NUM = [
    "side", "span_len", "span_has_space", "span_has_dot", "span_has_comma",
    "span_digits", "ends_with_digit", "has_ext", "value", "value_log",
    "is_year_like", "is_phone_like", "n_cands", "n_buyer_cands",
    "n_seller_cands", "value_rank_desc", "is_max_buyer", "is_min_buyer",
    "gap_to_bmax", "buyer_max_log", "seller_max_log", "seller_min_log",
    "ratio_to_seller_max", "ratio_to_seller_min", "msg_idx", "msg_pos_frac",
    "is_last_buyer_msg", "msg_len", "msg_is_question", "cand_followed_by_q",
    "cand_preceded_by_zna", "cand_preceded_by_do", "cand_preceded_by_max",
]
ALL_FEATURES = TEXT_FEATURES + CAT_FEATURES + FEATS_NUM


def load_or_build(df: pd.DataFrame, cache_path: str | None) -> pd.DataFrame:
    """Строки-кандидаты из сырых диалогов; cache_path=None -> без кэша."""
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                ds = pickle.load(f)
            ds["chat_id"] = ds["chat_id"].astype(str)
            return ds
        except Exception:
            pass  # битый кэш (гонка джоб) — пересобираем
    ds = build_dataset(df, include_target="target" in df.columns)
    ds["chat_id"] = ds["chat_id"].astype(str)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + f".tmp{os.getpid()}"
        with open(tmp, "wb") as f:
            pickle.dump(ds, f)
        os.replace(tmp, cache_path)  # атомарно: нет недописанных пиклов
    return ds


def predict_dialogue(ds: pd.DataFrame, probs: np.ndarray) -> dict[str, dict]:
    """chat_id -> {span: prob}."""
    per_chat: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (chat, span), p in zip(zip(ds["chat_id"], ds["span_text"]), probs):
        # лучшая вероятность на текст спана в диалоге
        per_chat[chat].append((span, p))
    out = {}
    for chat, lst in per_chat.items():
        best: dict[str, float] = {}
        for span, p in lst:
            if span not in best or p > best[span]:
                best[span] = p
        out[chat] = best
    return out


def apply_thresholds(
    pred_map: dict[str, dict[str, float]], thresholds: dict[str, float],
    vertical_of: dict[str, str],
) -> dict[str, str]:
    result = {}
    for chat, spans in pred_map.items():
        vert = vertical_of.get(chat, "Goods")
        tau = thresholds.get(vert, 0.5)
        best_span, best_p = max(spans.items(), key=lambda kv: kv[1])
        result[chat] = best_span if best_p >= tau else "NONE"
    return result


def tune_thresholds(
    val_df: pd.DataFrame, pred_map: dict[str, dict[str, float]], n_grid: int = 60
) -> dict[str, float]:
    vertical_of = dict(zip(val_df["chat_id"], val_df["vertical"]))
    per_vert_cands: dict[str, list[float]] = defaultdict(list)
    for chat, spans in pred_map.items():
        vert = vertical_of.get(chat, "Goods")
        per_vert_cands[vert].append(max(spans.values()) if spans else 0.0)

    thresholds = {}
    for vert in val_df["vertical"].unique():
        d = val_df[val_df["vertical"] == vert]
        best_tau, best_f1 = 0.5, -1.0
        for tau in np.linspace(0.02, 0.98, n_grid):
            pred = apply_thresholds(pred_map, {vert: tau}, vertical_of)
            f1, _ = macro_f1(d, pred)
            if f1 > best_f1:
                best_f1, best_tau = f1, tau
        thresholds[vert] = float(best_tau)
    return thresholds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="checkpoints/catboost")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bow", type=int, default=10000)
    ap.add_argument("--max-cands", type=int, default=None,
                    help="cap candidates per dialogue for training")
    args = ap.parse_args()

    train_df = pd.read_csv(f"{args.data_dir}/train.csv", dtype={"chat_id": str})
    val_df = pd.read_csv(f"{args.data_dir}/val.csv", dtype={"chat_id": str})

    tr = load_or_build(train_df, ".cache/train_ds.pkl")
    va = load_or_build(val_df, ".cache/val_ds.pkl")
    print(f"train rows: {len(tr)}, positives: {int(tr.label.sum())}")
    print(f"val rows:   {len(va)}, positives: {int(va.label.sum())}")

    y_tr = tr["label"].values
    w_tr = np.where(y_tr == 1, 1.0, 0.25)  # негативы немного даунвейтим

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=args.iters,
        learning_rate=args.lr,
        depth=args.depth,
        l2_leaf_reg=3.0,
        random_seed=17,
        verbose=250,
        text_features=TEXT_FEATURES,
        tokenizers=[{"tokenizer_id": "Space", "delimiter": " ", "lowercase": True}],
        dictionaries=[{
            "dictionary_id": "Word",
            "tokenizer_id": "Space",
            "max_dictionary_size": "50000",
        }],
        feature_calcers=[f"BoW:top_tokens_count={args.bow}"],
    )
    model.fit(
        Pool(
            tr[ALL_FEATURES],
            label=y_tr,
            weight=w_tr,
            text_features=TEXT_FEATURES,
            cat_features=CAT_FEATURES,
        ),
    )

    va_probs = model.predict_proba(va[ALL_FEATURES])[:, 1]

    pred_map = predict_dialogue(va, va_probs)
    thresholds = tune_thresholds(val_df, pred_map)
    vertical_of = dict(zip(val_df["chat_id"], val_df["vertical"]))
    final_pred = apply_thresholds(pred_map, thresholds, vertical_of)
    f1, per_v = macro_f1(val_df, final_pred)
    print("\nthresholds:", thresholds)
    print("per-vertical F1:", {k: round(v, 3) for k, v in per_v.items()})
    print(f"VAL macro-F1: {f1:.4f}")

    os.makedirs(args.out, exist_ok=True)
    model.save_model(f"{args.out}/model.cbm")
    with open(f"{args.out}/thresholds.pkl", "wb") as f:
        pickle.dump(thresholds, f)
    print(f"saved -> {args.out}/model.cbm")


if __name__ == "__main__":
    main()
