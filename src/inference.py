"""Сквозной инференс одной командой: csv диалогов -> answer.csv; ждёт
checkpoints/{catboost, ruRoBERTa-large, RuModernBERT} + configs/ (см. README)."""

from __future__ import annotations

import argparse
import os
import pickle

import pandas as pd
import torch
from catboost import CatBoostClassifier

from .ensemble_select import avg_maps, mix
from .metrics import macro_f1
from .nn_data import build_groups, load_messages
from .predict_nn import predict_probs
from .train_gbdt import ALL_FEATURES, apply_thresholds, load_or_build, predict_dialogue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-csv", required=True, help="path to the dialogues csv")
    ap.add_argument("--out", default="answer.csv")
    ap.add_argument("--checkpoints-dir", default="checkpoints")
    ap.add_argument("--config", default="configs/ensemble_config.pkl")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    ap.add_argument("--limit", type=int, default=0,
                    help="score only the first N dialogues (smoke test)")
    args = ap.parse_args()

    df = pd.read_csv(args.test_csv, dtype={"chat_id": str})
    if args.limit:
        df = df.head(args.limit).copy()
    vertical_of = dict(zip(df["chat_id"], df["vertical"]))

    with open(args.config, "rb") as f:
        cfg = pickle.load(f)
    selected, w, th = cfg["selected"], cfg["w"], cfg["thresholds"]
    print(f"ensemble: members={selected}, w={w}")
    print("thresholds:", {k: round(v, 3) for k, v in th.items()})

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # кандидаты общие для всех веток ансамбля
    print("building candidates...")
    ds = load_or_build(df, None)
    msgs = load_messages(df)
    groups = build_groups(ds, msgs)
    print(f"{len(df)} dialogues -> {len(ds)} candidate rows")

    # ветка GBDT
    gbdt = CatBoostClassifier()
    gbdt.load_model(f"{args.checkpoints_dir}/catboost/model.cbm")
    g_map = predict_dialogue(ds, gbdt.predict_proba(ds[ALL_FEATURES])[:, 1])

    # ветки NN; вероятности усредняются по выбранным моделям
    nn_maps = []
    for member in selected:
        model_dir = os.path.join(args.checkpoints_dir, member)
        score_map, meta = predict_probs(
            df, model_dir, groups=groups, device=device, max_len=args.max_len
        )
        print(f"scored {member} ({meta['model']})")
        nn_maps.append(score_map)

    combined = mix(avg_maps(nn_maps), g_map, w)
    preds = apply_thresholds(combined, th, vertical_of)

    # размеченный csv (val) — сразу печатаем качество
    if "target" in df.columns:
        f1, per_v = macro_f1(df, preds)
        print("macro-F1:", round(f1, 4), {k: round(v, 3) for k, v in per_v.items()})

    answer = pd.DataFrame(
        {
            "chat_id": df["chat_id"],
            "target_price": [preds.get(c, "NONE") for c in df["chat_id"]],
        }
    )
    answer.to_csv(args.out, index=False, encoding="utf-8")
    n_none = (answer["target_price"] == "NONE").sum()
    print(f"wrote {args.out}: {len(answer)} rows, NONE={n_none} ({n_none/len(answer):.1%})")


if __name__ == "__main__":
    main()
