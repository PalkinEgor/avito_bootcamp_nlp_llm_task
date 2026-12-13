"""Жадный отбор участников ансамбля + вес w + пороги на val (защита от слабых
моделей). Конфиг {selected, w, thresholds} читает src.inference.py."""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from .metrics import macro_f1
from .train_gbdt import (
    ALL_FEATURES,
    apply_thresholds,
    load_or_build,
    predict_dialogue,
    tune_thresholds,
)

EPS = 1e-9


def load_prob_map(paths: list[str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for p in paths:
        with open(p, "rb") as f:
            single = pickle.load(f)
        for chat, spans in single.items():
            out[str(chat)] = {str(s): float(v) for s, v in spans.items()}
    return out


def avg_maps(maps: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    n = len(maps)
    for m in maps:
        for chat, spans in m.items():
            acc = out.setdefault(chat, {})
            for s, p in spans.items():
                acc[s] = acc.get(s, 0.0) + float(p) / n
    return out


def mix(nn: dict, gbdt: dict, w: float) -> dict[str, dict[str, float]]:
    """Геометрическая смесь: score = P_nn^w * P_gbdt^(1-w)."""
    out = {}
    for chat, gspans in gbdt.items():
        nspans = nn.get(chat, {})
        spans = {}
        for s, p in gspans.items():
            pn = nspans.get(s, 0.0)
            spans[s] = max(pn, EPS) ** w * max(p, EPS) ** (1 - w)
        out[chat] = spans
    return out


def evaluate(df, vertical_of, nn_map, g_map, w_grid=None):
    """Подбор (w, порогов) на val; возвращает (f1, w, thresholds)."""
    best = (None, None, None)
    for w in (w_grid if w_grid is not None else np.linspace(0.0, 1.0, 11)):
        combined = mix(nn_map, g_map, float(w))
        th = tune_thresholds(df, combined)
        preds = apply_thresholds(combined, th, vertical_of)
        f1, _ = macro_f1(df, preds)
        if best[0] is None or f1 > best[0]:
            best = (f1, float(w), th)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--gbdt-dir", default="checkpoints/catboost")
    ap.add_argument("--probs-glob", default="checkpoints/*",
                    help="NN dirs to consider (must contain val_probs.pkl)")
    ap.add_argument("--config-out", default="configs/ensemble_config.pkl")
    args = ap.parse_args()

    import glob as globlib

    from catboost import CatBoostClassifier

    df = pd.read_csv(f"{args.data_dir}/val.csv", dtype={"chat_id": str})
    vertical_of = dict(zip(df["chat_id"], df["vertical"]))

    gbdt_model = CatBoostClassifier()
    gbdt_model.load_model(f"{args.gbdt_dir}/model.cbm")
    ds = load_or_build(df, ".cache/val_ds.pkl")
    g_map = predict_dialogue(ds, gbdt_model.predict_proba(ds[ALL_FEATURES])[:, 1])

    # пиклы вероятностей на val; имя модели = имя папки с val_probs.pkl
    model_paths = sorted(globlib.glob(f"{args.probs_glob}/val_probs.pkl"))
    names = [os.path.basename(os.path.dirname(p)) for p in model_paths]
    assert len(set(names)) == len(names), f"model names collide: {names}"
    print(f"candidate models: {names}")
    if not model_paths:
        raise SystemExit("no val pickles found; run predict_nn with --probs-out first")

    maps = {n: load_prob_map([p]) for n, p in zip(names, model_paths)}

    # ---- соло-скор каждой модели (с лучшим весом GBDT) ----
    solo = {}
    for n in names:
        f1, w, th = evaluate(df, vertical_of, maps[n], g_map)
        solo[n] = (f1, w)
        print(f"solo {n}: val macro-F1 = {f1:.4f} (w={w:.1f})")

    # ---- жадный отбор участников ----
    order = sorted(names, key=lambda n: -solo[n][0])
    selected = [order[0]]
    cur_f1, cur_w, cur_th = evaluate(df, vertical_of, maps[order[0]], g_map)
    print(f"\nstart greedy with {order[0]}: {cur_f1:.4f}")
    rest = order[1:]
    improved = True
    while rest and improved:
        improved = False
        cand_f1, cand_add = None, None
        for n in rest:
            trial = selected + [n]
            f1, w, th = evaluate(df, vertical_of, avg_maps([maps[m] for m in trial]), g_map)
            print(f"  try +{n}: {f1:.4f}")
            if f1 > cur_f1 + 1e-4 and (cand_f1 is None or f1 > cand_f1):
                cand_f1, cand_add, cand_w, cand_th = f1, n, w, th
        if cand_add is not None:
            selected.append(cand_add)
            rest.remove(cand_add)
            cur_f1, cur_w, cur_th = cand_f1, cand_w, cand_th
            improved = True
            print(f"  -> added {cand_add}, ensemble={selected} F1={cur_f1:.4f}")

    # ---- ансамбль vs лучшая одиночная: берём лучшее ----
    best_single = order[0]
    if solo[best_single][0] > cur_f1:
        print("\nbest single model WINS over the ensemble")
        selected = [best_single]
        cur_f1, cur_w, cur_th = evaluate(df, vertical_of, maps[best_single], g_map)
    else:
        print(f"\ngreedy ensemble WINS: {selected}")
    print(f"FINAL val macro-F1: {cur_f1:.4f} (w={cur_w:.2f})")

    os.makedirs(os.path.dirname(args.config_out) or ".", exist_ok=True)
    with open(args.config_out, "wb") as f:
        pickle.dump(
            {"selected": selected, "w": cur_w, "thresholds": cur_th},
            f,
        )
    print(f"saved ensemble config -> {args.config_out} (consumed by src.inference.py)")


if __name__ == "__main__":
    main()
