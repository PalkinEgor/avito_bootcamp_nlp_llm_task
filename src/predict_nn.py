"""Скоринг NN: вероятности всех кандидатов диалога + NONE (правило argmax или пороги)."""

from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from .features import build_dataset
from .metrics import macro_f1
from .nn_data import build_groups, load_messages, make_batches
from .train_gbdt import load_or_build, tune_thresholds
from .train_nn import ListwiseEncoder


@torch.no_grad()
def score_groups(model, tok, groups, device, max_len=512, batch_rows=64):
    """groups -> {chat_id: {span: softmax_prob}} (включая NONE)."""
    model.eval()
    out: dict[str, dict[str, float]] = {}
    for batch in make_batches(groups, max_rows=batch_rows, shuffle=False):
        rows = [inp["text"] for g in batch for inp in g["inputs"]]
        enc = tok(
            rows, padding=True, truncation=True, max_length=max_len,
            return_tensors="pt",
        ).to(device)
        scores = model(enc["input_ids"], enc["attention_mask"]).float().cpu()
        i = 0
        for g in batch:
            n = len(g["inputs"])
            p = torch.softmax(scores[i: i + n], dim=0)
            i += n
            best: dict[str, float] = {}
            for inp, prob in zip(g["inputs"], p):
                prob = float(prob)
                if inp["span"] not in best or prob > best[inp["span"]]:
                    best[inp["span"]] = prob
            out[g["chat_id"]] = best
    return out


def argmax_preds(score_map: dict[str, dict[str, float]]) -> dict[str, str]:
    return {c: max(spans.items(), key=lambda kv: kv[1])[0] for c, spans in score_map.items()}


def threshold_preds(
    score_map: dict[str, dict[str, float]], thresholds: dict[str, float],
    vertical_of: dict[str, str],
) -> dict[str, str]:
    result = {}
    for chat, spans in score_map.items():
        vert = vertical_of.get(chat, "Goods")
        tau = thresholds.get(vert, 0.0)
        cand_spans = {s: p for s, p in spans.items() if s != "NONE"}
        if not cand_spans:
            result[chat] = "NONE"
            continue
        best_span, best_p = max(cand_spans.items(), key=lambda kv: kv[1])
        result[chat] = best_span if best_p >= tau else "NONE"
    return result


def load_model(model_dir: str, device: str):
    with open(f"{model_dir}/meta.pkl", "rb") as f:
        meta = pickle.load(f)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = ListwiseEncoder.from_dir(model_dir)
    model.to(device)
    model.eval()
    return model, tok, meta


def predict_probs(
    df: pd.DataFrame,
    model_dir: str,
    groups: list | None = None,
    device: str | None = None,
    max_len: int = 512,
    batch_rows: int = 64,
) -> tuple[dict[str, dict[str, float]], dict]:
    """Скоринг диалогов чекпоинтом; groups можно построить заранее и
    переиспользовать между моделями. Возвращает ({chat_id: {span: prob}}, meta)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if groups is None:
        ds = load_or_build(df, None)
        msgs = load_messages(df)
        groups = build_groups(ds, msgs)
    model, tok, meta = load_model(model_dir, device)
    return score_groups(model, tok, groups, device, max_len, batch_rows), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", choices=["test", "val"], default="val")
    ap.add_argument("--model-dir", default="checkpoints/ruRoBERTa-large")
    ap.add_argument("--out", default=None, help="answer csv (omit for val eval)")
    ap.add_argument("--probs-out", default=None, help="pickle with span probs")
    ap.add_argument("--max-len", type=int, default=512)
    args = ap.parse_args()

    df = pd.read_csv(f"{args.data_dir}/{args.split}.csv", dtype={"chat_id": str})
    ds = load_or_build(df, f".cache/{args.split}_ds.pkl")
    msgs = load_messages(df)
    groups = build_groups(ds, msgs)

    score_map, meta = predict_probs(
        df, args.model_dir, groups=groups, max_len=args.max_len
    )
    print(f"loaded {meta['model']} (val macro-F1 at train: {meta.get('best_f1'):.4f})")

    if args.probs_out:
        os.makedirs(os.path.dirname(args.probs_out) or ".", exist_ok=True)
        with open(args.probs_out, "wb") as f:
            pickle.dump(score_map, f)

    if args.split == "val":
        vertical_of = dict(zip(df["chat_id"], df["vertical"]))
        preds = argmax_preds(score_map)
        f1, per_v = macro_f1(df, preds)
        print("argmax rule:      ", {k: round(v, 3) for k, v in per_v.items()},
              f"macro-F1 = {f1:.4f}")
        # пороги по вертикалям прямо на вероятностях кандидатов
        thresholds = tune_thresholds(df, score_map)
        preds_t = threshold_preds(score_map, thresholds, vertical_of)
        f1_t, per_v_t = macro_f1(df, preds_t)
        print("thresholds:      ", {k: round(v, 2) for k, v in thresholds.items()})
        print("threshold rule:  ", {k: round(v, 3) for k, v in per_v_t.items()},
              f"macro-F1 = {f1_t:.4f}")
    else:
        vertical_of = dict(zip(df["chat_id"], df["vertical"]))
        preds = argmax_preds(score_map)
        if args.out:
            answer = pd.DataFrame(
                {
                    "chat_id": df["chat_id"],
                    "target_price": [preds.get(c, "NONE") for c in df["chat_id"]],
                }
            )
            answer.to_csv(args.out, index=False, encoding="utf-8")
            n_none = (answer["target_price"] == "NONE").sum()
            print(f"wrote {args.out}: {len(answer)} rows, NONE={n_none}")


if __name__ == "__main__":
    main()
