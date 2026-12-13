"""Обучение listwise-кросс-энкодера: входы кандидатов одного диалога в одном
батче, софтмакс по группе (+виртуальный NONE), listwise CE; сохраняется лучший чекпоинт по val macro-F1."""

from __future__ import annotations

import argparse
import os
import pickle
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from .metrics import macro_f1
from .nn_data import build_groups, load_messages, make_batches
from .train_gbdt import load_or_build


class ListwiseEncoder(nn.Module):
    def __init__(self, model_name: str, torch_dtype=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    @classmethod
    def from_dir(cls, model_dir: str) -> "ListwiseEncoder":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.encoder = AutoModel.from_pretrained(model_dir)
        obj.head = nn.Linear(obj.encoder.config.hidden_size, 1)
        state = torch.load(f"{model_dir}/head.pt", map_location="cpu")
        obj.head.load_state_dict(state)
        return obj

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # CLS-пулинг
        h = out.last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)  # [rows]


def group_loss(scores: torch.Tensor, groups: list[dict]) -> torch.Tensor:
    """Listwise CE: -log softmax(score)[positive]; NONE участвует наравне."""
    losses = []
    i = 0
    for g in groups:
        n = len(g["inputs"])
        s = scores[i: i + n]
        i += n
        logp = torch.log_softmax(s, dim=0)
        pos = [j for j, inp in enumerate(g["inputs"]) if inp["label"] == 1]
        if not pos:  # не должно случаться: NONE всегда размечен
            continue
        losses.append(-torch.logsumexp(logp[pos], dim=0))
    return torch.stack(losses).mean()


@torch.no_grad()
def eval_macro_f1(model, tok, groups, device, max_len=512, batch_rows=64):
    """argmax по кандидатам+NONE в каждом диалоге -> macro-F1 на точных совпадениях."""
    model.eval()
    val_df = pd.DataFrame(
        {
            "chat_id": [g["chat_id"] for g in groups],
            "vertical": [g["vertical"] for g in groups],
            "target": [g["target"] for g in groups],
        }
    )
    preds = {}
    for batch in make_batches(groups, max_rows=batch_rows, shuffle=False):
        rows, meta = [], []
        for g in batch:
            for inp in g["inputs"]:
                rows.append(inp["text"])
                meta.append((g["chat_id"], inp["span"]))
        enc = tok(
            rows, padding=True, truncation=True, max_length=max_len,
            return_tensors="pt",
        ).to(device)
        scores = model(enc["input_ids"], enc["attention_mask"]).float().cpu()
        i = 0
        for g in batch:
            n = len(g["inputs"])
            s = scores[i: i + n]
            i += n
            best = int(torch.argmax(s))
            preds[g["chat_id"]] = g["inputs"][best]["span"]
    f1, per_v = macro_f1(val_df, preds)
    model.train()
    return f1, per_v, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ai-forever/ruRoberta-large")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="checkpoints/nn")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-rows", type=int, default=48,
                    help="approx inputs per forward pass")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-cands", type=int, default=10,
                    help="cap candidates per dialogue in training groups")
    ap.add_argument("--eval-every", type=float, default=0.5,
                    help="eval this many times per epoch")
    ap.add_argument("--limit-groups", type=int, default=0,
                    help="debug: use only N dialogues (0 = all)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    print(f"device: {device}")

    train_df = pd.read_csv(f"{args.data_dir}/train.csv")
    val_df = pd.read_csv(f"{args.data_dir}/val.csv")

    tr_ds = load_or_build(train_df, ".cache/train_ds.pkl")
    va_ds = load_or_build(val_df, ".cache/val_ds.pkl")

    train_msgs = load_messages(train_df)
    val_msgs = load_messages(val_df)

    tr_groups_all = build_groups(tr_ds, train_msgs)
    # лимит кандидатов при обучении: все позитивы + сэмпл остальных
    rng = random.Random(args.seed)
    tr_groups = []
    for g in tr_groups_all:
        pos = [i for i, inp in enumerate(g["inputs"]) if inp["label"] == 1 and inp["span"] != "NONE"]
        none_row = g["inputs"][-1]
        cands = [i for i, inp in enumerate(g["inputs"]) if inp["span"] != "NONE" and inp["label"] == 0]
        keep_pos = pos
        if len(cands) > args.max_cands - len(pos):
            cands = rng.sample(cands, max(args.max_cands - len(pos), 0))
        kept = [g["inputs"][i] for i in sorted(keep_pos + cands)] + [none_row]
        tr_groups.append({**g, "inputs": kept})
    va_groups = build_groups(va_ds, val_msgs)
    if args.limit_groups:
        tr_groups = tr_groups[: args.limit_groups]
        va_groups = va_groups[: max(args.limit_groups // 10, 20)]
    print(f"train groups: {len(tr_groups)}, val groups: {len(va_groups)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.add_special_tokens({"additional_special_tokens": ["[CAND]", "[NONE]"]})

    model = ListwiseEncoder(args.model).to(device)
    model.encoder.resize_token_embeddings(len(tok))
    model.train()

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": args.lr},
            {"params": model.head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=0.01,
    )
    n_batches = sum(1 for _ in make_batches(tr_groups, args.batch_rows, shuffle=False))
    total_steps = int(n_batches * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.06 * total_steps), total_steps)

    os.makedirs(args.out, exist_ok=True)
    best_f1 = -1.0
    evals_per_epoch = max(1, int(1 / args.eval_every))
    global_step = 0

    for epoch in range(args.epochs):
        batches = list(make_batches(tr_groups, args.batch_rows, shuffle=True, rng=rng))
        eval_marks = set(int(len(batches) * (k + 1) / evals_per_epoch) - 1 for k in range(evals_per_epoch - 0))
        for bi, batch in enumerate(batches):
            rows = [inp["text"] for g in batch for inp in g["inputs"]]
            enc = tok(
                rows, padding=True, truncation=True, max_length=args.max_len,
                return_tensors="pt",
            ).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                scores = model(enc["input_ids"], enc["attention_mask"])
                loss = group_loss(scores, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            if bi % 200 == 0:
                print(f"epoch {epoch} batch {bi}/{len(batches)} loss {loss.item():.4f}")
            if bi in eval_marks or bi == len(batches) - 1:
                f1, per_v, _ = eval_macro_f1(model, tok, va_groups, device, args.max_len)
                per_v_str = {k: round(v, 3) for k, v in per_v.items()}
                print(f"[eval] epoch {epoch} step {global_step}: macro-F1 = {f1:.4f} {per_v_str}")
                if f1 > best_f1:
                    best_f1 = f1
                    model.encoder.save_pretrained(args.out)
                    tok.save_pretrained(args.out)
                    torch.save(model.head.state_dict(), f"{args.out}/head.pt")
                    with open(f"{args.out}/meta.pkl", "wb") as f:
                        pickle.dump({"model": args.model, "best_f1": best_f1}, f)
                    print(f"  saved best (F1={f1:.4f})")
    print(f"DONE. best val macro-F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
