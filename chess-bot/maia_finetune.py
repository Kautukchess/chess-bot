"""maia_finetune.py - fine-tune Maia2 (blitz) on your own moves.

Steps:
  1. Load the pretrained Maia2 blitz model.
  2. Baseline: how often its top move matches YOUR move on the held-back test games.
  3. Fine-tune on your training games, checking the validation games after each epoch.
  4. Keep the best epoch, test it on the same test games, and save it.

Usage (Colab):   python maia_finetune.py --epochs 3
Quick local check on CPU:   python maia_finetune.py --limit 2000 --epochs 1
The best model so far is saved after every epoch, so a dropped connection keeps finished epochs.
"""
import argparse
import copy
import json
import os
import time

import chess
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from maia2 import inference, utils
from maia2 import model as maia_model

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="positions.csv")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--lr", type=float, default=3e-5)  # small: we only nudge a model that already plays well
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--limit", type=int, default=0, help="use only the first N rows of each split (0 = all)")
parser.add_argument("--device", default="auto")
parser.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
parser.add_argument("--out", default="maia2_kautuk.pt")
parser.add_argument("--onnx", default="", help="also export the best model to this .onnx file")
args = parser.parse_args()

torch.manual_seed(0)
all_moves_dict, elo_dict, _ = inference.prepare()
N_MOVES = len(all_moves_dict)


class Positions(Dataset):
    """Each item: board tensor, your move's index, both rating buckets, and a mask of legal moves.
    Like Maia2's own training, positions with Black to move are mirrored so the mover is always White."""

    def __init__(self, df):
        self.boards = df["board"].tolist()
        self.moves = df["move"].tolist()
        self.elo_self = [utils.map_to_category(int(e), elo_dict) for e in df["active_elo"]]
        self.elo_oppo = [utils.map_to_category(int(e), elo_dict) for e in df["opponent_elo"]]

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, i):
        board = chess.Board(self.boards[i])
        move = self.moves[i]
        if board.turn == chess.BLACK:
            board = board.mirror()
            move = utils.mirror_move(move)
        x = torch.as_tensor(utils.board_to_tensor(board), dtype=torch.float32)
        legal = torch.zeros(N_MOVES, dtype=torch.bool)
        for m in board.legal_moves:
            idx = all_moves_dict.get(m.uci())
            if idx is not None:
                legal[idx] = True
        return x, all_moves_dict[move], self.elo_self[i], self.elo_oppo[i], legal


def load_split(df, name):
    part = df[df["split"] == name]
    if args.limit:
        part = part.head(args.limit)
    return Positions(part)


def to_device(batch, device):
    x, y, es, eo, legal = batch
    return x.to(device), y.to(device), es.to(device), eo.to(device), legal.to(device)


@torch.no_grad()
def evaluate(net, loader, device):
    """Top-1 / top-3: how often your actual move is the model's first / in its first three legal choices."""
    net.eval()
    total = top1 = top3 = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for batch in loader:
        x, y, es, eo, legal = to_device(batch, device)
        logits, _, _ = net(x, es, eo)
        logits = logits.masked_fill(~legal, float("-inf"))
        loss_sum += ce(logits, y).item()
        best3 = logits.topk(3, dim=1).indices
        top1 += (best3[:, 0] == y).sum().item()
        top3 += (best3 == y.unsqueeze(1)).any(dim=1).sum().item()
        total += y.numel()
    return {"top1": round(100 * top1 / total, 2), "top3": round(100 * top3 / total, 2), "loss": round(loss_sum / total, 4), "n": total}


def main():
    df = pd.read_csv(args.data)
    df = df[df["move"].notna() & df["board"].notna()]
    train_set, val_set, test_set = (load_split(df, s) for s in ("train", "val", "test"))
    print(f"rows  train {len(train_set)}  val {len(val_set)}  test {len(test_set)}")

    net = maia_model.from_pretrained(type="blitz", device=args.device)
    device = next(net.parameters()).device
    print("device:", device)

    loader = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers)
    train_loader, val_loader, test_loader = loader(train_set, True), loader(val_set, False), loader(test_set, False)

    baseline_test = evaluate(net, test_loader, device)
    best_val = evaluate(net, val_loader, device)
    print("baseline  test", baseline_test, " val", best_val)
    best_state, best_epoch = copy.deepcopy(net.state_dict()), 0

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        net.train()
        start, seen, running = time.time(), 0, 0.0
        for step, batch in enumerate(train_loader, 1):
            x, y, es, eo, _ = to_device(batch, device)
            logits, _, _ = net(x, es, eo)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * y.numel()
            seen += y.numel()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / seen:.4f}")
        val = evaluate(net, val_loader, device)
        print(f"epoch {epoch}  train loss {running / seen:.4f}  val {val}  ({time.time() - start:.0f}s)")
        if val["top1"] > best_val["top1"]:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(net.state_dict())
            torch.save({"model_state_dict": best_state, "epoch": epoch, "val": val}, args.out)
            print(f"  saved best so far (epoch {epoch}) to {args.out}")

    net.load_state_dict(best_state)
    final_test = evaluate(net, test_loader, device)
    summary = {"baseline_test": baseline_test, "finetuned_test": final_test, "best_epoch": best_epoch, "best_val": best_val, "args": vars(args)}
    print(json.dumps(summary, indent=2))
    if best_epoch == 0:
        print("Fine-tuning did not beat the original model on the validation games; saving the original.")

    torch.save({"model_state_dict": best_state}, args.out)
    with open(os.path.splitext(args.out)[0] + "_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved", args.out)

    if args.onnx:
        net = net.to("cpu").eval()
        dummy = (torch.zeros(1, 18, 8, 8), torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))
        try:
            torch.onnx.export(
                net, dummy, args.onnx,
                input_names=["boards", "elo_self", "elo_oppo"],
                output_names=["logits_maia", "logits_side_info", "logits_value"],
                dynamic_axes={k: {0: "batch"} for k in ["boards", "elo_self", "elo_oppo", "logits_maia", "logits_side_info", "logits_value"]},
                opset_version=17,
            )
            print("exported", args.onnx)
        except Exception as e:  # export is a bonus step; the .pt file is already saved
            print("ONNX export failed:", e)


if __name__ == "__main__":
    main()
