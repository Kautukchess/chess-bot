"""maia_finetune.py - fine-tune Maia2 (blitz) on your own moves, with your clock as an extra input.

Steps:
  1. Load the pretrained Maia2 blitz model and wrap it with a small clock input that starts at zero,
     so before training it behaves exactly like the original model.
  2. Baseline: how often its top move (and top 3) matches YOUR move on the held-back test games.
  3. Fine-tune on your training games. Recent games count more (--half-life), and the loss only
     compares legal moves. After each epoch the validation games are scored.
  4. Keep the epoch with the best validation top-3, test it, save it, and export it for the browser.

Runs on an NVIDIA GPU (Colab), an Apple Silicon GPU (mps) or the CPU.
  Mac:    ../.venv/bin/python maia_finetune.py --data ../data/train/positions.csv --onnx maia2_kautuk.onnx
  Colab:  python maia_finetune.py --onnx maia2_kautuk.onnx
  Quick check:  python maia_finetune.py --limit 2000 --epochs 1
"""
import argparse
import copy
import json
import math
import os
import time

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from maia2 import inference, utils
from maia2 import model as maia_model

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="positions.csv")
parser.add_argument("--epochs", type=int, default=2)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--half-life", type=float, default=0, help="days; a game this old counts half as much (0 = all games equal, the default: recent games are too few to weight)")
parser.add_argument("--no-clock", action="store_true", help="train without the clock input")
parser.add_argument("--no-history", action="store_true", help="train without the last-move planes")
parser.add_argument("--limit", type=int, default=0, help="use only the first N rows of each split (0 = all)")
parser.add_argument("--device", default="auto")
parser.add_argument("--out", default="maia2_kautuk.pt")
parser.add_argument("--onnx", default="", help="also export the best model to this .onnx file")
parser.add_argument("--save-root", default="maia2_models", help="where the original Maia2 weights are downloaded")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--smooth", type=float, default=0.0, help="label smoothing (spreads a little weight over other legal moves)")
args = parser.parse_args([])  # defaults when imported (eval_model.py); main() parses the command line

all_moves_dict, elo_dict, _ = inference.prepare()
N_MOVES = len(all_moves_dict)
N_CLOCK = 5
N_PLANES = 22  # Maia2's 18 board planes + from/to of the opponent's last move + from/to of my last move
RECENT_FROM = "2025-12-01"  # games from here on count as "recent" in the reports


def pick_device():
    if args.device != "auto":
        return torch.device(args.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clock_features(clock, opp_clock, base, inc):
    """5 numbers describing time pressure. Unknown values fall back to a calm 3-minute game.
    The browser app computes exactly the same numbers (see board-test/src/maia.ts)."""
    base = base if base and base > 0 else 180.0
    clock = clock if clock is not None and not math.isnan(clock) else base
    opp_clock = opp_clock if opp_clock is not None and not math.isnan(opp_clock) else base
    inc = inc if inc is not None and not math.isnan(inc) else 0.0
    return [
        min(clock / base, 1.5),
        math.log1p(clock) / math.log1p(600),
        min(opp_clock / base, 1.5),
        1.0 if clock < 20 else 0.0,
        min(inc / 10, 1.0),
    ]


class ClockMaia(nn.Module):
    """Maia2 plus two extra inputs, both starting at zero so the untrained wrapper gives exactly the
    original Maia2 predictions:
      - clock: turned into one vector that is added to every square's token before the transformer
      - history: 4 extra board planes (from/to squares of each side's last move), added to the
        first convolution with zero weights
    Only the move head is kept (the training-only heads are dropped)."""

    def __init__(self, base, use_clock=True, use_history=True):
        super().__init__()
        self.base = base
        self.use_clock = use_clock
        self.planes = N_PLANES if use_history else 18
        dim = base.cfg.dim_vit
        self.clock = nn.Sequential(nn.Linear(N_CLOCK, 64), nn.GELU(), nn.Linear(64, dim))
        nn.init.zeros_(self.clock[2].weight)
        nn.init.zeros_(self.clock[2].bias)
        if use_history:
            old = base.chess_cnn.conv1
            new = nn.Conv2d(N_PLANES, old.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :18] = old.weight
            base.chess_cnn.conv1 = new

    def forward(self, boards, elo_self, elo_oppo, clock):
        b = self.base
        n = boards.size(0)
        embs = b.chess_cnn(boards[:, :self.planes].reshape(n, self.planes, 8, 8))
        x = b.to_patch_embedding(embs.view(n, embs.size(1), 64)) + b.pos_embedding
        if self.use_clock:
            x = x + self.clock(clock).unsqueeze(1)
        x = b.dropout(x)
        elo = torch.cat((b.elo_embedding(elo_self), b.elo_embedding(elo_oppo)), dim=1)
        x = b.last_ln(b.transformer(x, elo).mean(dim=1))
        return b.fc_1(x)


def phase(fen, ply):
    if ply < 24:
        return "opening"
    return "endgame" if sum(c in "nbrqNBRQ" for c in fen.split(" ")[0]) <= 8 else "middlegame"


def clock_band(sec):
    if sec is None or math.isnan(sec):
        return "unknown"
    return "under 20s" if sec < 20 else "20-60s" if sec < 60 else "1-2 min" if sec < 120 else "over 2 min"


class Split:
    """All positions of one split, encoded once and kept as tensors (fast on any GPU).
    Positions with Black to move are mirrored so the mover is always White, as in Maia2's training."""

    def __init__(self, df, newest, half_life=None):
        n = len(df)
        self.n = n
        half_life = args.half_life if half_life is None else half_life
        boards = np.zeros((n, N_PLANES, 8, 8), np.uint8)
        legal = np.zeros((n, N_MOVES), np.bool_)
        y = np.zeros(n, np.int64)
        opp_last = df["opp_last"].fillna("") if "opp_last" in df else [""] * n
        my_last = df["my_last"].fillna("") if "my_last" in df else [""] * n
        for i, (fen, move, ol, ml) in enumerate(zip(df["board"], df["move"], opp_last, my_last)):
            board = chess.Board(fen)
            black = board.turn == chess.BLACK
            if black:
                board, move = board.mirror(), utils.mirror_move(move)
            boards[i, :18] = utils.board_to_tensor(board).numpy().astype(np.uint8)
            for plane, last in ((18, ol), (20, ml)):
                if last:
                    if black:
                        last = utils.mirror_move(last)
                    for k, sq in enumerate((last[:2], last[2:4])):
                        boards[i, plane + k, int(sq[1]) - 1, ord(sq[0]) - 97] = 1
            for m in board.legal_moves:
                idx = all_moves_dict.get(m.uci())
                if idx is not None:
                    legal[i, idx] = True
            y[i] = all_moves_dict[move]
        self.x = torch.from_numpy(boards)
        self.legal = torch.from_numpy(legal)
        self.y = torch.from_numpy(y)
        self.es = torch.tensor([utils.map_to_category(int(e), elo_dict) for e in df["active_elo"]])
        self.eo = torch.tensor([utils.map_to_category(int(e), elo_dict) for e in df["opponent_elo"]])
        self.clock = torch.tensor(
            [clock_features(c, o, b, i) for c, o, b, i in zip(df["clock"], df["opp_clock"], df["base"], df["inc"])],
            dtype=torch.float32,
        )
        age = (newest - pd.to_datetime(df["date"])).dt.days.to_numpy()
        w = 0.5 ** (age / half_life) if half_life > 0 else np.ones(n)
        self.w = torch.tensor(w / w.mean(), dtype=torch.float32)
        self.phase = np.array([phase(f, p) for f, p in zip(df["board"], df["ply"])])
        self.band = np.array([clock_band(c) for c in df["clock"]])
        self.recent = (df["date"] >= RECENT_FROM).to_numpy()

    def to(self, device):
        for k in ("x", "legal", "y", "es", "eo", "clock", "w"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def batches(self, size, shuffle):
        order = torch.randperm(self.n, device=self.y.device) if shuffle else torch.arange(self.n, device=self.y.device)
        for s in range(0, self.n, size):
            i = order[s:s + size]
            yield self.x[i].float(), self.es[i], self.eo[i], self.clock[i], self.legal[i], self.y[i], self.w[i]


@torch.no_grad()
def evaluate(net, data, size=512):
    """Top-1 / top-3 over legal moves, overall and by phase, clock and recency."""
    net.eval()
    rank_ok1, rank_ok3, losses = [], [], []
    for x, es, eo, ck, legal, y, _ in data.batches(size, False):
        logits = net(x, es, eo, ck).masked_fill(~legal, -1e9)
        losses.append(nn.functional.cross_entropy(logits, y, reduction="none").cpu())
        top3 = logits.topk(3, dim=1).indices
        rank_ok1.append((top3[:, 0] == y).cpu())
        rank_ok3.append((top3 == y.unsqueeze(1)).any(dim=1).cpu())
    t1, t3, ls = torch.cat(rank_ok1).numpy(), torch.cat(rank_ok3).numpy(), torch.cat(losses).numpy()

    def score(sel):
        return {"n": int(sel.sum()), "top1": round(100 * t1[sel].mean(), 2), "top3": round(100 * t3[sel].mean(), 2),
                "loss": round(float(ls[sel].mean()), 4)} if sel.any() else None

    out = {"all": score(np.ones(data.n, bool)), "recent": score(data.recent)}
    for ph in ("opening", "middlegame", "endgame"):
        out[ph] = score(data.phase == ph)
    for b in ("under 20s", "20-60s", "1-2 min", "over 2 min"):
        out[b] = score(data.band == b)
    return out


def export_onnx(net, path):
    net = copy.deepcopy(net).to("cpu").eval()
    dummy = (torch.zeros(1, net.planes, 8, 8), torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), torch.zeros(1, N_CLOCK))
    names = ["boards", "elo_self", "elo_oppo", "clock"]
    torch.onnx.export(net, dummy, path, input_names=names, output_names=["logits_maia"],
                      dynamic_axes={k: {0: "batch"} for k in names + ["logits_maia"]}, opset_version=17, dynamo=False)
    print("exported", path)


def main():
    global args
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    print("device:", device)
    df = pd.read_csv(args.data)
    df = df[df["move"].notna() & df["board"].notna()]
    newest = pd.to_datetime(df["date"]).max()
    t0 = time.time()
    splits = {}
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        if args.limit:
            part = part.head(args.limit)
        splits[name] = Split(part.reset_index(drop=True), newest).to(device)
    print(f"rows  train {splits['train'].n}  val {splits['val'].n}  test {splits['test'].n}  (encoded in {time.time() - t0:.0f}s)")

    base = maia_model.from_pretrained(type="blitz", device="cpu", save_root=args.save_root)
    net = ClockMaia(base, use_clock=not args.no_clock, use_history=not args.no_history).to(device)

    baseline_test = evaluate(net, splits["test"])
    best_val = evaluate(net, splits["val"])
    print("baseline  test", baseline_test["all"], " val", best_val["all"])
    best_state, best_epoch = copy.deepcopy(net.state_dict()), 0

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-5)
    steps = args.epochs * math.ceil(splits["train"].n / args.batch)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        start, seen, running = time.time(), 0, 0.0
        for x, es, eo, ck, legal, y, w in splits["train"].batches(args.batch, True):
            logits = net(x, es, eo, ck).masked_fill(~legal, -1e9)
            nll = nn.functional.cross_entropy(logits, y, reduction="none")
            if args.smooth:
                logp = logits.log_softmax(1)
                spread = -(logp * legal).sum(1) / legal.sum(1)  # average over legal moves only
                nll = (1 - args.smooth) * nll + args.smooth * spread
            loss = (nll * w).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sched.step()
            running += loss.item() * y.numel()
            seen += y.numel()
        val = evaluate(net, splits["val"])
        history.append({"epoch": epoch, "train_loss": round(running / seen, 4), "val": val["all"], "val_recent": val["recent"]})
        print(f"epoch {epoch}  train loss {running / seen:.4f}  val {val['all']}  recent {val['recent']}  ({time.time() - start:.0f}s)")
        if val["all"]["top3"] > best_val["all"]["top3"]:
            best_val, best_epoch = val, epoch
            best_state = copy.deepcopy(net.state_dict())
            torch.save({"model_state_dict": best_state, "epoch": epoch, "val": val["all"], "args": vars(args)}, args.out)
            print(f"  saved best so far (epoch {epoch}) to {args.out}")

    net.load_state_dict(best_state)
    final_test = evaluate(net, splits["test"])
    summary = {"baseline_test": baseline_test, "finetuned_test": final_test, "best_epoch": best_epoch,
               "best_val": best_val, "history": history, "args": vars(args)}
    print(json.dumps({"baseline": baseline_test["all"], "finetuned": final_test["all"], "recent": final_test["recent"],
                      "best_epoch": best_epoch}, indent=2))
    if best_epoch == 0:
        print("Fine-tuning did not beat the original model on the validation games; saving the original.")
    torch.save({"model_state_dict": best_state, "args": vars(args)}, args.out)
    with open(os.path.splitext(args.out)[0] + "_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("saved", args.out)
    if args.onnx:
        export_onnx(net, args.onnx)


if __name__ == "__main__":
    main()
