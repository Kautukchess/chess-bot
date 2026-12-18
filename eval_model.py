"""eval_model.py - compare original Maia2 with your trained model, by game phase,
then shrink the trained model for the browser and check the small one still matches.

Usage:  .venv/Scripts/python eval_model.py
Writes: models/maia2_kautuk.int8.onnx, board-test/public/models/{maia2_kautuk.int8.onnx, moves.json}
"""
import json
import os
import shutil

import chess
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from maia2 import inference, utils
from maia2 import model as maia_model

all_moves_dict, elo_dict, all_moves_reversed = inference.prepare()
N = len(all_moves_dict)

df = pd.read_csv("data/train/positions.csv")
test = df[df["split"] == "test"].reset_index(drop=True)


def phase(fen, ply):
    if ply < 24:
        return "opening"
    pieces = sum(1 for c in fen.split(" ")[0] if c in "nbrqNBRQ")
    return "endgame" if pieces <= 8 else "middlegame"


# Encode every test position once (mirrored when Black is to move, like Maia2's training)
boards, labels, masks, es, eo, phases = [], [], [], [], [], []
for r in test.itertuples():
    board, move = chess.Board(r.board), r.move
    if board.turn == chess.BLACK:
        board, move = board.mirror(), utils.mirror_move(move)
    boards.append(utils.board_to_tensor(board))
    labels.append(all_moves_dict[move])
    m = torch.zeros(N, dtype=torch.bool)
    for lm in board.legal_moves:
        idx = all_moves_dict.get(lm.uci())
        if idx is not None:
            m[idx] = True
    masks.append(m)
    es.append(utils.map_to_category(int(r.active_elo), elo_dict))
    eo.append(utils.map_to_category(int(r.opponent_elo), elo_dict))
    phases.append(phase(r.board, r.ply))
X = torch.stack(boards)
Y = torch.tensor(labels)
M = torch.stack(masks)
ES, EO = torch.tensor(es), torch.tensor(eo)
P = np.array(phases)


def top1_by_phase(predict):
    """predict(x, es, eo) -> logits; returns top-1 % overall and per phase."""
    hits = []
    for i in range(0, len(Y), 512):
        logits = predict(X[i:i + 512], ES[i:i + 512], EO[i:i + 512])
        logits = torch.as_tensor(logits).masked_fill(~M[i:i + 512], float("-inf"))
        hits.append((logits.argmax(1) == Y[i:i + 512]).numpy())
    hits = np.concatenate(hits)
    out = {"all": round(100 * hits.mean(), 2)}
    for ph in ("opening", "middlegame", "endgame"):
        sel = P == ph
        out[ph] = round(100 * hits[sel].mean(), 2)
    return out


def torch_predict(net):
    @torch.no_grad()
    def run(x, a, b):
        return net(x, a, b)[0]
    return run


net = maia_model.from_pretrained(type="blitz", device="cpu", save_root="models/maia2_original").eval()
original = top1_by_phase(torch_predict(net))
net.load_state_dict(torch.load("models/maia2_kautuk.pt", map_location="cpu", weights_only=True)["model_state_dict"])
trained = top1_by_phase(torch_predict(net))

# Shrink: store the big matrix weights as 8-bit integers (ops the browser runtime supports)
small_path = "models/maia2_kautuk.int8.onnx"
quantize_dynamic("models/maia2_kautuk.onnx", small_path, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
sess = ort.InferenceSession(small_path, providers=["CPUExecutionProvider"])


def onnx_predict(x, a, b):
    return sess.run(["logits_maia"], {"boards": x.numpy(), "elo_self": a.numpy().astype(np.int64), "elo_oppo": b.numpy().astype(np.int64)})[0]


small = top1_by_phase(onnx_predict)

counts = {ph: int((P == ph).sum()) for ph in ("opening", "middlegame", "endgame")}
report = {"test_moves": counts, "original_top1": original, "trained_top1": trained, "trained_int8_top1": small,
          "size_mb": {"onnx": round(os.path.getsize("models/maia2_kautuk.onnx") / 1e6, 1), "int8": round(os.path.getsize(small_path) / 1e6, 1)}}
print(json.dumps(report, indent=2))
json.dump(report, open("models/eval_by_phase.json", "w"), indent=2)

# Files the browser needs: the small model and the move list (index -> UCI, in the model's order)
os.makedirs("board-test/public/models", exist_ok=True)
shutil.copy(small_path, "board-test/public/models/maia2_kautuk.int8.onnx")
moves = [all_moves_reversed[i] for i in range(N)]
json.dump(moves, open("board-test/public/models/moves.json", "w"))
print("copied model and moves.json to board-test/public/models")
