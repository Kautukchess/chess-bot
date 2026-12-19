"""eval_model.py - score the models on the same held-back test games, then shrink the new model
for the browser and check the small copy still scores the same.

Compares, on every test move (games never used in training):
  - original Maia2 (blitz)
  - the previous browser model (models/old_kautuk.int8.onnx, if present)
  - the new model (models/maia2_kautuk.pt) and its 8-bit browser copy
Also reports what the app's move picking does: how often the bot would play your exact move, and
how often your move is ruled out (below MIN_PROB in board-test/src/maia.ts).

Usage:  .venv/bin/python eval_model.py      (Windows: .venv/Scripts/python eval_model.py)
Writes: results/eval.json, models/maia2_kautuk.int8.onnx,
        board-test/public/models/{maia2_kautuk.int8.onnx, moves.json, model-info.json}
"""
import json
import os
import shutil
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "chess-bot"))
import maia_finetune as mf  # noqa: E402  (same encoding, clock numbers and model wrapper as training)

from maia2 import inference  # noqa: E402
from maia2 import model as maia_model  # noqa: E402

MIN_PROBS = [0.0, 0.005, 0.01, 0.02, 0.05]  # candidate cut-offs for the app's move picking
_, _, all_moves_reversed = inference.prepare()

df = pd.read_csv("data/train/positions.csv")
df = df[df["move"].notna() & df["board"].notna()]
newest = pd.to_datetime(df["date"]).max()
test = mf.Split(df[df["split"] == "test"].reset_index(drop=True), newest)
print("test moves:", test.n)


def score(probs):
    """probs: (n, moves) probabilities over legal moves. Returns accuracy and app-picking numbers."""
    y = test.y.numpy()
    p_true = probs[np.arange(test.n), y]
    top3 = np.argsort(-probs, axis=1)[:, :3]
    hit1, hit3 = top3[:, 0] == y, (top3 == y[:, None]).any(1)

    def group(sel):
        if not sel.any():
            return None
        out = {"n": int(sel.sum()), "top1": round(100 * hit1[sel].mean(), 2), "top3": round(100 * hit3[sel].mean(), 2),
               "loss": round(float(-np.log(np.maximum(p_true[sel], 1e-9)).mean()), 4)}
        return out

    res = {"all": group(np.ones(test.n, bool)), "recent": group(test.recent)}
    for ph in ("opening", "middlegame", "endgame"):
        res[ph] = group(test.phase == ph)
    for b in ("under 20s", "20-60s", "1-2 min", "over 2 min"):
        res[b] = group(test.band == b)
    picking = {}
    for cut in MIN_PROBS:
        keep = probs >= cut
        keep[np.arange(test.n), probs.argmax(1)] = True
        pool = np.where(keep, probs, 0).sum(1)
        playable = keep[np.arange(test.n), y]
        picking[str(cut)] = {"as_played_match": round(100 * np.mean(np.where(playable, p_true / pool, 0)), 2),
                             "your_move_ruled_out": round(100 * np.mean(~playable), 2)}
    res["app_picking"] = picking
    return res


def softmax_legal(logits):
    logits = np.where(test.legal.numpy(), logits, -1e9)
    logits = logits - logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


@torch.no_grad()
def torch_probs(net):
    net.eval()
    out = []
    for x, es, eo, ck, _, _, _ in test.batches(512, False):
        out.append(net(x, es, eo, ck).numpy())
    return softmax_legal(np.concatenate(out))


def onnx_probs(path):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [i.name for i in sess.get_inputs()]
    planes = sess.get_inputs()[0].shape[1]  # 18 for older models, 22 with the last-move planes
    out = []
    for x, es, eo, ck, _, _, _ in test.batches(512, False):
        feeds = {"boards": x[:, :planes].numpy(), "elo_self": es.numpy().astype(np.int64), "elo_oppo": eo.numpy().astype(np.int64)}
        if "clock" in names:
            feeds["clock"] = ck.numpy()
        out.append(sess.run(["logits_maia"], feeds)[0])
    return softmax_legal(np.concatenate(out))


report = {}
base = maia_model.from_pretrained(type="blitz", device="cpu", save_root="models/maia2_original")
report["original_maia2"] = score(torch_probs(mf.ClockMaia(base, use_clock=False)))
print("original Maia2", report["original_maia2"]["all"])

if os.path.exists("models/old_kautuk.int8.onnx"):
    report["previous_browser_model"] = score(onnx_probs("models/old_kautuk.int8.onnx"))
    print("previous model", report["previous_browser_model"]["all"])

ckpt = torch.load("models/maia2_kautuk.pt", map_location="cpu", weights_only=False)
trained_with = ckpt.get("args", {})
use_clock = not trained_with.get("no_clock", False)
use_history = not trained_with.get("no_history", True)  # checkpoints from before the option had none
net = mf.ClockMaia(maia_model.from_pretrained(type="blitz", device="cpu", save_root="models/maia2_original"),
                   use_clock, use_history)
net.load_state_dict(ckpt["model_state_dict"])
report["new_model"] = score(torch_probs(net))
print("new model", report["new_model"]["all"])

# Shrink: store the big matrix weights as 8-bit integers (ops the browser runtime supports)
mf.export_onnx(net, "models/maia2_kautuk.onnx")
small_path = "models/maia2_kautuk.int8.onnx"
quantize_dynamic("models/maia2_kautuk.onnx", small_path, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
report["new_model_int8"] = score(onnx_probs(small_path))
print("new model, 8-bit", report["new_model_int8"]["all"])
report["size_mb"] = {"onnx": round(os.path.getsize("models/maia2_kautuk.onnx") / 1e6, 1),
                     "int8": round(os.path.getsize(small_path) / 1e6, 1)}

os.makedirs("results", exist_ok=True)
json.dump(report, open("results/eval.json", "w"), indent=2, default=float)
print("written results/eval.json")

# Files the browser needs: the small model and the move list (index -> UCI, in the model's order)
if "--no-copy" not in sys.argv:
    os.makedirs("board-test/public/models", exist_ok=True)
    shutil.copy(small_path, "board-test/public/models/maia2_kautuk.int8.onnx")
    json.dump([all_moves_reversed[i] for i in range(len(all_moves_reversed))], open("board-test/public/models/moves.json", "w"))
    # What the browser must feed the model (read by board-test/src/maia.worker.ts)
    json.dump({"planes": net.planes, "clock": use_clock}, open("board-test/public/models/model-info.json", "w"))
    print("copied model and moves.json to board-test/public/models")
