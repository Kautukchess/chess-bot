# Training the bot

Fine-tuning Maia2 needs a GPU. On a Mac with Apple silicon it runs locally in about 3 minutes
(M3 Pro, about 70 seconds per epoch); see [Running locally](#running-locally). Without one, Google
Colab lends a free NVIDIA T4. A laptop CPU would take many hours.

## What the training does

- **Input:** every move I played (103,521), with the position before it, my rating and my opponent's
  rating, both clocks before the move, the time control, and the last move of each side.
- **Split by game:** 80% train, 10% validation, 10% test, so test games are completely unseen.
  The split is a hash of the game's link, so rebuilding the data gives the same split.
- **Model:** Maia2 blitz, a human-like move predictor trained on millions of online games, plus two
  small additions that start switched off (zero weights), so training begins exactly at Maia2:
  a clock input added to every token, and 4 extra input planes for the last move of each side.
- **Training:** cross-entropy over the legal moves only, AdamW, learning rate 1e-4 with warm-up and
  cosine decay, batch 256, 2 epochs. All games count equally: weighting recent games was tried and
  scored lower (see [results](results.md)). Positions with Black to move are mirrored, as in Maia2.
- **Model selection:** after each epoch the model is scored on the validation games (top-3). The best epoch is
  kept and saved immediately, so a dropped Colab connection doesn't lose finished epochs. If no epoch
  beats the original model, the original is kept.
- **Final check:** top-1 and top-3 accuracy on the test games, before and after training, overall,
  by game phase and by clock.

## Steps

1. Build the data on your computer: `npm run dataset`, then copy `data/train/positions.csv`
   into the `chess-bot/` folder.
2. Upload the whole `chess-bot/` folder to the root of **My Drive** in Google Drive
   (drive.google.com → New → Folder upload). It must be named `chess-bot`.
3. Open `chess-bot/train_maia_colab.ipynb` in Colab (from Drive: Open with → Google Colaboratory).
4. Runtime → Change runtime type → **T4 GPU**.
5. Run the cells in order:
   1. Install Maia2 (and a newer `pyzstd`, see below)
   2. Connect Google Drive and open the `chess-bot` folder
   3. Quick test on 2,000 rows (about 1 minute)
   4. Full training
   5. Show the results
6. Download `maia2_kautuk.pt`, `maia2_kautuk.onnx` and `maia2_kautuk_results.json` from the Drive
   folder into `models/` in this project.
7. Run `eval_model.py` to compare by phase and produce the browser model.

Works from a phone too: everything is read from and saved to Drive. Keep the tab open and the
screen on during training.

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ImportError: ... undefined symbol: _PyLong_AsInt` from `pyzstd` | Maia2 0.10 pins `pyzstd==0.15.9`, which doesn't support Python 3.13 (Colab's version) | `!pip install -q --upgrade pyzstd` (already in cell 1). The pip warning about the version conflict is harmless: Maia2 uses pyzstd only for its own dataset downloads |
| `No such file or directory: '/content/drive/MyDrive/chess-bot'` | Folder missing, renamed or inside another folder | Upload the folder to the root of My Drive, named `chess-bot` |
| `nvidia-smi` shows no GPU | Runtime is CPU | Runtime → Change runtime type → T4 GPU |
| Colab disconnected mid-training | Idle tab or phone screen off | The best epoch so far is already saved in Drive. Re-run cell 4 to train again |

## Running locally

Uses the Mac GPU (MPS), an NVIDIA GPU (CUDA) or the CPU, whichever is there. From the project root
(on Windows, `.venv/Scripts/python`):

```bash
.venv/bin/python -u chess-bot/maia_finetune.py --data data/train/positions.csv \
  --out models/maia2_kautuk.pt --save-root models/maia2_original
.venv/bin/python eval_model.py
```

`eval_model.py` scores the model on the test games and copies the 8-bit browser model, `moves.json`
and `model-info.json` into `board-test/public/models/`.

Options: `--epochs` (2), `--lr` (1e-4), `--batch` (256), `--half-life` (days; 0 = all games equal),
`--smooth` (label smoothing), `--no-clock`, `--no-history`, `--limit` (rows per split, 0 = all),
`--device` (auto, mps, cuda, cpu), `--seed`, `--out` (`.pt` file), `--onnx` (also export ONNX),
`--save-root` (where the original Maia2 weights are downloaded).

To compare several settings, `chess-bot/sweep.sh` trains them one after another and prints each
test score:

```bash
chess-bot/sweep.sh "a --epochs 2" "b --epochs 3 --lr 5e-5"
```
