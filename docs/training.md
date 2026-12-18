# Training the bot on Google Colab

Fine-tuning Maia2 needs a GPU. Google Colab lends a free NVIDIA T4, which runs the full training in
roughly 30 minutes. A laptop CPU would take many hours.

## What the training does

- **Input:** every move I played (102,238), with the position before it, my rating and my opponent's rating.
- **Split by game:** 80% train, 10% validation, 10% test, so test games are completely unseen.
  The split is a hash of the game's link, so rebuilding the data gives the same split.
- **Model:** Maia2 blitz, a human-like move predictor trained on millions of online games.
- **Training:** cross-entropy on the move, AdamW, learning rate 3e-5, batch 256. Positions with Black
  to move are mirrored, as in Maia2's own training.
- **Model selection:** after each epoch the model is scored on the validation games. The best epoch is
  kept and saved immediately, so a dropped Colab connection doesn't lose finished epochs. If no epoch
  beats the original model, the original is kept.
- **Final check:** top-1 and top-3 accuracy on the test games, before and after training.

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

## Running locally (CPU)

For a quick check without Colab:

```bash
cd chess-bot
../.venv/Scripts/python maia_finetune.py --data ../data/train/positions.csv --limit 2000 --epochs 1
```

Options: `--epochs`, `--lr`, `--batch`, `--limit` (rows per split, 0 = all), `--device`,
`--out` (`.pt` file), `--onnx` (also export an ONNX file).
