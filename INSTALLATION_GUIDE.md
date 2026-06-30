# Installation Guide

## Requirements

- Python 3.9+
- 4GB RAM minimum
- GPU is not required for the dashboard

## 1. Run the Dashboard

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal. The dashboard automatically loads JSON files from `results/`.

## 2. Result File Format

Each experiment is a JSON file in `results/`, for example `EXP_ViT_ASL_CBAM_results.json`:

```json
{
  "exp_name": "ViT + CBAM + STGAN",
  "exp_id": "EXP_ViT_ASL_CBAM",
  "config": { "model": "ViT", "augmentation": "STGAN", "attention": "CBAM" },
  "metrics": {
    "accuracy": 0.0,
    "macro_f1": 0.0,
    "macro_auc": 0.0,
    "confusion_matrix": [[ ]],
    "per_class": {
      "akiec": { "precision": 0.0, "recall": 0.0, "f1": 0.0, "auc": 0.0, "support": 0 }
    }
  },
  "history_s1": [{ "epoch": 1, "train_loss": 0.0, "val_loss": 0.0 }],
  "history_s2": [{ "epoch": 1, "train_loss": 0.0, "val_loss": 0.0 }]
}
```

## 3. Retraining Models (Google Colab)

Model weights are not included in this repo. To regenerate them:

1. Open the relevant notebook from `training/` on Google Colab.
2. Runtime → Change runtime type → GPU.
3. Upload the HAM10000 dataset (link/instructions inside the notebook).
4. Run all cells. Each notebook trains in two stages (frozen backbone → fine-tune).
5. The notebook exports a results JSON — place it in `results/`.

| Notebook | Model |
|---|---|
| 01_Baseline_ResNet50V2_224x224.ipynb | ResNet50V2 baseline |
| 02_STGAN_224x224.ipynb | STGAN pipeline |
| Protocol_B.ipynb | Protocol B experiment |
| Protocol_B_ViT.ipynb | Protocol B ViT experiment |

## 4. Live Inference

Inference notebooks are not required for the dashboard.

## 5. Configuration

Change port / enable public link in `app.py`:

```python
demo.launch(server_port=8080, share=True)
```

## 6. Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: gradio` | `pip install -r requirements.txt` |
| Port 7860 in use | Change `server_port` in `app.py`, or kill the process using it |
| No experiment found | Check that JSON files exist in `results/` |
| Dashboard loads but blank | Clear `~/.gradio/` cache and restart |