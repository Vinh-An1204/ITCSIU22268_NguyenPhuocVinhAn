# Skin Lesion Classification Dashboard

An interactive Gradio dashboard for comparing skin lesion classification experiments on the HAM10000 dataset.

## Overview

The app loads experiment result JSON files from `results/` and shows:
- experiment comparison tables
- macro radar charts
- normalized confusion matrices
- stage 1 and stage 2 loss curves

## Project Structure

```
.
├── app.py
├── config.py
├── visuals.py
├── results/
├── training/
├── inference/
├── README.md
├── INSTALLATION_GUIDE.md
└── .gitignore
```

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7861 or the local Gradio URL shown in the terminal.

## Training Notebooks

The `training/` folder contains the experiment notebooks used to generate the result files. They are kept in the repository for reference and reproducibility.

## Notes

- Model weights are intentionally not tracked in Git.
- Raw datasets are not included in this repository.
- Keep new experiment outputs in `results/` as JSON files.