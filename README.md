# Radar-Based Snow Load and Layer Detection on Roofs

Master's thesis project — Hochschule Heilbronn (HHN)

A 1D U-Net semantic segmentation model that interprets radar reflections to detect snow layers, classify materials, estimate thickness, and calculate structural load on flat roofs.

## Overview

- **Model**: 1D U-Net (~656K parameters)
- **Classes**: Air, Fresh Snow, Compacted Snow, Wet Snow, Ice, Roof
- **Training Data**: 10,000 physics-based synthetic radar traces
- **Validation**: NASA SnowEx17 GPR dataset (2M+ measurements)

## Project Structure

```
├── src/
│   ├── data_loader.py           # SnowEx17 data loading
│   ├── synthetic_generator.py   # Synthetic data generation
│   ├── model.py                 # 1D U-Net architecture
│   ├── training.py              # Training pipeline
│   └── evaluation.py            # Evaluation and inference
├── notebooks/                   # Jupyter notebooks for analysis
├── data/
│   ├── processed/               # CSV ground truth
│   └── synthetic/               # Generated training data
├── checkpoints/                 # Saved model weights
├── results/                     # Metrics and outputs
├── figures/                     # Visualization outputs
├── main.py                      # Complete pipeline script
└── requirements.txt
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Usage

Run the complete pipeline (data generation, training, evaluation, figures):

```bash
python main.py
```

## Results

| Metric   | Value  |
|----------|--------|
| Accuracy | 76.4%  |
| Mean IoU | 62.4%  |
| MAE      | 3.7 cm |
| R²       | 0.88   |
| MAPE     | 5.8%   |

## Data

Real-world validation uses NASA's SnowEx17 GPR Version 2 CSV dataset:
- **DOI**: 10.5067/G21LGCNLFSC5
- **Source**: [NSIDC](https://nsidc.org/data/SNEX17_GPR)
- **Citation**: McGrath et al. (2018)

## Requirements

- Python 3.8+
- PyTorch 1.10+
- NumPy, Pandas, SciPy, Matplotlib

### By, Raunak Sadhwani (2026)
