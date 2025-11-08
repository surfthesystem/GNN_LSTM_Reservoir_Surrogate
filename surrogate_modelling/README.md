# Surrogate Modelling

GNN-LSTM machine learning pipeline for fast production forecasting.

## Structure

```
surrogate_modelling/
├── models/          # GNN, LSTM, and combined surrogate models
├── data/            # Dataset classes and preprocessed data (405 NPZ scenarios)
│   └── static_model.npz  # Optimized carbonate reservoir (24P+6I wells)
├── losses/          # Loss functions (hybrid oil-water loss)
├── training/        # Trainer class and config
├── evaluation/      # Model evaluation and metrics
├── scripts/         # Train, evaluate, preprocess scripts
├── explainability/  # XAI tools (SHAP, attention visualization)
├── ablation/        # Ablation study tools
├── utils/           # Helper functions
└── results/         # Trained models, metrics, figures
```

**Note**: The static_model.npz file is the **optimized carbonate model** from [`reservoir_model/data/enhanced_carbonate_model_optimized/`](../reservoir_model/data/enhanced_carbonate_model_optimized/). This ensures the ML pipeline trains on the same geology used by OPM simulations (mean perm: 128.7 mD, mean porosity: 0.195).

## Architecture

**Dual-Graph GNN + Multi-Head LSTM**

1. **GNN**: Models well interactions
   - Producer-to-Producer (P2P) graph: Drainage interference
   - Injector-to-Producer (I2P) graph: Injection support

2. **LSTM**: Captures temporal dynamics
   - Multi-head architecture for oil and water
   - 3 layers, 256 hidden units

## Key Features

- **Hybrid loss function**: Two-stage water prediction (classification + regression)
- **Log-space oil prediction**: For relative error focus
- **Data leakage fixes**: Separate train/test statistics
- **Production model**: `results/models/best_model.pth`

## Training

```bash
cd /home/vanlaer_ca/surrogate-modelling-1
python surrogate_modelling/scripts/train.py
```

## Performance

- **Oil R²**: 0.991
- **Water R²**: 0.987 (improved from -0.029 with hybrid loss)
- **Training time**: ~2 hours on GPU
- **Inference**: <1ms per scenario

## Usage

```python
from surrogate_modelling.models.surrogate import GNN_LSTM_Surrogate
from surrogate_modelling.losses.loss_functions import CombinedHybridLoss

# Load model
model = GNN_LSTM_Surrogate(...)
model.load_state_dict(torch.load('results/models/best_model.pth'))

# Predict
predictions = model(batch)
```
