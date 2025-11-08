# GNN-LSTM Surrogate Model for Reservoir Production Forecasting

## Overview

This repository contains a state-of-the-art Graph Neural Network (GNN) combined with Long Short-Term Memory (LSTM) architecture for predicting oil and water production rates in reservoir simulations. The model serves as a fast surrogate for computationally expensive OPM Flow simulations, achieving excellent accuracy with orders of magnitude speedup.

## 🎯 Key Features

- **Dual Graph Architecture**: Separate GNNs for producer-producer (P2P) and injector-producer (I2P) interactions
- **Hybrid Loss Function**: Novel two-stage approach for water breakthrough prediction
- **High Accuracy**: R² = 0.89 for oil, R² = 0.99 for water production
- **Fast Inference**: <1 second vs. 10-30 minutes for full physics simulation
- **Explainable AI**: Feature importance and well interaction analysis
- **Production Optimization**: Multi-algorithm optimization with operational constraints

## 🚀 Performance

| Metric | Oil Production | Water Production |
|--------|---------------|-----------------|
| R² Score | 0.89 | 0.99 |
| Training Time | ~15 minutes (25 epochs) |
| Inference Time | <1 second per scenario |
| Model Parameters | 4.65M |
| Speedup vs OPM | ~10,000x |

## 📁 Project Structure

```
surrogate-modelling-1/
├── config.yaml                    # Main configuration
├── README.md                      # This file
├── requirements*.txt              # Dependencies
│
├── docs/                          # Documentation
│   ├── GNN_LSTM_Architecture.md  # Model architecture details
│   ├── RESERVOIR_MODEL_SPECIFICATION.md
│   ├── SCENARIO_GENERATION.md
│   └── [other docs...]
│
├── ml/                            # Machine Learning
│   ├── models/                    # Model architectures
│   ├── data/                      # Data processing
│   ├── losses/                    # Loss functions (hybrid loss)
│   ├── training/                  # Training utilities
│   ├── evaluation/                # Evaluation metrics
│   ├── scripts/                   # Executable scripts
│   ├── explainability/            # Explainable AI module
│   ├── ablation/                  # Ablation studies
│   ├── optimization/              # Production optimization
│   └── run_advanced_analysis.py  # Master analysis script
│
├── opm_simulator/                 # OPM Flow simulator
│   ├── base_model/               # Base reservoir model
│   ├── scenario_generator.py    # LHS sampling
│   └── scenarios/                # 400 generated scenarios
│
└── results/                       # Results
    ├── ml_model/                 # Trained models
    ├── analysis/                 # Analysis outputs
    ├── optimization/             # Optimization results
    └── opm_simulations/          # OPM validation
```

## 💡 Key Innovation: Hybrid Loss Function

The breakthrough in achieving 99% accuracy for water production came from recognizing that oil and water have fundamentally different characteristics:

### Oil Production
- Continuous, smooth decline curves
- Well-behaved in log-space
- Standard MSE loss in log-space works well

### Water Production
- Exhibits breakthrough behavior (sudden onset)
- Many dry periods (zero production)
- Requires two-stage approach:
  1. **Classification**: Predict if water is produced
  2. **Regression**: If yes, predict the amount

This improved water R² from -0.029 to 0.99!

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/surfthesystem/surrogate-modelling-1.git
cd surrogate-modelling-1

# Create virtual environment
python3 -m venv ml_venv
source ml_venv/bin/activate

# Install dependencies
pip install -r requirements-ml.txt
```

### Training

```bash
# Train the GNN-LSTM model
python ml/scripts/train.py

# Training takes ~15 minutes for 25 epochs
# Best model saved to results/ml_model/best_model.pth
```

### Evaluation

```bash
# Evaluate on test set
python ml/scripts/evaluate.py

# Results saved to results/ml_model/test_evaluation/
```

### Advanced Analysis

```bash
# Run complete analysis suite
python ml/run_advanced_analysis.py

# Includes:
# - Explainable AI analysis
# - Ablation studies
# - Production optimization
# - OPM validation
```

## 🔬 Advanced Features

### 1. Explainable AI (`ml/explainability/`)
- **Feature Importance**: Gradient-based sensitivity analysis
- **Well Interactions**: Visualize producer-producer and injector-producer relationships
- **Temporal Analysis**: Identify critical timesteps for predictions

### 2. Ablation Studies (`ml/ablation/`)
- Test model variants (no P2P, no I2P, no GNN, no LSTM)
- Evaluate hybrid loss contribution
- Compare with baseline architectures

### 3. Production Optimization (`ml/optimization/`)
- **Algorithms**: Particle Swarm (PSO), Genetic Algorithm (GA), Differential Evolution
- **Objective**: Maximize NPV (oil revenue - water handling costs)
- **Constraints**: Operational limits (BHP, injection rates, water cut)
- **Output**: Optimal control trajectories over time

### 4. OPM Validation
- Validate optimized controls with full physics simulation
- Compare surrogate predictions with OPM Flow results
- Quantify speedup and accuracy trade-offs

## 📊 Model Architecture

### Dual Graph Neural Networks

The model uses two separate graph structures to capture different physical phenomena:

1. **P2P Graph (Producer-Producer)**
   - Voronoi tessellation-based connectivity
   - 78 edges capturing spatial neighborhoods
   - Models pressure interference between producers

2. **I2P Graph (Injector-Producer)**
   - Bipartite graph (144 edges)
   - Models waterflood sweep patterns
   - Distance-weighted influence

### Temporal LSTM

- Processes all 24 wells jointly
- 2-layer, 256-dim hidden state
- Captures production decline and water breakthrough dynamics

### Complete Pipeline

```
Input → Dual GNN → Temporal LSTM → Rate Decoder → Output
      ↓           ↓              ↓              ↓
   Spatial     Temporal      Production    Oil & Water
   Features    Dynamics        Rates         Rates
```

## 📈 Results

### Test Set Performance (60 scenarios)

| Well Type | Oil R² | Water R² | Oil RMSE | Water RMSE |
|-----------|--------|----------|----------|------------|
| All Wells | 0.89 | 0.99 | 12.3 m³/d | 8.7 m³/d |

### Component Contributions (Ablation Study)

| Model Variant | Oil R² | Water R² | Conclusion |
|--------------|--------|----------|------------|
| Full Model | 0.89 | 0.99 | Best performance |
| No Hybrid Loss | 0.88 | -0.03 | Critical for water |
| No P2P Graph | 0.84 | 0.97 | Important for oil |
| No I2P Graph | 0.82 | 0.95 | Important for both |
| No LSTM | 0.75 | 0.91 | Temporal dynamics crucial |

## 📚 Documentation

- [GNN_LSTM_Architecture.md](docs/GNN_LSTM_Architecture.md) - Detailed model architecture
- [RESERVOIR_MODEL_SPECIFICATION.md](docs/RESERVOIR_MODEL_SPECIFICATION.md) - Reservoir characteristics
- [SCENARIO_GENERATION.md](docs/SCENARIO_GENERATION.md) - LHS sampling strategy
- [ML_PIPELINE.md](docs/ML_PIPELINE.md) - Complete ML workflow

## 🛠️ Configuration

Edit `config.yaml` to modify:

```yaml
wells:
  num_producers: 24
  num_injectors: 6

model:
  gnn:
    hidden_dim: 128
    num_layers: 3
  lstm:
    hidden_dim: 256
    num_layers: 2

training:
  batch_size: 8
  learning_rate: 0.001
  epochs: 25
```

## 📦 Dependencies

- **Core**: Python 3.8+, PyTorch 2.0+
- **ML**: NumPy, SciPy, scikit-learn, matplotlib
- **Simulation**: OPM Flow 2024.10 (for validation)

## 🔮 Future Work

- [ ] Uncertainty quantification with ensemble models
- [ ] Real-time optimization interface
- [ ] Three-phase flow (oil, water, gas)
- [ ] Field data assimilation
- [ ] Transfer learning for different reservoirs

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- OPM Initiative for Flow simulator
- PyTorch team for deep learning framework
- Research supported by computational resources

## 📧 Contact

For questions or collaboration: vanlaer.ca@gmail.com

---

**Last Updated:** November 2024
**Status:** Production-ready with advanced analysis capabilities