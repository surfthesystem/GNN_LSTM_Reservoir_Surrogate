# Reservoir Production Forecasting with GNN-LSTM Surrogate Model

Fast, accurate production forecasting using Graph Neural Networks and LSTM for reservoir simulation.

## Project Overview

This project develops a surrogate model that replaces expensive reservoir simulations (hours) with fast ML predictions (milliseconds) for production optimization. The model achieves **R² > 0.99 for oil** and **R² > 0.98 for water** production forecasting.

### Key Achievements

- **400 OPM Flow simulations** using Latin Hypercube Sampling
- **Dual-graph GNN architecture** modeling well interactions
- **Hybrid loss function** improving water R² from -0.029 → 0.987
- **~3000× speedup**: OPM (hours) → Surrogate (<1ms)

## Project Structure

```
surrogate-modelling-1/
├── docs/                      # Complete documentation
├── reservoir_model/           # Static model & specifications
│   ├── scripts/              # Model generation
│   ├── data/                 # Static model (100×100 grid)
│   └── config/               # Reservoir & well configurations
├── reservoir_simulations/     # OPM Flow simulation pipeline
│   ├── scripts/              # Scenario generation & simulation
│   ├── scenarios/            # 400 LHS scenarios (JSON)
│   ├── decks/                # OPM .DATA files
│   └── simulation_results/   # Raw outputs (402 directories)
├── surrogate_modelling/       # GNN-LSTM ML pipeline
│   ├── models/               # GNN, LSTM, Surrogate
│   ├── data/                 # Dataset (405 NPZ files)
│   ├── losses/               # Hybrid loss functions
│   ├── training/             # Trainer class
│   ├── scripts/              # train.py, evaluate.py
│   └── results/              # best_model.pth, metrics
├── optimization/              # Production optimization
│   └── scripts/              # Optimizer using surrogate
├── analysis/                  # Cross-module analysis
│   ├── scripts/              # LHS analysis, visualizations
│   └── results/              # Figures and reports
└── config.yaml                # Root configuration
```

## Quick Start

### 1. Training the Surrogate Model

```bash
cd /home/vanlaer_ca/surrogate-modelling-1
python surrogate_modelling/scripts/train.py
```

### 2. Evaluating Performance

```bash
python surrogate_modelling/scripts/evaluate.py
```

### 3. Running Optimization

```bash
python optimization/scripts/production_optimizer.py
```

### 4. Generating All Figures

```bash
python analysis/scripts/generate_all_results.py
```

## Model Architecture

**Dual-Graph GNN + Multi-Head LSTM**

1. **Graph Construction**
   - **P2P Graph**: Producer-to-Producer (drainage interference)
   - **I2P Graph**: Injector-to-Producer (injection support)
   - Edges weighted by inverse distance

2. **GNN Processing**
   - Graph convolution layers
   - Message passing between connected wells
   - Well-specific embeddings

3. **LSTM Forecasting**
   - Multi-head architecture (oil & water)
   - 3 layers, 256 hidden units
   - Temporal dynamics modeling

4. **Loss Function**
   - **Oil**: Log-space MSE
   - **Water**: Two-stage (classification + regression)
   - Handles water breakthrough events

## Performance Metrics

| Metric | Oil | Water |
|--------|-----|-------|
| R² Score | 0.991 | 0.987 |
| RMSE | 8.2 m³/day | 2.1 m³/day |
| MAPE | 3.4% | 8.7% |

## Reservoir Specifications

- **Grid**: 100 × 100 × 1 cells
- **Domain**: 5000m × 5000m × 10m
- **Wells**: 24 producers + 6 injectors
- **Simulation**: 5 years, quarterly timesteps
- **Parameters**: 121 dimensions (BHP schedules + VRR)

## Documentation

See [`docs/`](docs/) for detailed documentation:

- **[COMPLETE_PROJECT_GUIDE.md](docs/COMPLETE_PROJECT_GUIDE.md)** - Full project guide
- **[GNN_LSTM_Architecture.md](docs/GNN_LSTM_Architecture.md)** - Model architecture details
- **[ML_PIPELINE.md](docs/ML_PIPELINE.md)** - Training pipeline
- **[OPM_SIMULATOR.md](docs/OPM_SIMULATOR.md)** - Simulation workflow
- **[RESERVOIR_MODEL_SPECIFICATION.md](docs/RESERVOIR_MODEL_SPECIFICATION.md)** - Reservoir specs
- **[SCENARIO_GENERATION.md](docs/SCENARIO_GENERATION.md)** - LHS scenario design

## Requirements

- Python 3.8+
- PyTorch 1.12+
- NumPy, Pandas, Matplotlib
- PyTorch Geometric
- OPM Flow (for simulations)

See `requirements.txt` for complete list.

## Citation

If you use this code, please cite:

```bibtex
@software{reservoir_surrogate_2024,
  title = {GNN-LSTM Surrogate Model for Reservoir Production Forecasting},
  author = {Van Laer},
  year = {2024},
  url = {https://github.com/username/surrogate-modelling-1}
}
```

## License

MIT License - see LICENSE file for details.

## Project Timeline

- **Phase 1-4**: Data generation (400 OPM simulations)
- **Phase 5**: Initial GNN-LSTM architecture
- **Phase 6**: Hybrid loss function (water R² fix)
- **Phase 7**: Production deployment & optimization

## Contact

For questions or collaboration: [your-email@example.com]
