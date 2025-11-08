# Project Structure

## Overview
This project implements a GNN-LSTM surrogate model for reservoir production forecasting, achieving ~10,000x speedup over traditional reservoir simulators while maintaining high accuracy (Oil R² = 0.885, Water R² = 0.987).

## Directory Structure

```
surrogate-modelling-1/
├── ml/                                 # Machine Learning Components
│   ├── models/                         # Model Architecture
│   │   ├── gnn_lstm_surrogate.py      # Main GNN-LSTM model with hybrid loss
│   │   └── lstm_temporal.py           # LSTM temporal encoder module
│   ├── data/                          # Data Management
│   │   ├── preprocessed/              # Preprocessed graph data
│   │   │   ├── graph_data.npz         # P2P and I2P edge indices
│   │   │   └── well_locations.csv     # Well coordinates
│   │   └── dataset.py                 # PyTorch dataset classes
│   ├── training/                      # Training Infrastructure
│   │   ├── train_gnn_lstm.py         # Main training script
│   │   └── config.yaml               # Training configuration
│   └── utils/                         # Utilities
│       └── visualization.py           # Plotting helper functions
│
├── opm/                               # OPM Flow Simulation
│   ├── scenarios/                     # Generated LHS scenarios (400 total)
│   │   └── scenario_XXXX/            # Individual scenario folders
│   │       ├── scenario_XXXX.npz     # Simulation results (rates, BHP)
│   │       ├── CARBONATE.DATA        # OPM deck file
│   │       └── ...                   # Other simulation files
│   ├── base_model/                    # Base reservoir model
│   │   ├── CARBONATE.DATA            # Base OPM deck
│   │   ├── CARBONATE.GRDECL          # Grid file
│   │   └── ...                       # Other reservoir files
│   └── scripts/                       # OPM utilities
│       ├── generate_lhs_scenarios.py  # Latin Hypercube sampling
│       ├── create_enhanced_static_model.py  # Reservoir model generator
│       └── analyze_scenarios.py       # Scenario analysis tools
│
├── results/                           # Final Visualizations
│   ├── opm_analysis/                  # OPM Simulation Results
│   │   ├── scenario_statistics.png    # 3x3 comprehensive statistics
│   │   └── reservoir_maps.png         # Pressure & saturation maps
│   ├── surrogate_analysis/            # Surrogate Model Results
│   │   ├── training_curves.png        # Loss curves and R² evolution
│   │   ├── test_examples_6panel.png   # Test set predictions
│   │   ├── production_envelopes.png   # P10-P90 uncertainty ranges
│   │   └── dual_graph_architecture.png # Model architecture visualization
│   └── RESULTS_SUMMARY.json           # Project summary and metrics
│
├── docs/                              # Documentation
│   ├── GNN_LSTM_Architecture.md       # Model architecture details
│   ├── RESERVOIR_MODEL_SPECIFICATION.md # Reservoir specifications
│   ├── SCENARIO_GENERATION.md         # LHS scenario generation guide
│   └── archived/                      # Legacy documentation
│
├── legacy_impes/                      # Legacy IMPES implementation
│   └── ...                            # Original IMPES solver code
│
├── generate_all_results.py            # Master visualization script
├── requirements.txt                   # Python dependencies
└── ml_venv/                          # Python virtual environment
```

## Key Components

### Machine Learning Pipeline
1. **Data Preparation**: Load 400 LHS scenarios from NPZ files
2. **Graph Construction**: Build P2P (78 edges) and I2P (144 edges) graphs
3. **Model Architecture**: Dual-graph GNN + LSTM with hybrid loss function
4. **Training**: 23 epochs, ~15 minutes, 4.65M parameters
5. **Evaluation**: Test on held-out scenarios with R² metrics

### OPM Simulation Pipeline
1. **Base Model Creation**: Generate carbonate reservoir with heterogeneous properties
2. **LHS Sampling**: Create 400 diverse scenarios varying 7 parameters
3. **Simulation**: Run OPM Flow for each scenario (~2.5 hours per scenario)
4. **Data Extraction**: Extract rates and BHP data to NPZ format

### Visualization Pipeline
Run `generate_all_results.py` to create all final visualizations:
- OPM scenario statistics and reservoir maps
- Surrogate training curves and test examples
- Production envelopes and architecture diagrams

## File Formats

### NPZ Files (Scenario Data)
```python
{
    'well_oil_rate_stb': (T, 24),    # Oil rates in STB/day
    'well_water_rate_stb': (T, 24),  # Water rates in STB/day
    'well_bhp': (T, 24),             # Bottom-hole pressure in bara
    'parameters': dict                # Scenario parameters
}
```

### Graph Data (graph_data.npz)
```python
{
    'edge_index_p2p': (2, 78),       # Producer-Producer edges
    'edge_index_i2p': (2, 144)       # Injector-Producer edges
}
```

## Model Performance

| Metric | Value |
|--------|-------|
| Oil R² | 0.885 |
| Water R² | 0.987 |
| Training Time | ~15 minutes |
| Inference Speedup | ~10,000x |
| Parameters | 4.65M |

## Key Innovation

The hybrid loss function improved water production prediction dramatically:
- **Classification Loss**: Detects water breakthrough timing
- **Regression Loss**: Predicts production rates accurately
- **Result**: Water R² improved from -0.029 to 0.987

## Quick Start

### Generate All Results
```bash
python generate_all_results.py
```

### Train Model
```bash
cd ml/training
python train_gnn_lstm.py
```

### Generate New Scenarios
```bash
cd opm/scripts
python generate_lhs_scenarios.py
```

## Dependencies

See `requirements.txt` for full list. Key packages:
- PyTorch 2.0+
- PyTorch Geometric
- NumPy, Pandas, Matplotlib
- Seaborn, Scikit-learn

## Notes

- All results use SI units (m³) converted from OPM's STB format
- Scenarios have varying timestep lengths; visualizations handle this gracefully
- Model trained on 320 scenarios, tested on 80 scenarios (80/20 split)
- Virtual environment (`ml_venv/`) included for reproducibility
