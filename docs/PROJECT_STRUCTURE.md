# Project Structure - Final Clean Version

## Directory Overview

```
surrogate-modelling-1/
├── opm_simulator/                     # OPM Flow reservoir simulation
│   ├── scripts/                       # Core workflow scripts (8 files)
│   ├── enhanced_carbonate_model_optimized/  # Static reservoir model
│   ├── simulation_results/            # 400 OPM simulation outputs (~15 GB)
│   │   ├── SCENARIO_0001/            # Each has: UNSMRY, EGRID, INIT, etc.
│   │   ├── ...
│   │   └── SCENARIO_0400/
│   ├── opm_decks/                     # 400 Eclipse DATA files
│   ├── scenarios/                     # 400 JSON control files
│   ├── simulation_logs.tar.gz         # Compressed logs (saves space)
│   ├── well_locations.csv             # 24 producers + 6 injectors
│   └── enhanced_reservoir_config.yaml # Reservoir configuration
│
├── ml/                                # Machine learning pipeline
│   ├── models/                        # Neural network architectures
│   │   ├── gnn.py                    # Dual GNN encoders (P2P + I2P)
│   │   ├── lstm.py                   # Well-aware LSTM
│   │   ├── surrogate.py              # Complete GNN-LSTM model
│   │   └── losses.py                 # Custom loss functions
│   ├── data/                          # Data processing
│   │   ├── graph_builder.py          # Voronoi + bipartite graphs
│   │   ├── simple_dataset.py         # PyTorch dataset with padding
│   │   ├── preprocessing.py          # Data normalizers
│   │   └── normalizers.py            # Normalization utilities
│   ├── scripts/                       # Execution scripts (6 files)
│   │   ├── convert_opm_to_npz.py     # Extract well rates from UNSMRY
│   │   ├── create_well_locations_csv.py  # Generate well coordinates
│   │   ├── preprocess_all.py         # Build graph connectivity
│   │   ├── train.py                  # Train GNN-LSTM
│   │   ├── evaluate.py               # Model evaluation
│   │   └── train_distributed.py      # Multi-GPU training
│   ├── training/                      # Training infrastructure
│   │   ├── trainer.py                # Training loop logic
│   │   └── config.yaml               # Hyperparameters (24 prod, 6 inj)
│   ├── ml_data/                       # Datasets
│   │   ├── npz_scenarios/            # 400 converted NPZ files (~100 MB)
│   │   └── preprocessed/             # Graph data (P2P: 78 edges, I2P: 144)
│   ├── results/                       # Training outputs
│   │   └── gnn_lstm_400scenarios/    # Current training run
│   └── utils/                         # Helper functions
│
├── docs/                              # Documentation
│   ├── GNN_LSTM_Architecture.md      # 26-page detailed architecture doc
│   ├── RESERVOIR_MODEL_SPECIFICATION.md  # Complete reservoir model specification
│   ├── ML_PIPELINE.md                # ML workflow guide
│   ├── OPM_SIMULATOR.md              # Simulation guide
│   └── COMPLETE_PROJECT_GUIDE.md     # Full project overview
│
├── results/                           # Experiment results
│   └── ml_experiments/
│       └── gnn_lstm_400scenarios/    # GNN-LSTM training outputs
│
├── ml_venv/                           # Python virtual environment
├── README.md                          # Main project documentation
├── requirements-ml.txt                # ML dependencies
├── requirements-simulator.txt         # OPM dependencies
└── requirements.txt                   # Combined requirements
```

## File Counts

- **OPM Scripts**: 8 core workflow scripts
- **ML Scripts**: 6 execution scripts
- **Simulation Results**: 400 complete OPM runs (~15 GB)
- **NPZ Data**: 400 converted scenarios (~100 MB)
- **Documentation**: 5 comprehensive guides
- **Model Code**: 4 neural network modules

## Key Components

### OPM Simulator Scripts

1. `create_static_model_24wells.py` - Generate heterogeneous reservoir
2. `generate_scenarios.py` - Latin Hypercube Sampling (400 scenarios)
3. `generate_all_decks.py` - Create Eclipse DATA files
4. `opm_simulator_wrapper.py` - Run OPM Flow simulations
5. `visualize_results.py` - Generate pressure/saturation maps
6. `opm_deck_generator.py` - Deck file utilities
7. `opm_deck_generator_scenarios.py` - Scenario-specific decks
8. `create_static_model_24wells.py` - Reservoir model generation

### ML Pipeline Scripts

1. `convert_opm_to_npz.py` - Extract well rates from UNSMRY files
2. `create_well_locations_csv.py` - Generate well coordinate CSV
3. `preprocess_all.py` - Build graph connectivity (Voronoi + bipartite)
4. `train.py` - Train GNN-LSTM model
5. `evaluate.py` - Model evaluation and metrics
6. `train_distributed.py` - Multi-GPU training support

### Neural Network Models

1. **gnn.py** - Dual GNN encoders
   - EnhancedGNN for P2P (Producer-Producer Voronoi graph)
   - EnhancedGNN for I2P (Injector-Producer bipartite graph)
   - DualGraphGNN wrapper with fusion

2. **lstm.py** - Temporal modeling
   - WellAwareLSTM (processes all 24 producers jointly)
   - Input: 3072-dim (24 × 128)
   - Output: 256-dim hidden states

3. **surrogate.py** - Complete model
   - Combines Dual GNN + LSTM + Rate Decoder
   - 4.65M parameters total
   - Outputs: Oil + water rates for 24 producers

4. **losses.py** - Custom loss functions
   - Weighted MSE for oil vs water rates
   - Physics-informed constraints

## Data Flow

```
OPM Flow Simulations (400 runs)
    ↓
UNSMRY files (well rates, pressure, saturation)
    ↓
convert_opm_to_npz.py
    ↓
NPZ files (400 × ~250 KB = 100 MB)
    ↓
preprocess_all.py
    ↓
Graph data (78 P2P + 144 I2P edges)
    ↓
train.py (GNN-LSTM)
    ↓
Trained model (4.65M parameters)
```

## Storage Usage

- Simulation results: ~15 GB
- NPZ datasets: ~100 MB
- Visualization plots: ~1.5 GB (2400 plots)
- Trained models: ~50 MB per checkpoint
- Documentation: <1 MB

## Clean Project

✅ No legacy code (IMPES removed)
✅ No test directories
✅ No old images/PDFs in root
✅ No archives
✅ Only essential GNN-LSTM work
✅ Well-organized directory structure
✅ Comprehensive documentation

---

**Last Updated**: November 2025
**Status**: GNN-LSTM training in progress (4.65M parameters, 400 scenarios)
