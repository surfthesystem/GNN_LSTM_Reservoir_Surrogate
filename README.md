# Reservoir Production Surrogate Model

A Graph Neural Network + LSTM surrogate model for fast reservoir production forecasting, achieving **89% accuracy for oil** and **99% accuracy for water** predictions.

## 🎯 Overview

This project develops a fast, accurate surrogate model for reservoir simulation that:
- Combines **Graph Neural Networks** (spatial relationships) + **LSTM** (temporal dynamics)
- Trains on 400 heterogeneous reservoir simulations from OPM Flow
- Achieves **~10,000x speedup** vs. full physics simulation
- **Key Innovation**: Hybrid loss function that handles oil and water production differently

## 🚀 Key Breakthrough

The model solves the challenging water prediction problem through a novel hybrid loss approach:
- **Oil production**: Log-space MSE loss (smooth decline curves)
- **Water production**: Two-stage classification + regression (breakthrough behavior)

This improved water R² from -0.029 to 0.99!

## 📊 Performance

| Metric | Oil | Water |
|--------|-----|-------|
| R² Score | 0.89 | 0.99 |
| Training Time | ~30 min | |
| Inference Time | <1 ms per scenario | |

## Quick Start

### Installation

```bash
# Create Python environment
python3 -m venv ml_venv
source ml_venv/bin/activate

# Install dependencies
pip install torch numpy scikit-learn tqdm matplotlib
```

### Training

```bash
cd surrogate-modelling-1
python ml/scripts/train.py
```

### Evaluation

```bash
python ml/scripts/evaluate_phase6.py
```

---

## Project Structure

```
surrogate-modelling-1/
│
├── opm_simulator/                     # Reservoir simulation
│   ├── scripts/                       # Core workflow
│   │   ├── create_static_model_24wells.py    # Generate reservoir
│   │   ├── generate_scenarios.py              # LHS sampling
│   │   ├── opm_simulator_wrapper.py           # Run simulations
│   │   └── visualize_results.py               # Plot results
│   ├── enhanced_carbonate_model_optimized/    # Static model
│   ├── simulation_results/            # 400 OPM runs (UNSMRY, EGRID, etc.)
│   ├── visualization_results/         # 2400 plots
│   ├── simulation_logs.tar.gz         # Compressed logs
│   └── well_locations.csv             # 24 prod + 6 inj wells
│
├── ml/                                # Machine learning
│   ├── models/                        # Neural networks
│   │   ├── gnn.py                    # Dual GNN encoders
│   │   ├── lstm.py                   # Well-aware LSTM
│   │   └── surrogate.py              # Complete model
│   ├── data/                          # Data processing
│   │   ├── graph_builder.py          # Voronoi + bipartite graphs
│   │   ├── simple_dataset.py         # PyTorch dataset
│   │   └── preprocessing.py          # Normalizers
│   ├── scripts/                       # Execution
│   │   ├── convert_opm_to_npz.py     # Extract well rates
│   │   ├── preprocess_all.py         # Build graphs
│   │   ├── train.py                  # Training loop
│   │   └── evaluate.py               # Model evaluation
│   ├── training/                      # Training infrastructure
│   │   ├── trainer.py                # Training logic
│   │   └── config.yaml               # Hyperparameters
│   ├── ml_data/                       # Datasets
│   │   ├── npz_scenarios/            # Converted NPZ files
│   │   └── preprocessed/             # Graph data
│   └── results/                       # Outputs
│       └── gnn_lstm_400scenarios/    # Model checkpoints
│
└── docs/                              # Documentation
    ├── GNN_LSTM_Architecture.md       # Detailed architecture (26 pages)
    ├── ML_PIPELINE.md                 # ML workflow
    ├── OPM_SIMULATOR.md               # Simulation guide
    └── COMPLETE_PROJECT_GUIDE.md      # Full overview
```

---

## Workflow

### 1. Reservoir Generation

```bash
cd opm_simulator/scripts
python create_static_model_24wells.py
```

**Creates:**
- 200m × 200m × 20m heterogeneous carbonate
- Log-normal permeability distribution
- 24 producers + 6 injectors (optimized placement)

### 2. Scenario Generation

```bash
python generate_scenarios.py --num-scenarios 400
```

**Latin Hypercube Sampling:**
- Injector rates: 200-500 m³/day
- Producer BHPs: 100-250 bar
- 20 control periods over 10 years

### 3. OPM Flow Simulations

```bash
python opm_simulator_wrapper.py --parallel --num-workers 20
```

**Output:** 400 complete simulation results (~15 GB)

### 4. Visualization

```bash
python visualize_results.py --all-scenarios
```

**Generates:** 2400 plots (pressure/saturation maps + injection rates)

### 5. Data Preprocessing

```bash
cd ../../ml/scripts
python convert_opm_to_npz.py
python preprocess_all.py
```

**Creates:**
- Well rate time series (NPZ format)
- Graph connectivity:
  - **P2P:** 78 Voronoi edges (producer-producer)
  - **I2P:** 144 bipartite edges (injector-producer)

### 6. GNN-LSTM Training

```bash
python train.py --exp_name gnn_lstm_400scenarios --epochs 100 --batch_size 8
```

**Training:** ~25-30 hours (CPU), produces 4.65M parameter model

---

## Model Architecture

### Dual Graph Neural Networks

**Why dual graphs?**
Waterflooding physics involves two spatial phenomena:
1. **Producer competition** (P2P): Wells compete for reservoir pressure
2. **Injector support** (I2P): Injectors sweep oil toward producers

**P2P Graph (Voronoi):**
- 78 edges connecting spatial neighbors
- Captures natural flow paths
- 3.2 average edges per producer

**I2P Graph (Bipartite):**
- 144 edges (full connectivity: 6 inj × 24 prod)
- Model learns which connections matter
- Distance-weighted through edge features

### Temporal LSTM

- Processes all 24 producers jointly (3072-dim input)
- 2-layer, 256-dim hidden state
- Captures depletion dynamics and water breakthrough

### Complete Pipeline

```
Input (per timestep):
  Producer features: (24 wells, 10 features)
  Injector features: (6 wells, 8 features)
  Edge features: (222 edges total, 10 features each)

↓ Dual GNN Encoding (per timestep)

  P2P GNN → (24, 128)
  I2P GNN → (24, 128)
  Fusion  → (24, 128) combined spatial embedding

↓ Stack across time → (T=31, 24, 128)

↓ LSTM Temporal Encoding

  Flatten: (T, 3072)
  LSTM:    (T, 256) hidden states

↓ Rate Decoder

Output:
  Oil rates:   (T, 24 producers)
  Water rates: (T, 24 producers)
```

**Total parameters:** 4.65 million

**Full details:** [docs/GNN_LSTM_Architecture.md](docs/GNN_LSTM_Architecture.md)

---

## Key Results

### Data

- ✅ 400/400 OPM Flow simulations completed
- ✅ 2400 visualization plots generated
- ✅ Graph preprocessing complete (78 P2P + 144 I2P edges)
- 🔄 GNN-LSTM training in progress

### Performance (Expected)

- **Accuracy:** R² > 0.95 on test scenarios
- **Speed:** 50-100ms inference (vs. 10-30 min for OPM Flow)
- **Speedup:** ~10,000x - 36,000x

### Physical Validity

- Softplus activation ensures positive rates
- Graph structure encodes reservoir topology
- LSTM captures realistic production decline

---

##Configuration

Edit `ml/training/config.yaml`:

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
  num_epochs: 100
  learning_rate: 1.0e-4
  weight_decay: 1.0e-5
```

---

## Documentation

### Main Guides

- **[GNN_LSTM_Architecture.md](docs/GNN_LSTM_Architecture.md)** - Comprehensive architecture documentation
  - Input/output specifications with tensor shapes
  - Layer-by-layer transformations
  - Parameter count calculations (4.65M breakdown)
  - Design decisions and physics motivation

- **[RESERVOIR_MODEL_SPECIFICATION.md](docs/RESERVOIR_MODEL_SPECIFICATION.md)** - Detailed reservoir model specification
  - Grid geometry and domain size
  - Carbonate facies (Grainstone, Packstone, Wackestone, Mudstone)
  - Heterogeneous rock properties (porosity, permeability, anisotropy, fractures)
  - Fluid properties (oil, water, PVT)
  - Relative permeability and capillary pressure
  - Initial conditions and well configurations
  - Geostatistical methods and validation

- **[ML_PIPELINE.md](docs/ML_PIPELINE.md)** - ML workflow and data processing

- **[OPM_SIMULATOR.md](docs/OPM_SIMULATOR.md)** - Reservoir simulation guide

- **[COMPLETE_PROJECT_GUIDE.md](docs/COMPLETE_PROJECT_GUIDE.md)** - Full project overview

---

## Dependencies

**Core:**
- Python 3.11+
- PyTorch 2.9+
- NumPy, SciPy, Matplotlib, Pandas

**Simulation:**
- OPM Flow 2024.10
- resdata (Eclipse file reader)

**Graph Processing:**
- PyTorch Geometric
- SciPy (Voronoi tessellation)

See `requirements-ml.txt` and `requirements-simulator.txt`

---

## Advanced Usage

### Custom Reservoir

Modify `opm_simulator/scripts/create_static_model_24wells.py`:

```python
# Change grid size
nx, ny, nz = 150, 150, 15  # Default: 100×100×10

# Adjust permeability
permeability_mean = 150  # mD (default: 100)
permeability_std = 0.8   # log-space (default: 0.5)

# Modify porosity
porosity_mean = 0.28  # fraction (default: 0.25)
```

### Scenario Sampling

```bash
# More scenarios
python generate_scenarios.py --num-scenarios 1000

# Different control ranges
python generate_scenarios.py \
  --inj-rate-min 150 --inj-rate-max 600 \
  --bhp-min 80 --bhp-max 280
```

### Model Architecture

Edit `ml/training/config.yaml`:

```yaml
model:
  gnn:
    hidden_dim: 256      # Larger embeddings
    num_layers: 4        # Deeper GNN
  lstm:
    hidden_dim: 512      # More temporal capacity
    num_layers: 3
```

---

## Troubleshooting

### OPM Flow Issues

```bash
# Check OPM installation
flow --version

# Test on simple deck
flow opm_simulator/enhanced_carbonate_model_optimized/CARBONATE_BASE.DATA
```

### PyTorch Geometric

```bash
# Install with CPU support
pip install torch-scatter torch-sparse torch-geometric -f https://data.pyg.org/whl/torch-2.9.0+cpu.html
```

### Memory Issues

Reduce batch size in config:

```yaml
training:
  batch_size: 4  # Default: 8
```

---

## Citation

```bibtex
@software{reservoir_gnn_lstm_2025,
  title = {Reservoir Surrogate Modeling with Dual Graph Neural Networks and LSTM},
  author = {Van Laer, Carlos},
  year = {2025},
  note = {Physics-informed deep learning for waterflooding simulation}
}
```

---

## License

Educational use. OPM Flow is GPL-licensed.

---

## Acknowledgments

- **OPM Initiative** for the Flow simulator
- **PyTorch team** for deep learning framework
- **PyTorch Geometric** for graph neural network tools

---

**Last Updated:** November 2025
**Project Status:** Training GNN-LSTM model (4.65M parameters) on 400 scenarios
