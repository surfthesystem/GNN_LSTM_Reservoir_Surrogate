# Reservoir Model

Static reservoir model specifications and generation scripts.

## Structure

```
reservoir_model/
├── scripts/          # Model generation scripts
├── data/             # Static model data and well locations
├── config/           # Configuration files
└── results/figures/  # Visualization outputs
```

## Key Files

- **`config/enhanced_reservoir_config.yaml`** - Reservoir properties (porosity, permeability, dimensions)
- **`config/well_groups_config.yaml`** - Well groupings and control parameter ranges
- **`data/enhanced_carbonate_model_optimized/`** - Pre-generated static model (100×100×1 grid)
  - Includes well coordinates in `static_model.npz` (producer_coords, injector_coords)

## Scripts

- **`create_static_model_24wells.py`** - Main generator with optimized well placement (24 producers, 6 injectors)
  - Uses `carbonate_geostatistics.py` for geostatistical property generation
  - Uses `optimal_well_placement.py` for well location optimization
  - Generates the authoritative static model in `data/enhanced_carbonate_model_optimized/`

- **`carbonate_geostatistics.py`** - Geostatistical algorithms module
  - Truncated Gaussian Simulation (TGS) for facies
  - Sequential Gaussian Simulation (SGS) for porosity/permeability
  - Stochastic fracture network generation with anisotropic permeability enhancement
  - Horizontal anisotropy from oriented fractures (higher flow parallel to fractures)
  - See [`docs/GEOSTATISTICS_METHODOLOGY.md`](../docs/GEOSTATISTICS_METHODOLOGY.md) for mathematical details

- **`optimal_well_placement.py`** - Well placement optimization
  - Symmetric and geology-optimized patterns
  - 24 producers + 6 injectors configuration

- **`visualize_static_model.py`** - Standalone visualization script
  - Creates comprehensive 9-panel plots
  - Generates individual property figures
  - Can be run on existing static_model.npz files

**Note**: A `create_synthetic_static_model.py` script exists in [`surrogate_modelling/data/`](../surrogate_modelling/data/create_synthetic_static_model.py) for reference, but is **not used** - the optimized model is the source of truth for both OPM simulations and ML training.

## Model Specifications

- **Grid**: 100×100×1 cells
- **Cell size**: 50m × 50m × 10m
- **Domain**: 5000m × 5000m
- **Porosity**: Variable (0.15-0.25)
- **Permeability**: Variable (50-500 mD)
- **Wells**: 24 producers + 6 injectors
