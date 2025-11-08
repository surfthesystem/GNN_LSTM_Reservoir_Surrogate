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
- **`data/well_locations.csv`** - Producer and injector coordinates

## Scripts

- **`create_synthetic_static_model.py`** - Generate synthetic carbonate reservoir
- **`create_static_model_24wells.py`** - Create model with optimized well placement (24 producers, 6 injectors)

## Model Specifications

- **Grid**: 100×100×1 cells
- **Cell size**: 50m × 50m × 10m
- **Domain**: 5000m × 5000m
- **Porosity**: Variable (0.15-0.25)
- **Permeability**: Variable (50-500 mD)
- **Wells**: 24 producers + 6 injectors
