# Optimization

Production optimization using the trained surrogate model.

## Structure

```
optimization/
├── scripts/         # Optimization algorithms
└── results/figures/ # Optimization results and visualizations
```

## Scripts

- **`production_optimizer.py`** - Optimize well controls for maximum NPV
- **`validate_with_opm.py`** - Validate optimized strategies with full physics simulation
- **`optimal_well_placement.py`** - Optimize well locations

## Optimization Objectives

- **Primary**: Maximize cumulative oil production
- **Secondary**: Minimize water production
- **Constraints**: BHP limits, VRR bounds, facility capacity

## Usage

```bash
python optimization/scripts/production_optimizer.py --config config.yaml
```

## Output

- Optimized well control schedules (BHP, injection rates)
- Production forecasts
- NPV analysis
- Sensitivity studies
