# GNN-LSTM Surrogate Model Results

## Overview
This folder contains all final visualizations for the GNN-LSTM surrogate model project, demonstrating a **~10,000x speedup** over traditional OPM Flow reservoir simulators while maintaining high accuracy.

## Model Performance
- **Oil Production R²**: 0.885
- **Water Production R²**: 0.987
- **Training Time**: ~15 minutes (23 epochs)
- **Inference Time**: <1 second per scenario

## Results Structure

### OPM Analysis (`opm_analysis/`)

1. **`reservoir_static_model.png`** (979 KB)
   - Comprehensive 9-panel visualization of the optimized carbonate reservoir model
   - Shows carbonate facies, porosity, permeability (X/Y/Z), and fracture intensity
   - Displays actual well placement: 24 producers (circles) + 6 injectors (squares)
   - **Pattern**: OPTIMIZED geology-based placement for maximum sweep efficiency
   - Includes reservoir statistics and well configuration details

2. **`scenario_statistics.png`** (1.8 MB)
   - 3×3 comprehensive statistical analysis across 400 LHS scenarios
   - Cumulative production distributions (oil & water)
   - Production rate profiles and decline curves
   - Water cut evolution and breakthrough timing
   - BHP distribution and recovery factors
   - Demonstrates parameter space coverage

3. **`reservoir_maps.png`** (646 KB)
   - Static reservoir property maps with actual well locations
   - Pressure map: Average BHP across producers
   - Saturation map: Final water cut distribution
   - Wells positioned exactly as in the optimized model

### Surrogate Model (`surrogate_analysis/`)

1. **`training_curves.png`** (453 KB)
   - 2×2 training metrics over 23 epochs
   - Total loss convergence
   - Oil R² progression (reaches 0.885)
   - Water R² progression (reaches 0.987)
   - Component loss breakdown (breakthrough + regression)

2. **`test_examples_6panel.png`** (1.3 MB)
   - 6 randomly selected test scenarios
   - Direct comparison: Predicted vs Actual production
   - Oil rates (green) and water rates (blue)
   - Shows model's ability to capture production dynamics
   - Demonstrates accurate water breakthrough prediction

3. **`production_envelopes.png`** (754 KB)
   - P10-P50-P90 uncertainty quantification
   - Left panel: Oil production envelopes (OPM vs Surrogate)
   - Right panel: Water production envelopes
   - Semi-transparent envelope ranges
   - Background trajectories for visual depth
   - Validates surrogate model uncertainty bounds

4. **`dual_graph_architecture.png`** (1.1 MB)
   - Complete model architecture visualization
   - **Left panels**: P2P and I2P graph connectivity with actual well locations
   - **Right panel**: End-to-end processing pipeline
   - Shows how producer-producer (78 edges) and injector-producer (144 edges) graphs merge
   - Illustrates GNN → Fusion → LSTM → Output flow

### Summary (`RESULTS_SUMMARY.json`)
- JSON file with key metrics and configuration details
- Model performance statistics
- Architecture description
- Dataset information
- Innovation highlights

## Key Innovation

The **hybrid loss function** was critical for accurate water production prediction:
- **Breakthrough Classification**: Detects when water arrives at producers
- **Regression Loss**: Predicts production rates accurately
- **Impact**: Improved water R² from -0.029 to 0.987

## Well Configuration

The reservoir uses an **optimized geology-based well placement**:
- **24 Producer Wells**: Strategically positioned based on reservoir quality
- **6 Injector Wells**: Placed for optimal waterflood sweep efficiency
- **Domain**: 10,000m × 10,000m (100×100 cells, 100m resolution)
- **Pattern Type**: OPTIMIZED (geology-aware, not simple symmetric grid)
- **P/I Ratio**: 4:1 (industry standard for waterflood)

## Data Sources

All visualizations use actual data from:
- **OPM simulations**: 400 scenarios generated via Latin Hypercube Sampling
- **Static model**: `opm_simulator/enhanced_carbonate_model_optimized/static_model.npz`
- **Scenario data**: `ml/data/npz_scenarios/`
- **Trained model**: `ml/models/checkpoints/`

## Reproducibility

To regenerate all visualizations:
```bash
cd /home/vanlaer_ca/surrogate-modelling-1
python3 generate_all_results.py
```

All visualizations are publication-ready at 300 DPI.
