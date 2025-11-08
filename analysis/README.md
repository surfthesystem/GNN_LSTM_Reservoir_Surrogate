# Analysis

Cross-module analysis and visualization tools.

## Structure

```
analysis/
├── scripts/            # Analysis scripts
└── results/            # Analysis outputs
    ├── lhs_analysis/   # LHS parameter space coverage
    └── figures/        # Combined visualizations
```

## Scripts

### LHS Analysis
- **`visualize_lhs_parameters.py`** - Parameter distribution histograms
- **`visualize_lhs_pca.py`** - PCA of 121-dimensional input space
- **`analyze_output_diversity.py`** - Validate output space coverage

### Results Generation
- **`generate_all_results.py`** - Master script for all visualizations
  - OPM scenario statistics
  - Reservoir maps
  - Production envelopes
  - Dual-graph architecture
  - Training curves
  - Model performance

## Key Analyses

1. **Input Space Coverage (PCA)**
   - 121 parameters (24 producers × 4 periods + 6 injectors × 4 periods + VRR)
   - PC1: 21.1% variance, PC2: 7.6% variance
   - Total PC1+PC2: 28.7% variance

2. **Output Diversity**
   - 12 output features (cumulative oil/water, peak rates, water cut, recovery factor)
   - CV analysis for diversity assessment
   - Redundancy detection

3. **Production Envelopes**
   - P10/P50/P90 quantiles for oil and water
   - Min-max ranges
   - Quartile bands for uncertainty visualization

## Usage

```bash
# Generate all figures
python analysis/scripts/generate_all_results.py

# LHS analysis only
python analysis/scripts/visualize_lhs_pca.py
```
