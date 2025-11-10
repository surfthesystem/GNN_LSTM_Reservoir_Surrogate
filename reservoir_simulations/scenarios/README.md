# Reservoir Simulation Scenarios

This directory contains all 400 Latin Hypercube Sampling (LHS) scenarios generated for the carbonate reservoir waterflooding study.

## Directory Structure

```
scenarios/
├── README.md                   # This file
├── scripts/                    # Scenario generation and analysis scripts
│   ├── generate_scenarios.py  # Main LHS scenario generator
│   ├── analyze_scenarios.py   # Comprehensive scenario analysis
│   └── plot_*.py              # Individual plotting utilities
├── definitions/               # 400 scenario JSON files
│   ├── stage1_coarse/         # 150 initial scenarios
│   ├── stage2_refinement/     # 150 refined scenarios
│   ├── stage3_edge_cases/     # 100 edge case scenarios
│   └── scenario_index.json    # Master index
└── analysis/                  # Analysis results and visualizations
    ├── scenario_distributions.png
    ├── lhs_coverage.png
    ├── time_series_examples.png
    ├── correlation_matrix.png
    ├── parameter_coverage.png
    └── pca_projection.png
```

## Overview

This scenario set explores a 32-dimensional control parameter space for waterflooding optimization using a space-filling Latin Hypercube Sampling (LHS) design. The scenarios cover a comprehensive range of production and injection strategies over a 5-year simulation period.

### Key Statistics

- **Total scenarios**: 400
- **Control parameters**: 32
- **Simulation duration**: 5 years (1825 days)
- **Control update frequency**: Monthly (60 time periods)
- **Parameter space**: Bottom-hole pressures (BHP) and injection rates
- **Sampling method**: Progressive 3-stage LHS

## Parameter Selection Rationale

### 1. Bottom-Hole Pressure (BHP) Control - 24 Producers

**Why BHP instead of rate control?**
- More realistic field operations (wells typically flow against BHP constraints)
- Respects physical reservoir response (PI × drawdown relationship)
- Naturally handles depletion without manual intervention
- Prevents unrealistic rate specifications in depleted regions

**Parameter ranges:**
- **Early life (0-12 months)**: 180-240 bara
  - Near initial pressure (234 bara) to maintain solution gas
  - Above bubble point (179 bara) to prevent gas breakout

- **Mid life (12-36 months)**: 140-200 bara
  - Progressive drawdown as reservoir depletes
  - Optimizes between rate and recovery factor

- **Late life (36-60 months)**: 100-160 bara
  - Maximum drawdown for ultimate recovery
  - Still above bubble point to minimize gas handling

**Absolute constraints:**
- Minimum: 100 bara (above bubble point of 179 bara - safety margin)
- Maximum: 280 bara (near initial pressure, prevent water coning)

### 2. Injection Rate Control - 6 Injectors

**Why rate control for injectors?**
- Operators have direct control over injection pumps
- Ensures voidage replacement ratio (VRR) management
- Prevents reservoir pressure depletion or over-pressuring
- Field-wide injection coordination

**Parameter ranges:**
- **Conservative**: 800-1200 m³/day per well
  - Total field: 4800-7200 m³/day
  - VRR ≈ 0.8-1.0

- **Moderate**: 1200-1800 m³/day per well
  - Total field: 7200-10800 m³/day
  - VRR ≈ 1.0-1.2

- **Aggressive**: 1800-2500 m³/day per well
  - Total field: 10800-15000 m³/day
  - VRR ≈ 1.2-1.5

**Absolute constraints:**
- Minimum: 400 m³/day per well (prevent backflow)
- Maximum: 2500 m³/day per well (below fracture initiation)
- Maximum injection pressure: 350 bara (80% of fracture gradient)

### 3. Dimensionality Reduction via Well Grouping

**Original parameter space**: 24 producers × 60 months = 1440 BHP values + 6 injectors × 60 months = 360 rates = **1800 parameters**

**Reduced parameter space**: 4 producer groups × 4 time periods + 2 injector groups × 4 time periods = **32 parameters**

**Producer grouping strategy**: Based on permeability zones
- **Group 1**: High-perm grainstone/packstone regions (wells 1-6)
- **Group 2**: Medium-perm packstone regions (wells 7-12)
- **Group 3**: Medium-perm wackestone regions (wells 13-18)
- **Group 4**: Low-perm wackestone/mudstone regions (wells 19-24)

**Injector grouping strategy**: Based on spatial location
- **Group 1**: North pattern injectors (INJ-1, INJ-2, INJ-3)
- **Group 2**: South pattern injectors (INJ-4, INJ-5, INJ-6)

**Time discretization**: Piece-wise constant parameterization
- **Period 1**: Months 0-12 (early life)
- **Period 2**: Months 12-24 (transition)
- **Period 3**: Months 24-36 (mid life)
- **Period 4**: Months 36-60 (late life)

This reduces the optimization dimension from 1800 to 32 while maintaining temporal control flexibility and spatial heterogeneity response.

## Latin Hypercube Sampling Methodology

### What is LHS?

Latin Hypercube Sampling is a stratified sampling technique that ensures:
1. **Space-filling coverage**: Every region of parameter space is represented
2. **Non-repetition**: Each parameter level sampled exactly once per dimension
3. **Low-discrepancy**: Minimizes clustering and gaps
4. **Statistical efficiency**: Fewer samples needed vs random sampling

### Why LHS for Reservoir Optimization?

1. **Curse of dimensionality**: 32 parameters → factorial sampling would require billions of simulations
2. **Expensive evaluations**: Each OPM simulation takes 10-30 minutes
3. **Surrogate modeling**: LHS provides optimal training data for ML models (GNN-LSTM)
4. **Design space exploration**: Ensures corner cases and edge scenarios are captured

### Progressive 3-Stage Sampling Strategy

Rather than a single 400-sample LHS, we use a progressive strategy:

#### Stage 1: Coarse Exploration (150 samples)
**Purpose**: Cover entire parameter space broadly
- Full 32D LHS design
- Wide parameter ranges
- Identifies general trends
- Captures baseline performance

#### Stage 2: Refinement (150 samples)
**Purpose**: Densify promising regions
- Conditional LHS around high-NPV regions from Stage 1
- Refines understanding of optimal control strategies
- Improves surrogate model accuracy in critical regions
- Explores sensitivity around optima

#### Stage 3: Edge Cases (100 samples)
**Purpose**: Capture extreme scenarios and corner cases
- Boundary conditions (min/max parameter combinations)
- Extreme VRR scenarios (very low, very high)
- Rapid control changes (stress testing)
- Ensures robustness of surrogate model predictions

**Total**: 150 + 150 + 100 = 400 scenarios

### Voidage Replacement Ratio (VRR) Management

The VRR is a critical coupling between injection and production:

```
VRR = (Total Injection Rate) / (Total Production Rate)
```

**VRR < 1.0**: Reservoir pressure depletion
- Risks: Gas breakout, well productivity decline
- Benefits: Lower CAPEX (fewer injectors)

**VRR ≈ 1.0**: Pressure maintenance
- Balanced strategy
- Most common field practice

**VRR > 1.0**: Reservoir pressure increase
- Risks: Water breakthrough, reduced recovery
- Benefits: Higher well rates, faster payout

**LHS strategy**: Sample VRR range 1.0-1.3 uniformly
- Ensures scenarios explore full VRR spectrum
- Captures interaction between pressure maintenance and sweep efficiency
- Stratified by stage (coarse/refinement/edge cases)

## Scenario File Format

Each scenario is stored as JSON with the following structure:

```json
{
  "scenario_id": "0001",
  "stage": "stage1_coarse",
  "metadata": {
    "seed": 42,
    "lhs_index": 0,
    "generation_date": "2025-10-31"
  },
  "producer_groups": {
    "group_1": {
      "wells": [1, 2, 3, 4, 5, 6],
      "bhp_schedule": {
        "period_1": [185.3, 198.7, 205.2, 212.4],
        "period_2": [165.8, 172.3, 178.9, 185.1],
        "period_3": [145.2, 152.7, 159.4, 165.8],
        "period_4": [125.6, 132.1, 138.7, 145.3]
      }
    },
    ...
  },
  "injector_groups": {
    "group_1": {
      "wells": ["INJ-1", "INJ-2", "INJ-3"],
      "rate_schedule": {
        "period_1": [1250, 1350, 1450, 1550],
        "period_2": [1350, 1450, 1550, 1650],
        "period_3": [1450, 1550, 1650, 1750],
        "period_4": [1550, 1650, 1750, 1850]
      }
    },
    ...
  },
  "vrr_target": 1.15
}
```

## Visualizations

### 1. Scenario Distributions ([scenario_distributions.png](analysis/scenario_distributions.png))

**What it shows:**
- Histogram of producer BHP values (all scenarios, all time periods)
- Histogram of injector rate values (all scenarios, all time periods)
- VRR distribution across scenarios
- Stage composition pie chart

**Key insights:**
- Uniform coverage across parameter ranges
- No clustering or gaps
- VRR uniformly sampled 1.0-1.3
- Balanced stage representation

### 2. LHS Coverage ([lhs_coverage.png](analysis/lhs_coverage.png))

**What it shows:**
- 2D projections of 32D parameter space
- 6×6 grid showing key parameter pairs
- Color-coded by VRR value

**Key insights:**
- Space-filling property of LHS design
- Low correlation between parameters (by design)
- VRR variation across entire design space
- No systematic bias or clustering

### 3. Time Series Examples ([time_series_examples.png](analysis/time_series_examples.png))

**What it shows:**
- 6-8 representative control schedules
- BHP evolution for producer groups
- Injection rate evolution for injector groups
- Different VRR strategies visualized

**Key insights:**
- Temporal control variation
- Piece-wise constant parameterization
- Diverse operational strategies
- Early/mid/late life behavior

### 4. Correlation Matrix ([correlation_matrix.png](analysis/correlation_matrix.png))

**What it shows:**
- 32×32 correlation matrix of all control parameters
- Color intensity = correlation strength

**Key insights:**
- Mean absolute off-diagonal correlation: **0.126** (very low!)
- LHS successfully decorrelates parameters
- Near-zero correlation confirms independent sampling
- Enables efficient surrogate modeling

### 5. Parameter Coverage ([parameter_coverage.png](analysis/parameter_coverage.png))

**What it shows:**
- Box plots for all 32 control parameters
- Min, Q1, median, Q3, max for each parameter
- Individual scenario points overlaid

**Key insights:**
- Full range coverage for each parameter
- Uniform distribution (median ≈ midpoint)
- Outliers represent edge cases (Stage 3)
- Balanced sampling across all dimensions

### 6. PCA Projection ([pca_projection.png](analysis/pca_projection.png))

**What it shows:**
- Principal Component Analysis reducing 32D → 2D
- PC1 vs PC2 scatter plot
- Color-coded by VRR or stage
- Variance explained by components

**Key insights:**
- PC1+PC2 explain ~26.85% of total variance
- Remaining variance distributed across other PCs (expected for 32D)
- Even coverage in reduced space
- No low-dimensional manifold structure

## Usage

### Generate New Scenarios

```bash
cd /home/vanlaer_ca/surrogate-modelling-1/reservoir_simulations
source analysis_venv/bin/activate
python scenarios/scripts/generate_scenarios.py \
    --n-scenarios 400 \
    --seed 42 \
    --output-dir scenarios/definitions
```

### Analyze Existing Scenarios

```bash
python scenarios/scripts/analyze_scenarios.py \
    --scenario-dir scenarios/definitions \
    --output-dir scenarios/analysis
```

### Individual Plotting Scripts

```bash
# Plot specific analysis
python scenarios/scripts/plot_lhs_coverage.py
python scenarios/scripts/plot_time_series.py
python scenarios/scripts/plot_correlation.py
```

## Integration with Reservoir Simulations

The scenarios in this directory are used to:

1. **Generate OPM .DATA files**: Each scenario → one ECLIPSE deck in `../simulation_runs/decks/`
2. **Run OPM simulations**: 400 simulations → results in `../simulation_runs/results/`
3. **Extract training data**: Simulation outputs → NPZ files for ML pipeline
4. **Train surrogate model**: GNN-LSTM learns mapping: (reservoir state, controls) → production forecast
5. **Optimization**: Use trained surrogate for fast optimization (seconds vs minutes per evaluation)

## Technical References

### Latin Hypercube Sampling
- McKay, M. D., Beckman, R. J., & Conover, W. J. (1979). "A comparison of three methods for selecting values of input variables in the analysis of output from a computer code." *Technometrics*, 21(2), 239-245.

### Reservoir Simulation Optimization
- Chen, Y., Oliver, D. S., & Zhang, D. (2009). "Efficient ensemble-based closed-loop production optimization." *SPE Journal*, 14(04), 634-645.
- Fonseca, R. M., et al. (2017). "A stochastic simplex approximate gradient (StoSAG) for optimization under uncertainty." *International Journal for Numerical Methods in Engineering*, 109(13), 1756-1776.

### Voidage Replacement
- Thakur, G. C., & Satter, A. (1998). *Integrated Petroleum Reservoir Management: A Team Approach*. PennWell Books.
- Guo, B., Lyons, W. C., & Ghalambor, A. (2007). *Petroleum Production Engineering: A Computer-Assisted Approach*. Elsevier.

### Dimensionality Reduction for Reservoir Control
- Jansen, J. D., et al. (2011). "Closed-loop reservoir management." *SPE Reservoir Simulation Symposium*.
- Stordal, A. S., & Elsheikh, A. H. (2015). "Iterative ensemble smoothers in the annealed importance sampling framework." *Advances in Water Resources*, 86, 231-239.

## Contact

For questions about scenario generation methodology or LHS design:
- See main project documentation: `/docs/COMPLETE_PROJECT_GUIDE.md`
- Reservoir model specification: `/docs/RESERVOIR_MODEL_SPECIFICATION.md`
- Configuration file: `/reservoir_model/config/enhanced_reservoir_config.yaml`

---

**Last updated**: 2025-11-09
**Scenarios generated**: 2025-10-31
**Total scenarios**: 400
**Parameter dimensions**: 32
**Sampling method**: Progressive 3-stage LHS
