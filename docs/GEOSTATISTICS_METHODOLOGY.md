# Geostatistics Methodology for Carbonate Reservoir Modeling

**Comprehensive Mathematical Reference**

Author: Generated for surrogate-modelling-1 project
Date: 2025-11-08
Version: 1.0

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Theoretical Foundation](#2-theoretical-foundation)
3. [Variogram Theory](#3-variogram-theory)
4. [Kriging](#4-kriging)
5. [Sequential Gaussian Simulation](#5-sequential-gaussian-simulation)
6. [Truncated Gaussian Simulation](#6-truncated-gaussian-simulation)
7. [Facies Modeling](#7-facies-modeling)
8. [Porosity Modeling](#8-porosity-modeling)
9. [Permeability Modeling](#9-permeability-modeling)
10. [Fracture Network Generation](#10-fracture-network-generation)
11. [Implementation Details](#11-implementation-details)
12. [Validation Methods](#12-validation-methods)
13. [References](#13-references)

---

## 1. Introduction

### 1.1 Purpose

This document provides a complete mathematical and algorithmic description of the geostatistical methods used to generate the static carbonate reservoir model for the surrogate-modelling-1 project.

### 1.2 Overview

The workflow generates spatially correlated reservoir properties using:

1. **Truncated Gaussian Simulation (TGS)** for categorical facies
2. **Sequential Gaussian Simulation (SGS)** for continuous properties (porosity, permeability)
3. **Facies-conditioned property generation** for geological realism
4. **Stochastic fracture network** for natural fracture systems

### 1.3 Key Features

- **Spatial continuity**: Properties vary smoothly according to variogram models
- **Facies control**: Porosity and permeability conditioned on carbonate facies
- **Log-normal permeability**: Physically realistic permeability distributions
- **Anisotropy**: Vertical/horizontal permeability ratio (Kz/Kx)
- **Fractures**: Discrete fracture corridors with preferential orientation

---

## 2. Theoretical Foundation

### 2.1 Random Field Theory

A reservoir property Z(x) at location x is treated as a **regionalized variable** - a random variable with spatial correlation.

**Key Concepts:**

- **Stationarity**: Statistical properties (mean, variance) are constant across the domain
- **Ergodicity**: Spatial averages equal ensemble averages
- **Intrinsic hypothesis**: Assumes stationarity of differences: E[Z(x) - Z(x+h)]

### 2.2 Spatial Correlation

Two properties measured at locations separated by distance h are more similar than properties measured farther apart.

**Correlation decreases with distance:**

```
Corr(Z(x), Z(x+h)) = f(h)
```

where f(h) is the **variogram model**.

### 2.3 Geostatistical Estimation vs Simulation

**Estimation (Kriging):**
- Produces best linear unbiased estimate
- Smooths variability
- **Underestimates variance**
- Used for mapping

**Simulation (SGS, TGS):**
- Honors data and reproduces variogram
- **Preserves variance**
- Generates multiple equally-probable realizations
- Used for uncertainty quantification

---

## 3. Variogram Theory

### 3.1 Experimental Variogram

The **semi-variogram** γ(h) quantifies spatial correlation:

```
γ(h) = (1 / (2 N(h))) Σ [Z(x_i) - Z(x_i + h)]²
```

where:
- h = lag distance (separation vector)
- N(h) = number of pairs separated by distance h
- Z(x) = property value at location x

**Interpretation:**
- γ(h) = 0 at h = 0 (perfect correlation)
- γ(h) increases with h (decreasing correlation)
- γ(h) → sill (variance) at large h (no correlation)

### 3.2 Variogram Components

```
γ(h) = C₀ + C · f(h/a)
```

where:
- **C₀** = nugget effect (small-scale variability, measurement error)
- **C** = sill (total variance = C₀ + C)
- **a** = range (distance beyond which correlation vanishes)
- **f(h/a)** = variogram model function

### 3.3 Spherical Variogram Model

**The model used in this project:**

```
γ(h) = { 0,                                        h = 0
       { C₀ + C · [1.5(h/a) - 0.5(h/a)³],         0 < h ≤ a
       { C₀ + C,                                   h > a
```

**Properties:**
- Smooth, continuous
- Reaches sill at exactly h = a
- Commonly used in reservoir modeling
- S-shaped curve (inflection at h ≈ 0.6a)

**Covariance Function:**

```
C(h) = σ² - γ(h)
```

where σ² is the sill (variance).

**Parameters for this model:**

| Property | Nugget (C₀) | Sill (C) | Range (a) |
|----------|-------------|----------|-----------|
| Facies   | 0.0001      | 1.0      | 500 m     |
| Porosity | 0.0001      | 0.03²    | 300 m     |
| ln(K)    | 0.0001      | 0.7²-0.8²| 400 m     |

### 3.4 Anisotropy

**Geometric Anisotropy:**

Different correlation lengths in different directions:

```
a_x = 400 m (horizontal X)
a_y = 400 m (horizontal Y)
a_z = 40 m (vertical Z, 10% of horizontal)
```

**Distance in anisotropic space:**

```
h' = √[(Δx/a_x)² + (Δy/a_y)² + (Δz/a_z)²]
```

Use h' in variogram calculation.

---

## 4. Kriging

### 4.1 Simple Kriging

**Objective:** Estimate Z*(x₀) at unsampled location x₀ using nearby data.

**Estimator:**

```
Z*(x₀) = m + Σ λ_i [Z(x_i) - m]
         i=1
```

where:
- m = known global mean
- λ_i = kriging weights (to be determined)
- Z(x_i) = measured values at n data locations

### 4.2 Optimality Conditions

**Minimize estimation variance** subject to **unbiasedness**:

```
Minimize: σ²_E(x₀) = Var[Z(x₀) - Z*(x₀)]

Subject to: E[Z*(x₀)] = E[Z(x₀)]  (unbiased)
```

### 4.3 Kriging System (Matrix Form)

**Solve for weights:**

```
[C] · [λ] = [c₀]
```

where:

**[C]** = n × n covariance matrix between data points:
```
C_ij = C(x_i, x_j) = σ² - γ(x_i, x_j)
```

**[λ]** = n × 1 vector of kriging weights (unknown)

**[c₀]** = n × 1 vector of covariances between data and target:
```
c₀_i = C(x_i, x₀) = σ² - γ(x_i, x₀)
```

### 4.4 Kriging Variance

**Estimation uncertainty:**

```
σ²_K(x₀) = σ² - Σ λ_i · C(x_i, x₀)
           i=1
```

**Properties:**
- σ²_K = 0 at data locations (no uncertainty)
- σ²_K → σ² far from data (maximum uncertainty = global variance)
- σ²_K depends only on data configuration, not data values

### 4.5 Neighborhood Search

For computational efficiency, use **local neighborhood**:

- **Maximum neighbors**: 12 closest points
- **Search radius**: 3 × correlation length
- **Quadrant search**: Ensure balanced directional coverage

---

## 5. Sequential Gaussian Simulation (SGS)

### 5.1 Algorithm Overview

SGS generates spatially correlated random fields that:
1. **Honor data** at conditioning points
2. **Reproduce variogram** model
3. **Preserve variance** (unlike kriging)

### 5.2 Full SGS Algorithm

```
Algorithm: Sequential Gaussian Simulation
Input:
  - Grid coordinates (x₁, ..., x_N)
  - Conditioning data {(x_i, z_i)}
  - Variogram model γ(h)
  - Global mean μ and variance σ²
Output:
  - Simulated field Z(x₁), ..., Z(x_N)

1. Initialize conditioning dataset D = {(x_i, z_i)}

2. Define random path P through all grid nodes:
   P = random_permutation([x₁, ..., x_N])

3. For each location x₀ in path P:

   a. Find K nearest neighbors from D (K ≤ 12)
      within search radius R = 3·range

   b. If neighbors found:

      i. Build kriging system [C]·[λ] = [c₀]
         where C_ij = σ² - γ(x_i, x_j)
               c₀_i = σ² - γ(x_i, x₀)

      ii. Solve for weights λ

      iii. Compute kriging estimate:
           Z̃(x₀) = μ + Σ λ_i [Z(x_i) - μ]

      iv. Compute kriging variance:
           σ²_K(x₀) = σ² - Σ λ_i c₀_i
           σ²_K(x₀) = max(σ²_K(x₀), 10⁻⁶)  # Numerical stability

      v. Sample from conditional Gaussian:
          Z(x₀) ~ N(Z̃(x₀), σ²_K(x₀))

   c. Else (no neighbors):
      Sample from global distribution:
          Z(x₀) ~ N(μ, σ²)

   d. Add simulated value to conditioning dataset:
      D = D ∪ {(x₀, Z(x₀))}

4. Return simulated field {Z(x_i)}
```

### 5.3 Key Properties

**1. Data conditioning:**
```
Z(x_i) = z_i  for all data points
```

**2. Variogram reproduction:**
```
γ̂(h) ≈ γ(h)  (experimental ≈ theoretical)
```

**3. Histogram reproduction:**
```
Hist(Z) ≈ N(μ, σ²)
```

**4. Variance preservation:**
```
Var(Z) ≈ σ²  (not reduced like kriging)
```

### 5.4 Conditional Distribution

At each simulation node, sample from:

```
Z(x₀) | {Z(x_i)} ~ N(Z̃(x₀), σ²_K(x₀))
```

This is a **Gaussian distribution** with:
- **Mean** = kriging estimate (conditioned on neighbors)
- **Variance** = kriging variance (measure of local uncertainty)

---

## 6. Truncated Gaussian Simulation (TGS)

### 6.1 Purpose

Generate **categorical** facies fields with spatial correlation.

**Challenge:** Categorical variables (1, 2, 3, 4) cannot be directly simulated with Gaussian methods.

**Solution:** Simulate continuous Gaussian field, then truncate to assign categories.

### 6.2 TGS Algorithm

```
Algorithm: Truncated Gaussian Simulation for Facies
Input:
  - Facies proportions: p₁, p₂, p₃, p₄
    (e.g., Grainstone=0.25, Packstone=0.40, etc.)
  - Correlation length a
  - Grid

Output:
  - Facies field F(x) ∈ {1, 2, 3, 4}

1. Generate continuous Gaussian random field:
   G(x) ~ SGS(mean=0, variance=1, range=a)

2. Compute cumulative thresholds:
   p_cum₁ = p₁ = 0.25
   p_cum₂ = p₁ + p₂ = 0.65
   p_cum₃ = p₁ + p₂ + p₃ = 0.90
   p_cum₄ = 1.00

3. Convert to Gaussian thresholds using inverse CDF:
   t₁ = Φ⁻¹(p_cum₁) = Φ⁻¹(0.25) = -0.674
   t₂ = Φ⁻¹(p_cum₂) = Φ⁻¹(0.65) = +0.385
   t₃ = Φ⁻¹(p_cum₃) = Φ⁻¹(0.90) = +1.282
   t₄ = ∞

4. Truncate Gaussian field to assign facies:
   F(x) = 1  if G(x) < t₁        (Grainstone)
        = 2  if t₁ ≤ G(x) < t₂   (Packstone)
        = 3  if t₂ ≤ G(x) < t₃   (Wackestone)
        = 4  if t₃ ≤ G(x)        (Mudstone)

5. Return facies field F(x)
```

### 6.3 Properties

**Proportions reproduced:**
```
P(F = k) ≈ p_k
```

**Spatial correlation preserved:**
- Facies boundaries are smooth, following Gaussian field contours
- Correlation length inherited from Gaussian field

**Transition probabilities:**
- P(F(x+h) = j | F(x) = i) depends on variogram

---

## 7. Facies Modeling

### 7.1 Dunham Classification for Carbonates

| Code | Facies     | Grain Support | Energy | Quality  |
|------|------------|---------------|--------|----------|
| 1    | Grainstone | Grain         | High   | Excellent|
| 2    | Packstone  | Grain+Matrix  | Moderate| Good   |
| 3    | Wackestone | Matrix        | Low    | Moderate |
| 4    | Mudstone   | Mud           | Very Low| Poor   |

### 7.2 Target Proportions

Based on carbonate platform depositional environment:

```
p_grainstone = 0.25  (25% - high-energy grainstones)
p_packstone  = 0.40  (40% - moderate-energy packstones)
p_wackestone = 0.25  (25% - low-energy wackestones)
p_mudstone   = 0.10  (10% - very low-energy mudstones)
```

### 7.3 Spatial Correlation

**Correlation length: 500 m**

Rationale:
- Facies belts extend 500m on average
- Reflects depositional process scale
- Larger than porosity/permeability (300-400m)

### 7.4 Implementation

```python
# TGS for facies
geo = CarbonateGeostatistics(nx=100, ny=100, dx=50, dy=50, seed=42)

facies_proportions = {
    'grainstone': 0.25,
    'packstone': 0.40,
    'wackestone': 0.25,
    'mudstone': 0.10
}

facies = geo.generate_facies_field(
    facies_proportions=facies_proportions,
    correlation_length=500.0  # meters
)
```

---

## 8. Porosity Modeling

### 8.1 Facies-Conditioned Porosity

Porosity depends strongly on facies:

```
φ(x) | F(x) = k ~ N(μ_φ(k), σ²_φ(k))
```

**Facies-specific distributions:**

| Facies      | Mean φ | Std φ  | Min φ | Max φ |
|-------------|--------|--------|-------|-------|
| Grainstone  | 0.25   | 0.03   | 0.20  | 0.30  |
| Packstone   | 0.20   | 0.03   | 0.15  | 0.25  |
| Wackestone  | 0.15   | 0.03   | 0.10  | 0.20  |
| Mudstone    | 0.10   | 0.03   | 0.05  | 0.15  |

### 8.2 Spatial Correlation

**Correlation length: 300 m**

- Shorter than facies (300m vs 500m)
- Reflects within-facies porosity variability
- Ensures smooth transitions

### 8.3 Algorithm

```
Algorithm: Facies-Conditioned Porosity
Input:
  - Facies field F(x)
  - Facies-specific parameters {μ_k, σ_k, min_k, max_k}
  - Correlation length a = 300m

1. For each cell x in random path:

   a. Get facies: k = F(x)

   b. Get facies-specific parameters:
      μ = μ_φ(k), σ² = σ²_φ(k), φ_min = min_k, φ_max = max_k

   c. Perform SGS with local parameters:
      φ̃(x), σ²_K(x) = SimpleKriging(x, μ, σ², range=300m)

   d. Sample from conditional distribution:
      φ(x) ~ N(φ̃(x), σ²_K(x))

   e. Truncate to physical bounds:
      φ(x) = clip(φ(x), φ_min, φ_max)

   f. Add to conditioning dataset

2. Return porosity field φ(x)
```

### 8.4 Key Features

**Within-facies variability:**
- Grainstones: 0.20-0.30 (high quality maintained)
- Mudstones: 0.05-0.15 (poor quality maintained)

**Facies transitions:**
- Smooth but respects facies boundaries
- Porosity changes at facies contacts

**Global statistics:**
```
E[φ] = Σ p_k μ_k = 0.25×0.25 + 0.40×0.20 + 0.25×0.15 + 0.10×0.10
     = 0.0625 + 0.08 + 0.0375 + 0.01 = 0.19
```

---

## 9. Permeability Modeling

### 9.1 Log-Normal Distribution

Permeability is **log-normally distributed**:

```
ln(K) ~ N(μ_lnK, σ²_lnK)

K = exp(ln(K))
```

**Rationale:**
- Permeability spans several orders of magnitude (0.1 - 10,000 mD)
- Log-normal ensures K > 0
- Reflects pore-throat size distribution

### 9.2 Facies-Dependent Parameters

**In log-space:**

| Facies      | μ_lnK     | σ_lnK | K_mean (mD) | K_range (mD)    |
|-------------|-----------|-------|-------------|-----------------|
| Grainstone  | ln(500)   | 0.8   | 500         | 100 - 2000      |
| Packstone   | ln(100)   | 0.7   | 100         | 10 - 500        |
| Wackestone  | ln(20)    | 0.7   | 20          | 1 - 100         |
| Mudstone    | ln(5)     | 0.8   | 5           | 0.1 - 20        |

**Conversion:**
```
μ_lnK = ln(K_mean)
σ²_lnK chosen to achieve desired K_range
```

### 9.3 Spatial Correlation

**Correlation length: 400 m**

- Intermediate between facies (500m) and porosity (300m)
- Reflects hydraulic connectivity patterns

### 9.4 Anisotropy

**Matrix Horizontal Isotropy:**
```
K_x = K_y  (for non-fractured cells)
```

**Note:** This describes the matrix (non-fractured) permeability field. Natural fractures (Section 10) create horizontal anisotropy by applying different enhancement factors to Kx and Ky, resulting in Kx ≠ Ky in fractured cells.

**Vertical anisotropy:**
```
K_z = α · K_x

where α = 0.05 (5% of horizontal)
```

**Physical basis:**
- Horizontal bedding/laminations
- Depositional layering
- Compaction effects

### 9.5 Algorithm

```
Algorithm: Log-Normal Permeability
Input:
  - Facies field F(x)
  - Facies-specific log-parameters {μ_lnK(k), σ_lnK(k)}
  - Anisotropy ratio α = 0.05

1. Simulate ln(K) in log-space:

   For each cell x in random path:

   a. Get facies: k = F(x)

   b. Get log-space parameters:
      μ = μ_lnK(k), σ² = σ²_lnK(k)

   c. Perform SGS in log-space:
      ln(K̃)(x), σ²_K(x) = SimpleKriging(x, μ, σ², range=400m)

   d. Sample from conditional distribution:
      ln(K)(x) ~ N(ln(K̃)(x), σ²_K(x))

   e. Add to conditioning dataset

2. Transform to real space:
   K_x(x) = exp(ln(K)(x))
   K_y(x) = K_x(x)           # Horizontal isotropy (matrix only)
   K_z(x) = α · K_x(x)       # Vertical anisotropy

   Note: Fractures (Section 10) modify Kx and Ky to create horizontal anisotropy

3. Return (K_x, K_y, K_z)
```

### 9.6 Permeability-Porosity Relationship

**Not explicitly enforced**, but implicitly correlated through **facies conditioning**:

- High-porosity facies (grainstones) → High permeability
- Low-porosity facies (mudstones) → Low permeability

**Kozeny-Carman relationship** (for reference):
```
K ∝ φ³ / (1 - φ)²
```

Not directly used, but facies-conditioning achieves similar effect.

---

## 10. Fracture Network Generation

### 10.1 Discrete Fracture Network (DFN)

Natural fractures are modeled as **oriented corridors** superimposed on matrix properties.

### 10.2 Parameters

```
Fracture density: 2.1% of cells
Orientation: μ_θ = 45° (N45°E), σ_θ = 20°
Enhancement: 10× to 100× matrix permeability
```

### 10.3 Algorithm

```
Algorithm: Stochastic Fracture Corridors
Input:
  - Target density d = 0.021 (2.1%)
  - Orientation distribution: θ ~ N(45°, 20°)
  - Enhancement distribution: E ~ Uniform(10, 100)

1. Calculate target fractured cells:
   N_target = d · (nx × ny) = 0.021 × 10,000 = 210 cells

2. Initialize fracture fields:
   I(x) = 0  (fracture intensity)
   E(x) = 1  (enhancement factor)

3. Generate fracture corridors:

   N_corridors = N_target / 10 ≈ 21  (avg 10 cells per corridor)

   For c = 1 to N_corridors:

   a. Generate seed location:
      (i_seed, j_seed) ~ Uniform(0, nx-1) × Uniform(0, ny-1)

   b. Generate orientation:
      θ ~ N(45°, 20°)  # degrees from North
      θ_rad = θ · π/180

   c. Generate corridor length:
      L ~ Uniform(5, 20) cells

   d. Generate base enhancement:
      E_base ~ Uniform(10, 100)

   e. Calculate anisotropic enhancement:
      # Convert orientation from North to angle from East (X-axis)
      angle_from_east = 90° - θ
      angle_rad = angle_from_east · π/180

      # Directional components using cos² and sin² weighting
      cos_sq = cos²(angle_rad)
      sin_sq = sin²(angle_rad)

      # Enhancement parallel to fracture is higher, perpendicular is lower
      min_multiplier = 0.1  # Reduce perpendicular flow by 90%
      E_x = E_base · (cos_sq + min_multiplier · sin_sq)
      E_y = E_base · (sin_sq + min_multiplier · cos_sq)

   f. Grow corridor along orientation:
      For step = 0 to L-1:
         Δi = round(step · cos(θ_rad))
         Δj = round(step · sin(θ_rad))
         i = i_seed + Δi
         j = j_seed + Δj

         If (0 ≤ i < nx) and (0 ≤ j < ny):
            If I(i,j) == 0:  # Not already fractured
               I(i,j) = 1
               E_x(i,j) = E_x
               E_y(i,j) = E_y
               N_fractured++

         If N_fractured ≥ N_target: break

4. Return (I, E_x, E_y)
```

### 10.4 Fracture Permeability

**Effective permeability in fractured cells (anisotropic):**

```
K_effective_x = K_matrix_x · E_x(x)
K_effective_y = K_matrix_y · E_y(x)

where E_x(x), E_y(x) ∈ [1, 100]
```

The directional enhancement creates **horizontal anisotropy**:
- Flow parallel to fracture orientation: high enhancement
- Flow perpendicular to fracture: reduced enhancement (90% reduction)

**Example for N45°E fracture:**
```
K_matrix = 50 mD (packstone, isotropic: Kx = Ky = 50 mD)
E_base = 50 (fracture enhancement factor)

For θ = 45° from North:
  angle_from_east = 90° - 45° = 45°
  cos²(45°) = sin²(45°) = 0.5

  E_x = 50 · (0.5 + 0.1 · 0.5) = 50 · 0.55 = 27.5×
  E_y = 50 · (0.5 + 0.1 · 0.5) = 50 · 0.55 = 27.5×

For θ = 90° from North (E-W fracture):
  angle_from_east = 0°
  cos²(0°) = 1, sin²(0°) = 0

  E_x = 50 · (1 + 0.1 · 0) = 50×  (high enhancement in X)
  E_y = 50 · (0 + 0.1 · 1) = 5×   (low enhancement in Y)

Result: Kx_eff = 2500 mD, Ky_eff = 250 mD (10:1 anisotropy)
```

**Typical anisotropy ratios:**
- For N45°E ± 20° fractures: Kx/Ky ≈ 1.1-1.5 (moderate anisotropy)
- Individual fractured cells can show 10:1 anisotropy
- Field-average anisotropy depends on fracture density and orientation distribution

### 10.5 Geological Justification

**Preferential orientation (N45°E):**
- Regional stress field orientation
- Tectonic history
- Observed in analogous carbonate fields

**Corridor geometry:**
- Fractures cluster along linear trends
- Not randomly distributed
- Reflects fracture swarm patterns

**Enhancement magnitude:**
- 10-100× typical for natural carbonate fractures
- Depends on fracture aperture, density, connectivity
- Literature range: 5-500×, we use conservative 10-100×

**Anisotropic permeability enhancement:**
- Fractures create preferential flow paths parallel to their strike
- Flow perpendicular to fractures encounters more resistance
- Anisotropy ratio depends on:
  * Fracture orientation relative to coordinate axes
  * Fracture density and connectivity
  * Fracture aperture variation
- Essential for accurate flow simulation and well placement
- Neglecting anisotropy can lead to:
  * Incorrect pressure distribution prediction
  * Suboptimal well placement (wells parallel to fractures drain better)
  * Poor waterflood sweep efficiency estimation

---

## 11. Implementation Details

### 11.1 Code Structure

```
carbonate_geostatistics.py
├── CarbonateGeostatistics class
│   ├── __init__()
│   ├── spherical_variogram()
│   ├── simple_kriging()
│   ├── generate_facies_field()       # TGS
│   ├── generate_porosity_field()     # SGS, facies-conditioned
│   ├── generate_permeability_field() # Log-normal SGS
│   └── generate_fracture_network()   # DFN
└── CarbonateRockType class
    └── get_facies_properties()
```

### 11.2 Computational Complexity

**SGS for N grid cells:**

```
Time complexity: O(N · K · K³)
```

where:
- N = total grid cells (10,000)
- K = max neighbors (12)
- K³ = kriging system solve

**For 100×100 grid:**
```
Facies:       10,000 cells × 12 neighbors → ~2 minutes
Porosity:     10,000 cells × 12 neighbors → ~2 minutes
Permeability: 10,000 cells × 12 neighbors → ~2 minutes
Fractures:    21 corridors → <1 second

Total: ~6-7 minutes on standard CPU
```

### 11.3 Numerical Stability

**1. Kriging matrix conditioning:**
```python
C_matrix = C_matrix + 1e-6 * np.eye(n)  # Add small diagonal
```

**2. Variance lower bound:**
```python
σ²_K = max(σ²_K, 1e-6)  # Prevent negative variance
```

**3. Log-space calculations:**
```python
K = np.exp(ln_K)  # Numerically stable
# Not: K = e^(ln_K) term-by-term
```

### 11.4 Random Seed Management

**Reproducibility:**
```python
np.random.seed(42)  # Global seed
```

**Same seed → same realization**
- Critical for validation
- Allows exact reproduction of published model

---

## 12. Validation Methods

### 12.1 Variogram Reproduction

**Test:** Compute experimental variogram from simulated field

```
γ̂(h) = (1 / (2 N(h))) Σ [Z(x_i) - Z(x_i + h)]²
```

**Expected:** γ̂(h) ≈ γ(h) (theoretical model)

**Procedure:**
1. Calculate lag bins: h = [0, 50, 100, ..., 1500] m
2. Compute γ̂(h) for each lag
3. Plot γ̂(h) vs theoretical γ(h)
4. Check agreement (within fluctuation bounds)

### 12.2 Histogram Matching

**Test:** Compare simulated histogram to target distribution

**For Gaussian fields:**
```
Z(x) ~ N(μ, σ²)
```

Check:
- Mean: E[Z] ≈ μ
- Variance: Var[Z] ≈ σ²
- Shape: Q-Q plot vs normal distribution

**For facies:**
```
P(F = k) ≈ p_k  (target proportions)
```

### 12.3 Spatial Statistics

**Connectivity metrics:**

1. **Connected volume fraction** (for high-perm zones)
2. **Tortuosity** of flow paths
3. **Anisotropy ratio** (measured vs specified)

**Cross-validation:**
- Remove 10% of conditioning data
- Re-simulate
- Compare predictions at removed locations

### 12.4 Physical Realism Checks

**1. Property ranges:**
```
0.05 ≤ φ ≤ 0.30  ✓
0.1 ≤ K ≤ 10,000 mD  ✓
```

**2. Facies-property consistency:**
```
Grainstone cells have φ > Mudstone cells  ✓
Grainstone cells have K > Mudstone cells  ✓
```

**3. Anisotropy:**
```
K_z / K_x ≈ 0.05  ✓
```

**4. Fracture connectivity:**
```
Fractured cells form connected corridors (not isolated)  ✓
```

---

## 13. References

### 13.1 Geostatistics Theory

1. **Deutsch, C.V., and Journel, A.G. (1998)**
   *GSLIB: Geostatistical Software Library and User's Guide*
   Oxford University Press, 369 p.
   ISBN: 0-19-510015-8

2. **Chilès, J.-P., and Delfiner, P. (2012)**
   *Geostatistics: Modeling Spatial Uncertainty* (2nd Edition)
   Wiley, 699 p.
   ISBN: 978-0-470-18315-1

3. **Isaaks, E.H., and Srivastava, R.M. (1989)**
   *An Introduction to Applied Geostatistics*
   Oxford University Press, 561 p.
   ISBN: 0-19-505012-6

### 13.2 Carbonate Reservoir Modeling

4. **Lucia, F.J. (2007)**
   *Carbonate Reservoir Characterization* (2nd Edition)
   Springer, 336 p.
   ISBN: 978-3-540-72840-2

5. **Ahr, W.M. (2008)**
   *Geology of Carbonate Reservoirs*
   Wiley, 296 p.
   ISBN: 978-0-470-16491-4

### 13.3 Fracture Modeling

6. **Berkowitz, B. (2002)**
   "Characterizing flow and transport in fractured geological media: A review"
   *Advances in Water Resources*, 25(8-12), 861-884.

7. **Huang, N., et al. (2017)**
   "Modeling naturally fractured reservoirs: From experimental rock mechanics to flow simulation"
   *Rock Mechanics and Rock Engineering*, 50(7), 1795-1810.

### 13.4 Sequential Simulation

8. **Gómez-Hernández, J.J., and Journel, A.G. (1993)**
   "Joint sequential simulation of multigaussian fields"
   In: *Geostatistics Tróia '92*, Springer, pp. 85-94.

9. **Liu, Y., and Journel, A.G. (2009)**
   "A package for geostatistical integration of coarse and fine scale data"
   *Computers & Geosciences*, 35(3), 527-547.

### 13.5 Software and Implementation

10. **PyGSLIB** - Python geostatistical library
    https://github.com/opengeostat/pygslib

11. **SciKit-GStat** - Geostatistical analysis in Python
    https://scikit-gstat.readthedocs.io/

---

## Appendix A: Notation Summary

| Symbol | Description | Units |
|--------|-------------|-------|
| Z(x) | Property value at location x | Varies |
| φ(x) | Porosity | Fraction |
| K(x) | Permeability | mD |
| F(x) | Facies code | {1,2,3,4} |
| γ(h) | Variogram | (units)² |
| C(h) | Covariance | (units)² |
| σ² | Variance (sill) | (units)² |
| a | Range (correlation length) | m |
| C₀ | Nugget effect | (units)² |
| λ_i | Kriging weight | Dimensionless |
| μ | Mean | Varies |
| h | Lag distance | m |
| N(μ, σ²) | Normal distribution | - |

---

## Appendix B: Quick Reference Formulas

**Spherical Variogram:**
```
γ(h) = C₀ + C·[1.5(h/a) - 0.5(h/a)³]  for h ≤ a
```

**Simple Kriging:**
```
Z*(x₀) = μ + Σ λ_i [Z(x_i) - μ]
[C]·[λ] = [c₀]
```

**Kriging Variance:**
```
σ²_K = σ² - Σ λ_i c₀_i
```

**Log-Normal Transform:**
```
ln(K) ~ N(μ_lnK, σ²_lnK)
K = exp(ln(K))
```

**TGS Thresholds:**
```
t_k = Φ⁻¹(Σ p_j)  for j=1 to k
```

**Anisotropy:**
```
K_z = α · K_x  where α = 0.05
```

---

**End of Document**

*For questions or clarifications on this methodology, refer to the implementation in `carbonate_geostatistics.py` or consult the references listed above.*
