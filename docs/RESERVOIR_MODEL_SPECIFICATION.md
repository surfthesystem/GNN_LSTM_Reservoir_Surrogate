# Carbonate Reservoir Model - Comprehensive Technical Specification

**Detailed documentation of the heterogeneous carbonate reservoir model used for GNN-LSTM surrogate training**

---

## Table of Contents

1. [Model Overview](#model-overview)
2. [Grid and Geometry](#grid-and-geometry)
3. [Geological Framework](#geological-framework)
4. [Rock Properties](#rock-properties)
5. [Fluid Properties](#fluid-properties)
6. [Relative Permeability](#relative-permeability)
7. [Capillary Pressure](#capillary-pressure)
8. [Initial Conditions](#initial-conditions)
9. [Well Configuration](#well-configuration)
10. [Geostatistical Methods](#geostatistical-methods)
11. [Summary Statistics](#summary-statistics)

---

## Model Overview

### Reservoir Type
- **Formation:** Carbonate platform reservoir
- **Rock Type:** Heterogeneous carbonate with multiple facies
- **Classification System:** Dunham classification (grain-supported carbonates)
- **Structural Setting:** Flat-lying platform carbonate
- **Drive Mechanism:** Waterflooding (secondary recovery)
- **Recovery Strategy:** Inverted five-spot pattern (4:1 producer/injector ratio)

### Model Purpose
This reservoir model serves as the physics-based training ground for the GNN-LSTM surrogate model. It incorporates:
- **Realistic heterogeneity** from carbonate sedimentology
- **Complex flow physics** including multiphase flow and fractured media
- **Operational variability** through Latin Hypercube sampling of control parameters
- **Industry-standard** fluid and rock physics correlations

---

## Grid and Geometry

### Grid Dimensions
```
Areal grid:      100 × 100 cells
Vertical layers: 1 layer (2D areal model)
Total cells:     10,000 active cells
```

### Cell Dimensions
```
Δx = 50.0 meters  (164 feet)
Δy = 50.0 meters  (164 feet)
Δz = 10.0 meters  (33 feet)
```

### Domain Size
```
Lateral extent:  5,000 m × 5,000 m  (16,400 × 16,400 ft)
Reservoir area:  25.0 km²  (9.65 sq miles)
Gross thickness: 10.0 m   (33 ft)
```

### Depth and Subsurface Geometry
```
Datum depth:           2,300 meters subsea  (7,545 ft)
Top of reservoir:      2,300 meters subsea
Oil-water contact:     2,450 meters subsea  (150 m oil column)
Structure:             Flat (no dip)
Reservoir type:        2D areal (single layer)
```

**Rationale for 2D Model:**
- Focuses on areal heterogeneity and well interference patterns
- Computationally efficient for 400-scenario training set
- Captures essential waterflooding physics (sweep efficiency, breakthrough timing)
- Single-layer design common for surrogate model training and optimization studies

---

## Geological Framework

### Facies Model - Dunham Classification

The reservoir contains **four distinct carbonate facies** following the Dunham classification system, representing varying depositional energies and resulting in different petrophysical properties.

#### 1. Grainstone (Facies Code: 1)
```
Target proportion:  25%
Actual proportion:  26.9%
```
**Description:**
- Grain-supported, matrix-free carbonate
- High-energy depositional environment
- Excellent reservoir quality

**Characteristics:**
- **Porosity:** 0.20 - 0.30 (20-30%)
- **Permeability:** 100 - 1,000+ mD
- **Grain size:** Coarse, well-sorted
- **Cementation:** Minimal
- **Flow properties:** Excellent horizontal permeability

#### 2. Packstone (Facies Code: 2)
```
Target proportion:  40%
Actual proportion:  39.5%
```
**Description:**
- Grain-supported with mud matrix
- Moderate to high energy environment
- Good reservoir quality

**Characteristics:**
- **Porosity:** 0.15 - 0.25 (15-25%)
- **Permeability:** 10 - 500 mD
- **Grain size:** Medium to coarse
- **Matrix:** Fine carbonate mud between grains
- **Flow properties:** Good connectivity

#### 3. Wackestone (Facies Code: 3)
```
Target proportion:  25%
Actual proportion:  22.6%
```
**Description:**
- Mud-supported with >10% grains
- Low-energy depositional environment
- Moderate reservoir quality

**Characteristics:**
- **Porosity:** 0.10 - 0.20 (10-20%)
- **Permeability:** 1 - 50 mD
- **Grain size:** Fine to medium
- **Matrix:** Abundant mud matrix
- **Flow properties:** Moderate, may act as baffles

#### 4. Mudstone (Facies Code: 4)
```
Target proportion:  10%
Actual proportion:  11.0%
```
**Description:**
- Mud-supported with <10% grains
- Very low-energy environment
- Poor reservoir quality

**Characteristics:**
- **Porosity:** 0.05 - 0.15 (5-15%)
- **Permeability:** 0.1 - 10 mD
- **Grain size:** Very fine
- **Matrix:** Dominant carbonate mud
- **Flow properties:** Poor, acts as barriers/baffles

### Spatial Distribution
- **Correlation length:** 500 meters (facies continuity)
- **Distribution method:** Truncated Gaussian simulation
- **Transition zones:** Gradational facies boundaries
- **Vertical stacking:** Single layer (no vertical facies changes)

---

## Rock Properties

### Porosity Distribution

#### Global Statistics
```
Mean:       0.195  (19.5%)
Std Dev:    0.052  (5.2%)
Minimum:    0.050  (5%)
Maximum:    0.300  (30%)
```

#### Facies-Dependent Porosity
Each facies has characteristic porosity distributions:

| Facies      | Mean Porosity | Std Dev | Range       |
|-------------|---------------|---------|-------------|
| Grainstone  | 0.25          | 0.03    | 0.20 - 0.30 |
| Packstone   | 0.20          | 0.03    | 0.15 - 0.25 |
| Wackestone  | 0.15          | 0.03    | 0.10 - 0.20 |
| Mudstone    | 0.10          | 0.03    | 0.05 - 0.15 |

**Spatial Correlation:**
- Correlation length: 300 meters
- Method: Gaussian random field with facies conditioning
- Ensures realistic lateral continuity

---

### Permeability Distribution

#### Global Statistics
```
Mean (arithmetic):    128.7 mD
Std Dev:              509.0 mD
P10 (low):            2.3 mD
P50 (median):         40.8 mD
P90 (high):           257.9 mD
```

#### Facies-Dependent Permeability
Permeability strongly depends on facies:

| Facies      | Mean K (mD) | Range (mD)   | Distribution   |
|-------------|-------------|--------------|----------------|
| Grainstone  | 500         | 100 - 2,000  | Log-normal     |
| Packstone   | 100         | 10 - 500     | Log-normal     |
| Wackestone  | 20          | 1 - 100      | Log-normal     |
| Mudstone    | 5           | 0.1 - 20     | Log-normal     |

**Permeability-Porosity Relationship:**
Not explicitly modeled with Kozeny-Carman; instead, both properties are independently generated but correlated through facies dependence.

---

### Anisotropy

#### Horizontal Permeability (Kx, Ky)
```
Kx = Ky  (isotropic in horizontal plane)
Mean Kx: 128.7 mD
Spatial correlation: 400 meters
```

#### Vertical Permeability (Kz)
```
Kz/Kx ratio:     0.05 (5%)
Mean Kz/Kx:      0.050
Physical basis:  Layering, compaction
```

**Anisotropy Rationale:**
- Carbonates typically exhibit strong vertical-to-horizontal anisotropy
- Kz << Kx due to:
  - Horizontal bedding planes
  - Stylolite development
  - Compaction effects
  - Diagenetic barriers

---

### Fracture Network

#### Fracture Distribution
```
Fractured cells:      215 out of 10,000  (2.1%)
Fracture density:     15% target probability
Orientation:          45° ± 20° from North
Spatial pattern:      Clustered along trends
```

#### Fracture Enhancement
Fractures multiply the permeability of host rock:

```
Enhancement factor:   10× to 100× local permeability
Porosity increase:    Negligible (fracture volume small)
Flow impact:          Significant in fractured zones
```

**Fracture Implementation:**
- Applied as permeability multipliers in fractured cells
- Maintains facies-based matrix permeability
- Creates preferential flow pathways
- Affects sweep efficiency and breakthrough timing

---

## Fluid Properties

### Oil Properties

#### Physical Properties (at reservoir conditions)
```
API gravity:                35° API  (light crude)
Oil density (stock tank):   850 kg/m³  (53.1 lb/ft³)
Oil density (reservoir):    ~750 kg/m³ (accounts for FVF)
Oil viscosity:              2.0 cp at 80°C
```

#### PVT Properties
```
Formation volume factor (FVF):  1.30 bbl/STB  (at bubble point)
Solution GOR:                   650 SCF/STB
Bubble point pressure:          179 bara  (2,600 psi)
Oil compressibility:            1.0 × 10⁻⁵ /bara  (above bubble point)
```

**PVT Model:**
- Black-oil model (no compositional effects)
- Live oil (dissolved gas below bubble point)
- Oil undersaturated at initial conditions (P_initial > P_bubble)

---

### Water Properties

#### Physical Properties
```
Density (stock tank):    1,000 kg/m³  (62.4 lb/ft³)
Density (reservoir):     1,070 kg/m³  (includes salinity + pressure effects)
Viscosity:               0.5 cp at 80°C and 234 bara
Salinity:                100,000 ppm TDS  (typical formation brine)
```

#### PVT Properties
```
Formation volume factor:  1.025 bbl/STB
Compressibility:          3.5 × 10⁻⁶ /bara
Thermal expansion:        Not modeled (isothermal simulation)
```

---

### Rock Compressibility
```
Pore compressibility:     6.0 × 10⁻⁶ /bara
Physical basis:           Carbonate framework compaction
Impact:                   Pressure-dependent porosity
```

**Compaction Effects:**
- Porosity decreases slightly as pressure drops
- Important for material balance
- Typical for carbonate reservoirs (stiffer than sandstones)

---

## Relative Permeability

### Model Type
**Corey correlation** for oil-water system (mixed-wet carbonate behavior)

### Oil-Water Relative Permeability

#### End Points
```
Connate water saturation (Swc):     0.22  (22%)
Residual oil saturation (Sor):      0.26  (26%)
Max water rel perm (krw @ Sor):     0.32
Max oil rel perm (kro @ Swc):       0.88
```

#### Corey Exponents
```
Water exponent (nw):                3.0
Oil exponent (no):                  3.5
```

#### Relative Permeability Equations

**Normalized water saturation:**
```
Sw* = (Sw - Swc) / (1 - Swc - Sor)
```

**Oil relative permeability:**
```
kro = kro_max × (1 - Sw*)^no
kro = 0.88 × (1 - Sw*)^3.5
```

**Water relative permeability:**
```
krw = krw_max × (Sw*)^nw
krw = 0.32 × (Sw*)^3.0
```

### Physical Interpretation

**Wettability:**
- Mixed-wet carbonate system
- Neither strongly water-wet nor oil-wet
- Typical of carbonate reservoirs with:
  - Adsorbed organic compounds
  - Aged rock surfaces
  - Complex pore geometry

**Low krw_max (0.32):**
- Water flows through smaller pore throats
- Oil preferentially occupies large pores
- Reduces water mobility even at high Sw

**High kro_max (0.88):**
- Oil has good connectivity at connate water
- Reflects favorable drainage characteristics

**Crossover point:**
- Occurs at Sw ≈ 0.52 (52%)
- Important for determining water cut behavior

---

## Capillary Pressure

### Model Configuration
```
Model type:              Brooks-Corey
Entry pressure:          5.0 psi  (0.34 bar)
Lambda parameter:        2.0
Status:                  DISABLED (use_capillary: false)
```

**Rationale for Disabling Pc:**
- Primary focus on viscous-dominated flow
- Simplifies simulation (faster OPM Flow runs)
- Reasonable for high-permeability zones
- Capillary effects small relative to viscous forces in waterflooding

**When Pc Would Matter:**
- Low-permeability formations
- Detailed saturation distribution
- Imbibition-dominated recovery
- Fine-scale heterogeneity

---

## Initial Conditions

### Pressure
```
Datum pressure:          234 bara  (3,400 psi) at 2,300 m depth
Pressure gradient:       0.106 bar/m  (0.465 psi/ft)
Equilibration:           Hydrostatic
```

**Pressure Calculation:**
```
P(z) = P_datum + ρ_oil × g × (z - z_datum)
where:
  ρ_oil ≈ 0.75 kg/L (reservoir density)
  g = 9.81 m/s²
  Gradient ≈ 0.106 bar/m
```

### Saturation
```
Initial water saturation: 0.22  (connate water, Swc)
Initial oil saturation:   0.78  (mobile oil)
Initial gas saturation:   0.00  (no free gas; oil is undersaturated)
```

**Equilibration:**
- Sw = Swc throughout oil zone (above OWC)
- Sw = 1.0 in aquifer zone (below OWC)
- No transition zone modeled (sharp OWC)

### Temperature
```
Reservoir temperature:   80°C  (176°F)
Temperature model:       Isothermal (constant throughout simulation)
```

---

## Well Configuration

### Well Count and Pattern
```
Producers:               24 wells
Injectors:               6 wells
Producer/Injector ratio: 4:1
Pattern type:            Inverted five-spot (modified for 4:1 ratio)
```

### Well Placement Strategy

#### Method: **Geology-Optimized Placement**
Wells are positioned using an optimization algorithm that considers:

1. **Permeability targeting:**
   - Producers placed in high-permeability zones (grainstone/packstone)
   - Maximizes productivity index (PI)

2. **Facies quality:**
   - Avoid placing producers in mudstone
   - Target grainstone/packstone facies

3. **Spatial distribution:**
   - Maintain minimum inter-well spacing (500 m)
   - Maximize areal coverage
   - Optimize injector-producer connectivity

4. **Sweep efficiency:**
   - Injectors positioned to support multiple producers
   - Balanced voidage replacement

#### Minimum Spacing
```
Producer-Producer:  500 meters  (1,640 ft)
Injector-Injector:  500 meters
Injector-Producer:  500 meters
```

### Well Density
```
Total wells:         30
Reservoir area:      25 km²
Well density:        1.2 wells/km²
Drainage area/well:  0.83 km² per producer
```

---

### Producer Wells

#### Control Method
**Bottom-hole pressure (BHP) control** with time-varying constraints

#### BHP Operating Ranges

**Early life (0-12 months):**
```
Minimum BHP:  180 bara  (2,610 psi)
Maximum BHP:  240 bara  (3,480 psi)
```

**Mid-life (12-36 months):**
```
Minimum BHP:  140 bara  (2,030 psi)
Maximum BHP:  200 bara  (2,900 psi)
```

**Late life (36-60 months):**
```
Minimum BHP:  100 bara  (1,450 psi)
Maximum BHP:  160 bara  (2,320 psi)
```

#### Absolute Constraints
```
Minimum BHP:  100 bara  (above bubble point, prevents gas liberation)
Maximum BHP:  280 bara  (below initial pressure)
```

**BHP Rationale:**
- Early life: High BHP maintains stable production
- Late life: Lower BHP draws down reservoir, increases recovery
- Avoids BHP < bubble point to prevent gas breakout
- Prevents excessive drawdown damage

#### Well Geometry
```
Wellbore radius:    0.1 m  (4 inches, typical production casing)
Skin factor:        0.0  (no formation damage/stimulation)
Completion:         Open-hole vertical well
Perforated interval: Full reservoir thickness (10 m)
```

---

### Injector Wells

#### Control Method
**Surface water injection rate control** with pressure constraints

#### Rate Operating Ranges

**Conservative:**
```
Rate per well:  800 - 1,200 m³/day  (5,030 - 7,545 STB/day)
```

**Moderate:**
```
Rate per well:  1,200 - 1,800 m³/day  (7,545 - 11,320 STB/day)
```

**Aggressive:**
```
Rate per well:  1,800 - 2,500 m³/day  (11,320 - 15,720 STB/day)
```

#### Absolute Constraints
```
Minimum rate/well:       400 m³/day  (2,515 STB/day)
Maximum rate/well:       2,500 m³/day  (15,720 STB/day)
Field injection min:     6,000 m³/day  (37,700 STB/day total)
Field injection max:     12,000 m³/day  (75,400 STB/day total)
Maximum inj pressure:    350 bara  (below fracture pressure)
```

**Rate Control Rationale:**
- Maintains voidage replacement (VRR ≈ 1.0 to 1.3)
- Prevents fracturing: BHP_inj < 350 bara
- Allows flexible sweep strategies
- Balanced injection to avoid premature breakthrough

#### Well Geometry
```
Wellbore radius:    0.1 m  (4 inches)
Skin factor:        0.0
Completion:         Open-hole vertical well
Injected interval:  Full reservoir thickness
```

---

## Geostatistical Methods

**Complete mathematical methodology documented in:**
[`../docs/GEOSTATISTICS_METHODOLOGY.md`](GEOSTATISTICS_METHODOLOGY.md)

The following provides a summary of the methods used. For detailed mathematical formulations, variogram theory, kriging equations, and algorithm pseudocode, refer to the full methodology document.

---

### Facies Generation

#### Method: Truncated Gaussian Simulation (TGS)
1. Generate correlated Gaussian random field using spherical variogram
2. Apply truncation thresholds based on facies proportions
3. Assign facies codes (1=Grainstone, 2=Packstone, 3=Wackestone, 4=Mudstone)

**Mathematical Details:** See [Section 6: Truncated Gaussian Simulation](GEOSTATISTICS_METHODOLOGY.md#6-truncated-gaussian-simulation-tgs) for the complete truncation algorithm and threshold calculations.

#### Parameters
```
Correlation length:    500 meters
Variogram type:        Spherical
Range (major axis):    500 m
Range (minor axis):    500 m  (isotropic)
Azimuth:               0° (N-S aligned, not rotated)
Random seed:           42  (reproducibility)
```

**Facies Transition Matrix:**
- Gradational contacts between facies
- Grainstone ↔ Packstone: Common
- Wackestone ↔ Mudstone: Common
- Grainstone ↔ Mudstone: Rare (requires transitional facies)

---

### Porosity Generation

#### Method: Sequential Gaussian Simulation (SGS)
- Conditioned on facies distributions
- Each facies has independent porosity distribution
- Spatially correlated within facies using simple kriging

**Mathematical Details:** See [Section 5: Sequential Gaussian Simulation](GEOSTATISTICS_METHODOLOGY.md#5-sequential-gaussian-simulation-sgs) for the complete algorithm including random path generation and sequential conditioning.

#### Parameters
```
Correlation length:    300 meters
Variogram type:        Spherical (γ(h) = C₀ + C·[1.5(h/a) - 0.5(h/a)³])
Distribution:          Truncated Gaussian (respects min/max)
Facies-dependent:      Yes
Random seed:           42
```

#### Facies Conditioning
For each facies, porosity is sampled from:
```
φ ~ N(μ_facies, σ_facies) truncated to [φ_min, φ_max]
```

**Kriging System:** See [Section 4: Kriging](GEOSTATISTICS_METHODOLOGY.md#4-kriging) for the matrix equations and variance calculations.

---

### Permeability Generation

#### Method: Log-normal Sequential Gaussian Simulation
- Ln(K) follows Gaussian distribution
- Conditioned on facies
- Spatial correlation in log-space

**Mathematical Details:** See [Section 8: Permeability Modeling](GEOSTATISTICS_METHODOLOGY.md#8-permeability-modeling) for log-normal transformation and facies-dependent distributions.

#### Parameters
```
Correlation length:    400 meters
Variogram type:        Spherical
Distribution:          Log-normal
Facies-dependent:      Yes
Anisotropy ratio:      Kz/Kx = 0.05 (vertical anisotropy)
Random seed:           42
```

#### Transformation
```
ln(K_x) ~ N(μ_ln_K, σ_ln_K) for each facies
K_x = exp(ln(K_x))
K_y = K_x  (horizontal isotropy for matrix permeability)
K_z = 0.05 × K_x  (vertical anisotropy)
```

**Note:** The above describes matrix (non-fractured) permeability. Fractures (Section 10.6) create horizontal anisotropy by applying different enhancement factors to Kx and Ky.

---

### Fracture Generation

#### Method: Discrete Fracture Network (DFN) Simplification
- Stochastic placement based on density
- Orientation-biased (preferential strike direction)
- Permeability enhancement in fractured cells

**Mathematical Details:** See [Section 9: Fracture Network Generation](GEOSTATISTICS_METHODOLOGY.md#9-fracture-network-generation) for the complete stochastic corridor algorithm.

#### Parameters
```
Fracture density:           2.1% of cells (actual)
Orientation mean:           45° from North
Orientation std dev:        20°
Enhancement factor:         10× to 100× matrix permeability
Clustering:                 Fractures tend to align in corridors
Random seed:                42
```

**Fracture Properties:**
- Not explicitly modeled as discrete objects
- Implemented as permeability multipliers
- No fracture aperture/length distribution
- Simplified representation suitable for training data

**Implementation:** Natural fractures in carbonates create preferential flow pathways. See the [fracture methodology section](GEOSTATISTICS_METHODOLOGY.md#9-fracture-network-generation) for details on how oriented corridors are generated and enhancement factors are applied

#### Anisotropic Permeability Enhancement

Fractures create **directional (anisotropic) permeability enhancement** using cos² and sin² weighting:

```
E_x = E_base · (cos²(θ) + 0.1 · sin²(θ))
E_y = E_base · (sin²(θ) + 0.1 · cos²(θ))

where:
  θ = angle from East (converted from North orientation)
  E_base = random enhancement factor (10-100×)
  0.1 = minimum multiplier for perpendicular direction
```

**Physical Meaning:**
- Flow **parallel** to fracture orientation: full enhancement (up to 100×)
- Flow **perpendicular** to fracture: reduced enhancement (10% of parallel)
- For N45°E ± 20° fractures: typical field-average Kx/Ky ≈ 1.1-1.5
- Individual fractured cells can show up to 10:1 anisotropy ratio

**Result:**
- Matrix permeability is horizontally isotropic (Kx = Ky)
- Fractured cells have anisotropic permeability (Kx ≠ Ky)
- Overall field shows moderate horizontal anisotropy

---

## Summary Statistics

### Actual Reservoir Realization

```
Grid:                     100 × 100 × 1 = 10,000 cells
Domain:                   5,000 m × 5,000 m × 10 m  (25 km²)
```

### Rock Properties

**Porosity:**
```
Mean:     0.195
Std:      0.052
Range:    [0.050, 0.300]
CV:       26.7%  (coefficient of variation)
```

**Permeability X (mD):**
```
Arithmetic mean:   128.7 mD
Geometric mean:    26.4 mD
Harmonic mean:     7.8 mD
Std Dev:           509.0 mD
P10:               2.3 mD
P50 (median):      40.8 mD
P90:               257.9 mD
Dykstra-Parsons:   0.89  (highly heterogeneous)
```

**Permeability Anisotropy:**
```
Kz/Kx ratio:       0.05  (strong vertical anisotropy)
Kx/Ky ratio:       ~1.03 (field average; matrix = 1.00, fractured cells show anisotropy)
```

### Facies Distribution (Actual)

| Facies      | Target | Actual | Cells   |
|-------------|--------|--------|---------|
| Grainstone  | 25%    | 26.9%  | 2,690   |
| Packstone   | 40%    | 39.5%  | 3,950   |
| Wackestone  | 25%    | 22.6%  | 2,260   |
| Mudstone    | 10%    | 11.0%  | 1,100   |

### Fractures
```
Fractured cells:    215  (2.1% of total)
Target density:     15% (fractures are clustered, not uniformly distributed)
```

### Well Statistics

**Producers (24 wells):**
```
Mean porosity at wells:     0.198  (slightly above average, geology-optimized)
Mean perm at wells:         156.3 mD  (above reservoir average)
Facies at producers:
  - Grainstone:  9 wells   (37.5%)
  - Packstone:   12 wells  (50.0%)
  - Wackestone:  3 wells   (12.5%)
  - Mudstone:    0 wells   (0%)  [optimized to avoid poor quality]
```

**Injectors (6 wells):**
```
Mean porosity at wells:     0.192
Mean perm at wells:         131.8 mD
Facies at injectors:
  - Grainstone:  2 wells
  - Packstone:   3 wells
  - Wackestone:  1 well
  - Mudstone:    0 wells
```

---

## Model Validation and Quality Checks

### Geological Realism
✓ Facies proportions match depositional model (25/40/25/10)
✓ Spatial correlation lengths consistent with carbonate platform scale
✓ Permeability-facies relationship honors rock quality trends
✓ Anisotropy ratio (Kz/Kx = 0.05) typical for layered carbonates

### Petrophysical Consistency
✓ Porosity ranges within carbonate reservoir bounds (5-30%)
✓ Permeability log-normally distributed (realistic for carbonates)
✓ High heterogeneity (Dykstra-Parsons = 0.89) representative of carbonates
✓ No unphysical property values (all within reservoir bounds)

### Fluid Properties
✓ Oil undersaturated at initial conditions (P_init = 234 bara > P_bubble = 179 bara)
✓ PVT properties consistent with 35° API oil
✓ Water salinity (100,000 ppm) typical for formation brine
✓ Viscosity ratio (μ_o/μ_w = 4.0) favorable for waterflooding

### Well Placement
✓ Minimum spacing constraint (500 m) honored
✓ Producers preferentially located in high-quality rock
✓ Areal coverage balanced across reservoir
✓ Injector-producer geometry supports good sweep

---

## File Outputs

### Static Model Files
```
comprehensive_static_properties.png  - 9-panel visualization of all properties
static_model.npz                     - NumPy compressed archive with all data
model_summary.txt                    - Text summary of reservoir statistics
```

### Configuration Files
```
enhanced_reservoir_config.yaml       - Complete model specification
well_locations.csv                   - Well coordinates and properties
```

### Simulation Results (400 Scenarios)
```
simulation_results/SCENARIO_XXXX/    - OPM Flow outputs
  ├── *.UNSMRY                       - Time-series well data
  ├── *.EGRID                        - Grid geometry
  ├── *.INIT                         - Initial conditions
  └── *.UNRST                        - Restart files (dynamic properties)
```

---

## References and Industry Standards

### Carbonate Sedimentology
- Dunham, R.J. (1962): Classification of carbonate rocks
- Lucia, F.J. (2007): Carbonate Reservoir Characterization, 2nd Edition

### Petrophysics
- Tiab & Donaldson (2016): Petrophysics: Theory and Practice of Measuring Reservoir Rock Properties
- Schlumberger (2013): Carbonate Reservoirs Log Interpretation Charts

### Relative Permeability
- Corey, A.T. (1954): The interrelation between gas and oil relative permeabilities
- Brooks & Corey (1964): Hydraulic properties of porous media

### Waterflooding
- Craig, F.F. (1971): The Reservoir Engineering Aspects of Waterflooding
- Willhite, G.P. (1986): Waterflooding (SPE Textbook Series Vol. 3)

### OPM Flow Simulator
- Open Porous Media Initiative: https://opm-project.org
- OPM Flow User Manual: Industry-standard Eclipse-compatible reservoir simulator

---

**Document Version:** 1.0
**Last Updated:** November 2025
**Model Configuration:** enhanced_carbonate_model_optimized
**Associated with:** GNN-LSTM Surrogate Training (400 scenarios)
