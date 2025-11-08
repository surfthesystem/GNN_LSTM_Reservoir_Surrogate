"""
Publication-Quality PCA Visualization for LHS Parameter Coverage

Creates a 2-panel figure demonstrating Latin Hypercube Sampling coverage
across the full 121-dimensional parameter space:
- 24 producers × 4 time periods = 96 BHP parameters
- 6 injectors × 4 time periods = 24 BHP parameters
- 1 VRR parameter
- Total: 121 dimensions

Panel 1: PCA biplot (2D projection colored by recovery factor)
Panel 2: Top parameter loadings on PC1 and PC2
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial import ConvexHull

# Style settings
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['font.size'] = 10

print("="*70)
print("PCA VISUALIZATION - LHS PARAMETER SPACE COVERAGE")
print("="*70)

# Load all scenarios
print("\nLoading scenario data...")
data_path = Path('ml/data/npz_scenarios')
scenario_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])[:400]

# Load static model to calculate STOIIP for recovery factor
try:
    static_model = np.load('opm_simulator/enhanced_carbonate_model_optimized/static_model.npz',
                          allow_pickle=True)
    porosity = static_model['porosity']
    nx, ny, nz = int(static_model['nx']), int(static_model['ny']), int(static_model['nz'])
    dx, dy, dz = float(static_model['dx']), float(static_model['dy']), float(static_model['dz'])

    bulk_volume = nx * ny * nz * dx * dy * dz
    pore_volume = bulk_volume * np.mean(porosity)
    oil_volume = pore_volume * (1 - 0.2)  # 80% oil saturation
    stoiip = oil_volume / 1.2  # Stock tank conditions
    print(f"  STOIIP: {stoiip:,.0f} m³")
except Exception as e:
    print(f"  Warning: Could not load STOIIP: {e}")
    stoiip = 24000  # Fallback

# Extract full parameter vectors for all scenarios
parameter_matrix = []
recovery_factors = []
feature_names = []

# Build feature names
for i in range(24):
    for period, name in enumerate(['Yr0-1', 'Yr1-2', 'Yr2-3', 'Yr3-5']):
        feature_names.append(f'Prod{i}_{name}')
for i in range(6):
    for period, name in enumerate(['Yr0-1', 'Yr1-2', 'Yr2-3', 'Yr3-5']):
        feature_names.append(f'Inj{i}_{name}')
feature_names.append('VRR')

print(f"  Feature dimension: {len(feature_names)}")

stb_to_m3 = 0.159
for i, scenario_dir in enumerate(scenario_dirs):
    if i % 100 == 0:
        print(f"  Processing scenario {i+1}/400...")

    npz_file = scenario_dir / f'{scenario_dir.name}.npz'
    if not npz_file.exists():
        continue

    try:
        data = np.load(npz_file, allow_pickle=True)

        # Extract BHP for all wells individually
        producer_bhp = data['producer_bhp_bara']  # (24, T)
        injector_bhp = data['injector_bhp_bara']  # (6, T)

        # Time periods for averaging
        time_periods = [
            (0, 8),   # Year 0-1
            (8, 16),  # Year 1-2
            (16, 24), # Year 2-3
            (24, 31), # Year 3-5
        ]

        # Build parameter vector for this scenario
        params = []

        # Producer BHP for each well
        for well_idx in range(24):
            for start, end in time_periods:
                avg_bhp = np.mean(producer_bhp[well_idx, start:end])
                params.append(avg_bhp)

        # Injector BHP for each well
        for well_idx in range(6):
            for start, end in time_periods:
                avg_bhp = np.mean(injector_bhp[well_idx, start:end])
                params.append(avg_bhp)

        # VRR estimate and recovery factor
        oil_rates = data['well_oil_rate_stb'][:24, :] * stb_to_m3  # (24, T) in m³/day
        water_rates = data['well_water_rate_stb'][:24, :] * stb_to_m3  # (24, T) in m³/day
        time_days = data['t'] if 't' in data else np.arange(31)  # Time in days

        # Integrate rates over time to get cumulative production
        # Sum field rate at each timestep, then integrate
        field_oil_rate = np.sum(oil_rates, axis=0)  # (T,) field rate at each time
        field_water_rate = np.sum(water_rates, axis=0)  # (T,)

        # Trapezoidal integration: cumulative = integral of rate * dt
        total_oil_cumulative = np.trapz(field_oil_rate, time_days)  # m³
        total_water_cumulative = np.trapz(field_water_rate, time_days)  # m³

        vrr_est = 1.0 + (total_water_cumulative / (total_oil_cumulative + 1e-6)) * 0.15
        vrr_est = np.clip(vrr_est, 1.0, 1.3)
        params.append(vrr_est)

        parameter_matrix.append(params)

        # Calculate recovery factor for coloring
        rf = (total_oil_cumulative / stoiip) * 100
        recovery_factors.append(rf)

    except Exception as e:
        print(f"  Warning: Could not process {scenario_dir.name}: {e}")
        continue

parameter_matrix = np.array(parameter_matrix)  # (n_scenarios, 121)
recovery_factors = np.array(recovery_factors)

print(f"\n✓ Loaded {len(parameter_matrix)} scenarios")
print(f"  Parameter matrix shape: {parameter_matrix.shape}")
print(f"  Recovery factor range: {recovery_factors.min():.1f}% - {recovery_factors.max():.1f}%")

# Standardize features for PCA (manual implementation)
print("\nPerforming PCA...")
X_mean = np.mean(parameter_matrix, axis=0)
X_std = np.std(parameter_matrix, axis=0)
X_scaled = (parameter_matrix - X_mean) / (X_std + 1e-8)

# Compute covariance matrix and eigenvalues
cov_matrix = np.cov(X_scaled.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort by eigenvalues (descending)
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Keep top 10 components
n_components = 10
components = eigenvectors[:, :n_components]
X_pca = X_scaled @ components

# Calculate variance explained
total_variance = np.sum(eigenvalues)
explained_variance_ratio = eigenvalues / total_variance

print(f"  PC1 variance explained: {explained_variance_ratio[0]*100:.1f}%")
print(f"  PC2 variance explained: {explained_variance_ratio[1]*100:.1f}%")
print(f"  PC1+PC2 total: {(explained_variance_ratio[0] + explained_variance_ratio[1])*100:.1f}%")

# Create 2-panel figure
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
fig.suptitle('Latin Hypercube Sampling - Parameter Space Coverage (121 Dimensions)',
             fontsize=18, fontweight='bold', y=0.98)

# =======================
# Panel 1: PCA Biplot
# =======================
ax1 = axes[0]

# Plot convex hull to show coverage boundary
try:
    hull = ConvexHull(X_pca[:, :2])
    for simplex in hull.simplices:
        ax1.plot(X_pca[simplex, 0], X_pca[simplex, 1], 'k-', alpha=0.2, linewidth=1)
    ax1.fill(X_pca[hull.vertices, 0], X_pca[hull.vertices, 1],
            alpha=0.05, color='gray', label='Parameter Space Boundary')
except Exception as e:
    print(f"  Note: Could not compute convex hull: {e}")

# Scatter plot colored by recovery factor
scatter = ax1.scatter(X_pca[:, 0], X_pca[:, 1],
                     c=recovery_factors,
                     cmap='RdYlGn',
                     s=50,
                     alpha=0.6,
                     edgecolor='black',
                     linewidth=0.5,
                     vmin=recovery_factors.min(),
                     vmax=recovery_factors.max())

ax1.set_xlabel(f'PC1 ({explained_variance_ratio[0]*100:.1f}% variance)',
              fontsize=13, fontweight='bold')
ax1.set_ylabel(f'PC2 ({explained_variance_ratio[1]*100:.1f}% variance)',
              fontsize=13, fontweight='bold')
ax1.set_title('PCA Biplot: 400 LHS Scenarios', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0, color='k', linewidth=0.5, alpha=0.3)
ax1.axvline(x=0, color='k', linewidth=0.5, alpha=0.3)

# Colorbar
cbar = plt.colorbar(scatter, ax=ax1)
cbar.set_label('Recovery Factor (%)', fontsize=11, fontweight='bold')

# Add text annotation
ax1.text(0.02, 0.98,
        f'121 parameters:\n' +
        f'• 24 producers × 4 periods = 96\n' +
        f'• 6 injectors × 4 periods = 24\n' +
        f'• VRR = 1\n' +
        f'Total variance captured: {(explained_variance_ratio[0] + explained_variance_ratio[1])*100:.1f}%',
        transform=ax1.transAxes,
        fontsize=9,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# =======================
# Panel 2: Top Parameter Loadings
# =======================
ax2 = axes[1]

# Get loadings for PC1 and PC2
loadings_pc1 = components[:, 0]  # First principal component
loadings_pc2 = components[:, 1]  # Second principal component

# Find top 15 parameters by absolute loading magnitude for each PC
top_idx_pc1 = np.argsort(np.abs(loadings_pc1))[-15:][::-1]
top_idx_pc2 = np.argsort(np.abs(loadings_pc2))[-15:][::-1]

# Combine and get unique top parameters
all_top_idx = np.unique(np.concatenate([top_idx_pc1, top_idx_pc2]))[:20]

# Create grouped bar chart
x_pos = np.arange(len(all_top_idx))
width = 0.35

pc1_vals = [loadings_pc1[i] for i in all_top_idx]
pc2_vals = [loadings_pc2[i] for i in all_top_idx]
labels = [feature_names[i] for i in all_top_idx]

bars1 = ax2.barh(x_pos - width/2, pc1_vals, width,
                label='PC1', color='steelblue', alpha=0.8, edgecolor='black')
bars2 = ax2.barh(x_pos + width/2, pc2_vals, width,
                label='PC2', color='coral', alpha=0.8, edgecolor='black')

ax2.set_yticks(x_pos)
ax2.set_yticklabels(labels, fontsize=9)
ax2.set_xlabel('Loading Magnitude', fontsize=13, fontweight='bold')
ax2.set_title('Top 20 Parameter Loadings on PC1 and PC2', fontsize=14, fontweight='bold')
ax2.axvline(x=0, color='k', linewidth=1, alpha=0.5)
ax2.legend(loc='lower right', fontsize=11)
ax2.grid(True, alpha=0.3, axis='x')

# Invert y-axis so top parameter is at top
ax2.invert_yaxis()

plt.tight_layout()

# Save
output_path = Path('results/lhs_analysis')
output_path.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path / 'lhs_pca_coverage.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: results/lhs_analysis/lhs_pca_coverage.png")
plt.close()

# Print summary statistics
print("\n" + "="*70)
print("PCA SUMMARY")
print("="*70)
print(f"Total variance explained by PC1-PC10:")
for i in range(10):
    cumsum = np.sum(explained_variance_ratio[:i+1]) * 100
    print(f"  PC1-PC{i+1}: {cumsum:.1f}%")

print("\nTop 5 parameters by loading magnitude on PC1:")
for i, idx in enumerate(top_idx_pc1[:5]):
    print(f"  {i+1}. {feature_names[idx]}: {loadings_pc1[idx]:.3f}")

print("\nTop 5 parameters by loading magnitude on PC2:")
for i, idx in enumerate(top_idx_pc2[:5]):
    print(f"  {i+1}. {feature_names[idx]}: {loadings_pc2[idx]:.3f}")

print("\n" + "="*70)
print("VISUALIZATION COMPLETE")
print("="*70)
