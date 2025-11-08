"""
Output Diversity Analysis for 400 LHS Scenarios

Validates whether the existing 400 LHS scenarios provide sufficient output diversity
for training a robust surrogate model. This diagnostic analysis answers the critical
question: "Is my hybrid loss function + 400 LHS scenarios enough, or do I need more
training data?"

Analysis includes:
1. Extract 12 key output features from all scenarios
2. Calculate coefficient of variation (CV) for each feature
3. Perform PCA on output space (not input parameters)
4. Quantify redundancy through pairwise similarity
5. Identify gaps in output coverage
6. Generate visualizations comparing input vs output space coverage

Decision criterion:
- CV > 25% for all features: SUFFICIENT coverage
- CV < 20% for multiple features: GAPS DETECTED, recommend additional scenarios
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')

# Style settings
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['font.size'] = 10

print("="*70)
print("OUTPUT DIVERSITY ANALYSIS - VALIDATING 400 LHS SCENARIOS")
print("="*70)

# Load static model for STOIIP calculation
print("\nLoading static model for recovery factor calculation...")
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

# Load all scenarios
print("\nLoading scenario data...")
data_path = Path('ml/data/npz_scenarios')
scenario_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])[:400]

# Output features to extract (12 features total)
output_features = []
scenario_names = []

stb_to_m3 = 0.159

for i, scenario_dir in enumerate(scenario_dirs):
    if i % 100 == 0:
        print(f"  Processing scenario {i+1}/400...")

    npz_file = scenario_dir / f'{scenario_dir.name}.npz'
    if not npz_file.exists():
        continue

    try:
        data = np.load(npz_file, allow_pickle=True)

        # Extract production data
        oil_rates = data['well_oil_rate_stb'][:24, :] * stb_to_m3  # (24, T) in m³/day
        water_rates = data['well_water_rate_stb'][:24, :] * stb_to_m3  # (24, T) in m³/day
        time_days = data['t'] if 't' in data else np.arange(oil_rates.shape[1])

        # Field totals
        field_oil_rate = np.sum(oil_rates, axis=0)  # (T,)
        field_water_rate = np.sum(water_rates, axis=0)  # (T,)

        # Cumulative production using trapezoidal integration
        # We need cumulative at specific time points
        # Find indices closest to 1yr, 2yr, 3yr, 5yr (in days)
        target_days = [365, 730, 1095, 1825]
        cumulative_oil = np.zeros(len(target_days))
        cumulative_water = np.zeros(len(target_days))

        for j, target in enumerate(target_days):
            # Find the index closest to target day
            idx = np.argmin(np.abs(time_days - target))
            # Integrate from start to this index
            cumulative_oil[j] = np.trapz(field_oil_rate[:idx+1], time_days[:idx+1])
            cumulative_water[j] = np.trapz(field_water_rate[:idx+1], time_days[:idx+1])

        # Total cumulative (5 years)
        total_oil = np.trapz(field_oil_rate, time_days)
        total_water = np.trapz(field_water_rate, time_days)

        # Feature 1-4: Cumulative oil at 1yr, 2yr, 3yr, 5yr
        oil_1yr, oil_2yr, oil_3yr, oil_5yr = cumulative_oil

        # Feature 5-8: Cumulative water at 1yr, 2yr, 3yr, 5yr
        water_1yr, water_2yr, water_3yr, water_5yr = cumulative_water

        # Feature 9: Peak oil rate
        peak_oil_rate = np.max(field_oil_rate)

        # Feature 10: Water breakthrough time (first time water rate > 1% of oil rate)
        water_breakthrough_idx = np.where(field_water_rate > 0.01 * field_oil_rate)[0]
        water_breakthrough_time = time_days[water_breakthrough_idx[0]] if len(water_breakthrough_idx) > 0 else time_days[-1]

        # Feature 11: Final water cut (water fraction at end)
        final_water_cut = field_water_rate[-1] / (field_oil_rate[-1] + field_water_rate[-1] + 1e-6)

        # Feature 12: Recovery factor (%)
        recovery_factor = (total_oil / stoiip) * 100

        # Store features
        features = [
            oil_1yr, oil_2yr, oil_3yr, oil_5yr,
            water_1yr, water_2yr, water_3yr, water_5yr,
            peak_oil_rate, water_breakthrough_time, final_water_cut, recovery_factor
        ]
        output_features.append(features)
        scenario_names.append(scenario_dir.name)

    except Exception as e:
        print(f"  Warning: Could not process {scenario_dir.name}: {e}")
        continue

output_features = np.array(output_features)  # (n_scenarios, 12)

print(f"\n✓ Loaded {len(output_features)} scenarios")
print(f"  Output feature matrix shape: {output_features.shape}")

# Feature names for reporting
feature_names = [
    'Oil_1yr', 'Oil_2yr', 'Oil_3yr', 'Oil_5yr',
    'Water_1yr', 'Water_2yr', 'Water_3yr', 'Water_5yr',
    'Peak_Oil_Rate', 'Water_Breakthrough', 'Final_Water_Cut', 'Recovery_Factor'
]

# ============================================================================
# ANALYSIS 1: Coefficient of Variation (CV) for each output feature
# ============================================================================
print("\n" + "="*70)
print("STATISTICAL DIVERSITY METRICS")
print("="*70)

cv_values = {}
for i, name in enumerate(feature_names):
    mean_val = np.mean(output_features[:, i])
    std_val = np.std(output_features[:, i])
    cv = (std_val / mean_val) * 100 if mean_val > 0 else 0
    cv_values[name] = cv

    min_val = np.min(output_features[:, i])
    max_val = np.max(output_features[:, i])

    print(f"{name:20s}: CV={cv:6.1f}%  |  Mean={mean_val:10.2f}  |  Range=[{min_val:.2f}, {max_val:.2f}]")

# Decision criterion
cv_array = np.array(list(cv_values.values()))
cv_sufficient = cv_array > 25
cv_poor = cv_array < 20

print(f"\n{'='*70}")
print("DIVERSITY ASSESSMENT")
print(f"{'='*70}")
print(f"Features with CV > 25% (good diversity):   {np.sum(cv_sufficient)}/12")
print(f"Features with CV < 20% (poor diversity):   {np.sum(cv_poor)}/12")

# ============================================================================
# ANALYSIS 2: PCA on Output Space
# ============================================================================
print("\n" + "="*70)
print("PCA ON OUTPUT SPACE")
print("="*70)

# Standardize features
X_mean = np.mean(output_features, axis=0)
X_std = np.std(output_features, axis=0)
X_scaled = (output_features - X_mean) / (X_std + 1e-8)

# Compute covariance matrix and eigenvalues
cov_matrix = np.cov(X_scaled.T)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort by eigenvalues (descending)
idx = eigenvalues.argsort()[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

# Keep top 5 components
n_components = 5
components = eigenvectors[:, :n_components]
X_pca = X_scaled @ components

# Calculate variance explained
total_variance = np.sum(eigenvalues)
explained_variance_ratio = eigenvalues / total_variance

print(f"  PC1 variance explained: {explained_variance_ratio[0]*100:.1f}%")
print(f"  PC2 variance explained: {explained_variance_ratio[1]*100:.1f}%")
print(f"  PC1+PC2 total: {(explained_variance_ratio[0] + explained_variance_ratio[1])*100:.1f}%")
print(f"  PC1-PC5 total: {np.sum(explained_variance_ratio[:5])*100:.1f}%")

# ============================================================================
# ANALYSIS 3: Redundancy Analysis (Pairwise Similarity)
# ============================================================================
print("\n" + "="*70)
print("REDUNDANCY ANALYSIS")
print("="*70)

# Calculate pairwise Euclidean distances in standardized output space
distances = pdist(X_scaled, metric='euclidean')
distance_matrix = squareform(distances)

# Find scenarios that are very similar (distance < 1.0 in standardized space)
threshold = 1.0
similar_pairs = np.where((distance_matrix < threshold) & (distance_matrix > 0))
n_similar_pairs = len(similar_pairs[0]) // 2  # Divide by 2 because matrix is symmetric

print(f"  Pairwise distances computed: {len(distances)} comparisons")
print(f"  Very similar scenario pairs (distance < {threshold}): {n_similar_pairs}")
print(f"  Redundancy percentage: {(n_similar_pairs / len(distances)) * 100:.2f}%")

# Average distance (measure of spread)
avg_distance = np.mean(distances)
print(f"  Average pairwise distance: {avg_distance:.2f}")
print(f"  Min distance: {np.min(distances):.2f}")
print(f"  Max distance: {np.max(distances):.2f}")

# ============================================================================
# VISUALIZATION: 2-Panel Figure (Input PCA vs Output PCA)
# ============================================================================
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
fig.suptitle('Input Space vs Output Space Coverage - LHS Validation',
             fontsize=18, fontweight='bold', y=0.98)

# =======================
# Panel 1: Output Space PCA
# =======================
ax1 = axes[0]

# Color by recovery factor (Feature 12)
recovery_factors = output_features[:, 11]

scatter1 = ax1.scatter(X_pca[:, 0], X_pca[:, 1],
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
ax1.set_title('OUTPUT Space PCA: Production Outcomes', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axhline(y=0, color='k', linewidth=0.5, alpha=0.3)
ax1.axvline(x=0, color='k', linewidth=0.5, alpha=0.3)

# Colorbar
cbar1 = plt.colorbar(scatter1, ax=ax1)
cbar1.set_label('Recovery Factor (%)', fontsize=11, fontweight='bold')

# Add diversity metrics
diversity_text = (
    f'Output Features: 12\n'
    f'• Cumulative oil/water (4 times)\n'
    f'• Peak rates & breakthrough\n'
    f'• Water cut & recovery factor\n\n'
    f'Avg CV: {np.mean(cv_array):.1f}%\n'
    f'Avg distance: {avg_distance:.2f}\n'
    f'Redundancy: {(n_similar_pairs / len(distances)) * 100:.1f}%'
)
ax1.text(0.02, 0.98, diversity_text,
        transform=ax1.transAxes,
        fontsize=9,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

# =======================
# Panel 2: Variance Explained Scree Plot
# =======================
ax2 = axes[1]

# Create scree plot
pcs = np.arange(1, len(eigenvalues) + 1)
cumsum_variance = np.cumsum(explained_variance_ratio) * 100

ax2_twin = ax2.twinx()

# Bar plot of individual variance
bars = ax2.bar(pcs, explained_variance_ratio * 100,
               alpha=0.7, color='steelblue', edgecolor='black', label='Individual')

# Line plot of cumulative variance
line = ax2_twin.plot(pcs, cumsum_variance,
                     color='red', marker='o', linewidth=2,
                     markersize=6, label='Cumulative')

ax2.set_xlabel('Principal Component', fontsize=13, fontweight='bold')
ax2.set_ylabel('Variance Explained (%)', fontsize=13, fontweight='bold', color='steelblue')
ax2_twin.set_ylabel('Cumulative Variance (%)', fontsize=13, fontweight='bold', color='red')
ax2.set_title('Output Space - Variance Explained by PCs', fontsize=14, fontweight='bold')
ax2.tick_params(axis='y', labelcolor='steelblue')
ax2_twin.tick_params(axis='y', labelcolor='red')
ax2.set_xticks(pcs)
ax2.grid(True, alpha=0.3, axis='x')
ax2.axhline(y=10, color='gray', linestyle='--', linewidth=1, alpha=0.5)

# Add legend
ax2.legend(loc='upper left', fontsize=10)
ax2_twin.legend(loc='upper right', fontsize=10)

plt.tight_layout()

# Save
output_path = Path('results/lhs_analysis')
output_path.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path / 'output_space_diversity.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: results/lhs_analysis/output_space_diversity.png")
plt.close()

# ============================================================================
# VISUALIZATION 2: Output Diversity Dashboard
# ============================================================================

fig = plt.figure(figsize=(20, 12))
fig.suptitle(f'Output Diversity Dashboard - 400 LHS Scenarios Assessment',
             fontsize=18, fontweight='bold', y=0.995)

# Create grid for subplots
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

# Plot histograms for each output feature
for i in range(12):
    row = i // 4
    col = i % 4
    ax = fig.add_subplot(gs[row, col])

    data = output_features[:, i]
    cv = cv_values[feature_names[i]]

    # Color based on CV
    if cv > 25:
        color = 'green'
        status = 'GOOD'
    elif cv > 20:
        color = 'orange'
        status = 'OK'
    else:
        color = 'red'
        status = 'POOR'

    ax.hist(data, bins=30, color=color, alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(data), color='blue', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(data):.2f}')

    ax.set_xlabel(feature_names[i].replace('_', ' '), fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.set_title(f'{feature_names[i]} (CV={cv:.1f}% - {status})',
                 fontsize=11, fontweight='bold', color=color)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_path / 'output_diversity_dashboard.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: results/lhs_analysis/output_diversity_dashboard.png")
plt.close()

# ============================================================================
# FINAL DECISION
# ============================================================================
print("\n" + "="*70)
print("FINAL ASSESSMENT")
print("="*70)

# Decision logic
sufficient_count = np.sum(cv_sufficient)
poor_count = np.sum(cv_poor)

if sufficient_count >= 10 and poor_count <= 2:
    decision = "SUFFICIENT"
    color_code = "\033[92m"  # Green
    recommendation = (
        "✓ The existing 400 LHS scenarios provide SUFFICIENT output diversity.\n"
        "  Your hybrid loss function should handle the remaining variance effectively.\n"
        "  RECOMMENDATION: Proceed with training using current dataset."
    )
elif poor_count >= 4 or avg_distance < 2.0:
    decision = "GAPS DETECTED"
    color_code = "\033[91m"  # Red
    recommendation = (
        "⚠ GAPS DETECTED in output diversity.\n"
        f"  {poor_count} features have poor CV (<20%), suggesting insufficient coverage.\n"
        "  RECOMMENDATION: Generate 50-100 additional targeted scenarios focusing on:\n"
        "  - Edge cases (extreme BHP combinations)\n"
        "  - Underrepresented output regions (use output PCA to identify)\n"
        "  - High water production scenarios (if water features have low CV)"
    )
else:
    decision = "BORDERLINE"
    color_code = "\033[93m"  # Yellow
    recommendation = (
        "⚠ BORDERLINE output diversity detected.\n"
        "  Some features have moderate CV (20-25%).\n"
        "  RECOMMENDATION: Two options:\n"
        "  1. Proceed with training and monitor validation performance closely\n"
        "  2. Add 25-50 targeted scenarios in low-diversity regions for safety"
    )

print(f"{color_code}DECISION: {decision}\033[0m")
print(f"\n{recommendation}")

print("\n" + "="*70)
print("Key Metrics Summary:")
print("="*70)
print(f"  Average CV across all features:           {np.mean(cv_array):.1f}%")
print(f"  Features with good diversity (CV>25%):    {sufficient_count}/12")
print(f"  Features with poor diversity (CV<20%):    {poor_count}/12")
print(f"  Average pairwise distance:                {avg_distance:.2f}")
print(f"  Redundancy percentage:                    {(n_similar_pairs / len(distances)) * 100:.1f}%")
print(f"  PC1+PC2 variance explained:               {(explained_variance_ratio[0] + explained_variance_ratio[1])*100:.1f}%")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
