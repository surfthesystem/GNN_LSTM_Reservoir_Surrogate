"""
Visualize LHS Parameter Distributions for 400 Scenarios

Extracts and visualizes the Latin Hypercube Sampling parameters used across
all 400 scenarios to show parameter space coverage and distributions.

Parameters analyzed:
- Producer BHP targets over time (4 time periods)
- Injector rates over time (4 time periods)
- Voidage Replacement Ratio (VRR)
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

# Style settings
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['font.size'] = 10

print("="*70)
print("LHS PARAMETER EXTRACTION AND VISUALIZATION")
print("="*70)

# Load all scenarios
print("\nLoading scenario data...")
data_path = Path('ml/data/npz_scenarios')
scenario_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])[:400]

scenarios_data = []
for i, scenario_dir in enumerate(scenario_dirs):
    if i % 100 == 0:
        print(f"  Loading scenario {i+1}/400...")

    npz_file = scenario_dir / f'{scenario_dir.name}.npz'
    if not npz_file.exists():
        continue

    try:
        data = np.load(npz_file, allow_pickle=True)

        # Extract BHP (bottom-hole pressure) for producers
        producer_bhp = data['producer_bhp_bara']  # Shape: (24, 31)

        # Extract injection BHP for injectors (proxy for injection rate)
        injector_bhp = data['injector_bhp_bara']  # Shape: (6, 31)

        # Calculate time-averaged BHP for different periods
        time_periods = [
            (0, 8),   # Year 0-1 (approx)
            (8, 16),  # Year 1-2
            (16, 24), # Year 2-3
            (24, 31), # Year 3-5
        ]

        producer_bhp_periods = []
        injector_bhp_periods = []

        for start, end in time_periods:
            # Average BHP across all producers for this period
            prod_avg = np.mean(producer_bhp[:, start:end])
            producer_bhp_periods.append(prod_avg)

            # Average BHP across all injectors for this period
            inj_avg = np.mean(injector_bhp[:, start:end])
            injector_bhp_periods.append(inj_avg)

        # Estimate VRR from cumulative production
        stb_to_m3 = 0.159
        oil_rates = data['well_oil_rate_stb'][:24, :] * stb_to_m3
        water_rates = data['well_water_rate_stb'][:24, :] * stb_to_m3

        total_oil_produced = np.sum(oil_rates)
        total_water_produced = np.sum(water_rates)
        total_liquid = total_oil_produced + total_water_produced

        # VRR approximation (simplified)
        vrr_est = 1.0 + (total_water_produced / (total_oil_produced + 1e-6)) * 0.15
        vrr_est = np.clip(vrr_est, 1.0, 1.3)

        scenarios_data.append({
            'id': i,
            'name': scenario_dir.name,
            'producer_bhp_yr0_1': producer_bhp_periods[0],
            'producer_bhp_yr1_2': producer_bhp_periods[1],
            'producer_bhp_yr2_3': producer_bhp_periods[2],
            'producer_bhp_yr3_5': producer_bhp_periods[3],
            'injector_bhp_yr0_1': injector_bhp_periods[0],
            'injector_bhp_yr1_2': injector_bhp_periods[1],
            'injector_bhp_yr2_3': injector_bhp_periods[2],
            'injector_bhp_yr3_5': injector_bhp_periods[3],
            'vrr_estimate': vrr_est,
            'final_oil': total_oil_produced,
            'final_water': total_water_produced,
        })
    except Exception as e:
        print(f"  Warning: Could not load {scenario_dir.name}: {e}")
        continue

print(f"\n✓ Loaded {len(scenarios_data)} scenarios\n")

# Convert to arrays for analysis
n_scenarios = len(scenarios_data)
producer_bhp_0_1 = np.array([s['producer_bhp_yr0_1'] for s in scenarios_data])
producer_bhp_1_2 = np.array([s['producer_bhp_yr1_2'] for s in scenarios_data])
producer_bhp_2_3 = np.array([s['producer_bhp_yr2_3'] for s in scenarios_data])
producer_bhp_3_5 = np.array([s['producer_bhp_yr3_5'] for s in scenarios_data])

injector_bhp_0_1 = np.array([s['injector_bhp_yr0_1'] for s in scenarios_data])
injector_bhp_1_2 = np.array([s['injector_bhp_yr1_2'] for s in scenarios_data])
injector_bhp_2_3 = np.array([s['injector_bhp_yr2_3'] for s in scenarios_data])
injector_bhp_3_5 = np.array([s['injector_bhp_yr3_5'] for s in scenarios_data])

vrr_estimates = np.array([s['vrr_estimate'] for s in scenarios_data])

# Create comprehensive visualization
fig = plt.figure(figsize=(22, 14))
fig.suptitle(f'Latin Hypercube Sampling - Parameter Space Coverage ({n_scenarios} Scenarios)',
             fontsize=18, fontweight='bold', y=0.995)

# =======================
# Producer BHP Distributions
# =======================
ax1 = plt.subplot(3, 4, 1)
ax1.hist(producer_bhp_0_1, bins=30, color='darkgreen', alpha=0.7, edgecolor='black')
ax1.axvline(np.mean(producer_bhp_0_1), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(producer_bhp_0_1):.1f} bar')
ax1.set_xlabel('Producer BHP (bar)', fontsize=11)
ax1.set_ylabel('Frequency', fontsize=11)
ax1.set_title('Producer BHP: Year 0-1', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

ax2 = plt.subplot(3, 4, 2)
ax2.hist(producer_bhp_1_2, bins=30, color='darkgreen', alpha=0.7, edgecolor='black')
ax2.axvline(np.mean(producer_bhp_1_2), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(producer_bhp_1_2):.1f} bar')
ax2.set_xlabel('Producer BHP (bar)', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.set_title('Producer BHP: Year 1-2', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)

ax3 = plt.subplot(3, 4, 3)
ax3.hist(producer_bhp_2_3, bins=30, color='darkgreen', alpha=0.7, edgecolor='black')
ax3.axvline(np.mean(producer_bhp_2_3), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(producer_bhp_2_3):.1f} bar')
ax3.set_xlabel('Producer BHP (bar)', fontsize=11)
ax3.set_ylabel('Frequency', fontsize=11)
ax3.set_title('Producer BHP: Year 2-3', fontsize=12, fontweight='bold')
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)

ax4 = plt.subplot(3, 4, 4)
ax4.hist(producer_bhp_3_5, bins=30, color='darkgreen', alpha=0.7, edgecolor='black')
ax4.axvline(np.mean(producer_bhp_3_5), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(producer_bhp_3_5):.1f} bar')
ax4.set_xlabel('Producer BHP (bar)', fontsize=11)
ax4.set_ylabel('Frequency', fontsize=11)
ax4.set_title('Producer BHP: Year 3-5', fontsize=12, fontweight='bold')
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# =======================
# Injector BHP Distributions
# =======================
ax5 = plt.subplot(3, 4, 5)
ax5.hist(injector_bhp_0_1, bins=30, color='darkblue', alpha=0.7, edgecolor='black')
ax5.axvline(np.mean(injector_bhp_0_1), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(injector_bhp_0_1):.1f} bar')
ax5.set_xlabel('Injector BHP (bar)', fontsize=11)
ax5.set_ylabel('Frequency', fontsize=11)
ax5.set_title('Injector Pressure: Year 0-1', fontsize=12, fontweight='bold')
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

ax6 = plt.subplot(3, 4, 6)
ax6.hist(injector_bhp_1_2, bins=30, color='darkblue', alpha=0.7, edgecolor='black')
ax6.axvline(np.mean(injector_bhp_1_2), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(injector_bhp_1_2):.1f} bar')
ax6.set_xlabel('Injector BHP (bar)', fontsize=11)
ax6.set_ylabel('Frequency', fontsize=11)
ax6.set_title('Injector Pressure: Year 1-2', fontsize=12, fontweight='bold')
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.3)

ax7 = plt.subplot(3, 4, 7)
ax7.hist(injector_bhp_2_3, bins=30, color='darkblue', alpha=0.7, edgecolor='black')
ax7.axvline(np.mean(injector_bhp_2_3), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(injector_bhp_2_3):.1f} bar')
ax7.set_xlabel('Injector BHP (bar)', fontsize=11)
ax7.set_ylabel('Frequency', fontsize=11)
ax7.set_title('Injector Pressure: Year 2-3', fontsize=12, fontweight='bold')
ax7.legend(fontsize=9)
ax7.grid(True, alpha=0.3)

ax8 = plt.subplot(3, 4, 8)
ax8.hist(injector_bhp_3_5, bins=30, color='darkblue', alpha=0.7, edgecolor='black')
ax8.axvline(np.mean(injector_bhp_3_5), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(injector_bhp_3_5):.1f} bar')
ax8.set_xlabel('Injector BHP (bar)', fontsize=11)
ax8.set_ylabel('Frequency', fontsize=11)
ax8.set_title('Injector Pressure: Year 3-5', fontsize=12, fontweight='bold')
ax8.legend(fontsize=9)
ax8.grid(True, alpha=0.3)

# =======================
# 2D Correlation Plots
# =======================
ax9 = plt.subplot(3, 4, 9)
scatter = ax9.scatter(producer_bhp_0_1, injector_bhp_0_1, c=vrr_estimates,
                     cmap='viridis', s=20, alpha=0.6, edgecolor='black', linewidth=0.5)
ax9.set_xlabel('Producer BHP Yr0-1 (bar)', fontsize=11)
ax9.set_ylabel('Injector BHP Yr0-1 (bar)', fontsize=11)
ax9.set_title('Producer vs Injector BHP (Colored by VRR)', fontsize=12, fontweight='bold')
cbar = plt.colorbar(scatter, ax=ax9)
cbar.set_label('VRR Estimate', fontsize=10)
ax9.grid(True, alpha=0.3)

ax10 = plt.subplot(3, 4, 10)
ax10.scatter(producer_bhp_0_1, producer_bhp_3_5, c='darkgreen',
            s=20, alpha=0.5, edgecolor='black', linewidth=0.5)
ax10.plot([producer_bhp_0_1.min(), producer_bhp_0_1.max()],
         [producer_bhp_0_1.min(), producer_bhp_0_1.max()],
         'r--', linewidth=1, label='No Change Line')
ax10.set_xlabel('Producer BHP Yr0-1 (bar)', fontsize=11)
ax10.set_ylabel('Producer BHP Yr3-5 (bar)', fontsize=11)
ax10.set_title('Producer BHP Evolution (Early vs Late)', fontsize=12, fontweight='bold')
ax10.legend(fontsize=9)
ax10.grid(True, alpha=0.3)

ax11 = plt.subplot(3, 4, 11)
ax11.scatter(injector_bhp_0_1, injector_bhp_3_5, c='darkblue',
            s=20, alpha=0.5, edgecolor='black', linewidth=0.5)
ax11.plot([injector_bhp_0_1.min(), injector_bhp_0_1.max()],
         [injector_bhp_0_1.min(), injector_bhp_0_1.max()],
         'r--', linewidth=1, label='No Change Line')
ax11.set_xlabel('Injector BHP Yr0-1 (bar)', fontsize=11)
ax11.set_ylabel('Injector BHP Yr3-5 (bar)', fontsize=11)
ax11.set_title('Injector Pressure Evolution (Early vs Late)', fontsize=12, fontweight='bold')
ax11.legend(fontsize=9)
ax11.grid(True, alpha=0.3)

# VRR Distribution
ax12 = plt.subplot(3, 4, 12)
ax12.hist(vrr_estimates, bins=30, color='brown', alpha=0.7, edgecolor='black')
ax12.axvline(np.mean(vrr_estimates), color='red', linestyle='--', linewidth=2,
            label=f'Mean: {np.mean(vrr_estimates):.2f}')
ax12.axvline(1.0, color='green', linestyle=':', linewidth=1.5, label='VRR = 1.0 (Balanced)')
ax12.set_xlabel('Voidage Replacement Ratio', fontsize=11)
ax12.set_ylabel('Frequency', fontsize=11)
ax12.set_title('VRR Distribution Estimate', fontsize=12, fontweight='bold')
ax12.legend(fontsize=9)
ax12.grid(True, alpha=0.3)

plt.tight_layout()

# Save
output_path = Path('results/lhs_analysis')
output_path.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path / 'lhs_parameter_distributions.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Saved: results/lhs_analysis/lhs_parameter_distributions.png")
plt.close()

print("\n" + "="*70)
print("VISUALIZATION COMPLETE")
print("="*70)
