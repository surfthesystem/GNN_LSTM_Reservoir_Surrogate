#!/usr/bin/env python3
"""
Generate field-level production rate envelope plots for all scenarios
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.interpolate import interp1d


def load_scenario_index(scenario_dir: str = 'scenarios'):
    """Load scenario index"""
    index_file = Path(scenario_dir) / 'scenario_index.json'
    with open(index_file, 'r') as f:
        return json.load(f)


def plot_field_rate_envelopes(scenario_index, output_file, npz_dir=None):
    """
    Plot field-level production rate envelopes showing range across all scenarios

    Args:
        scenario_index: Dictionary containing scenario_ids
        output_file: Path to output PNG file
        npz_dir: Directory containing NPZ files (default: ml/data/npz_scenarios)
    """
    print("\nCreating field production rate envelope plots...")

    if npz_dir is None:
        npz_dir = Path(__file__).parent.parent.parent / 'ml' / 'data' / 'npz_scenarios'
    else:
        npz_dir = Path(npz_dir)

    # Get scenario IDs
    scenario_ids = scenario_index['scenario_ids']
    n_scenarios = len(scenario_ids)
    print(f"  Processing {n_scenarios} scenarios...")

    # Load all scenarios
    times_all = []
    oil_rate_all = []
    water_prod_rate_all = []
    water_inj_rate_all = []

    for i, scenario_id in enumerate(scenario_ids):
        try:
            npz_file = npz_dir / f"scenario_{scenario_id:04d}" / f"scenario_{scenario_id:04d}.npz"

            if not npz_file.exists():
                print(f"  Warning: NPZ file not found for scenario {scenario_id}")
                continue

            data = np.load(npz_file)
            t_days = data['t']  # (31,)
            t_years = t_days / 365.25

            oil_rates = data['well_oil_rate_stb']  # (30, 31)
            water_rates = data['well_water_rate_stb']  # (30, 31)

            n_producers = int(data['num_producers'])
            n_injectors = int(data['num_injectors'])

            # Field totals (sum across wells) - rates in STB/day
            oil_rate_field = oil_rates[:n_producers, :].sum(axis=0)  # (31,)
            water_prod_field = water_rates[:n_producers, :].sum(axis=0)  # (31,)
            water_inj_field = water_rates[n_producers:n_producers+n_injectors, :].sum(axis=0)  # (31,)

            times_all.append(t_years)
            oil_rate_all.append(oil_rate_field)
            water_prod_rate_all.append(water_prod_field)
            water_inj_rate_all.append(water_inj_field)

            if (i + 1) % 100 == 0:
                print(f"    Loaded {i+1}/{n_scenarios} scenarios...")

        except Exception as e:
            print(f"  Warning: Could not load scenario {scenario_id}: {e}")
            continue

    if len(oil_rate_all) == 0:
        print("  Error: No valid NPZ files found")
        return

    print(f"  Successfully loaded {len(oil_rate_all)} scenarios")

    # Create common time grid (0 to 5 years with 100 points)
    print(f"  Creating common time grid for interpolation...")
    t_common = np.linspace(0, 5, 100)  # 100 points from 0 to 5 years

    # Interpolate all scenarios onto common time grid
    oil_rate_interp = []
    water_prod_rate_interp = []
    water_inj_rate_interp = []

    for i in range(len(oil_rate_all)):
        # Create interpolation functions
        f_oil = interp1d(times_all[i], oil_rate_all[i], kind='linear', bounds_error=False, fill_value='extrapolate')
        f_wprod = interp1d(times_all[i], water_prod_rate_all[i], kind='linear', bounds_error=False, fill_value='extrapolate')
        f_winj = interp1d(times_all[i], water_inj_rate_all[i], kind='linear', bounds_error=False, fill_value='extrapolate')

        # Interpolate onto common grid
        oil_rate_interp.append(f_oil(t_common))
        water_prod_rate_interp.append(f_wprod(t_common))
        water_inj_rate_interp.append(f_winj(t_common))

    # Use common time grid
    t_years = t_common

    # Convert to arrays
    oil_rate_all = np.array(oil_rate_interp)  # (n_scenarios, 100)
    water_prod_rate_all = np.array(water_prod_rate_interp)  # (n_scenarios, 100)
    water_inj_rate_all = np.array(water_inj_rate_interp)  # (n_scenarios, 100)

    print(f"  Interpolated to common grid: {oil_rate_all.shape}")

    # Compute percentiles
    p10_oil = np.percentile(oil_rate_all, 10, axis=0)
    p50_oil = np.percentile(oil_rate_all, 50, axis=0)
    p90_oil = np.percentile(oil_rate_all, 90, axis=0)
    min_oil = oil_rate_all.min(axis=0)
    max_oil = oil_rate_all.max(axis=0)

    p10_wprod = np.percentile(water_prod_rate_all, 10, axis=0)
    p50_wprod = np.percentile(water_prod_rate_all, 50, axis=0)
    p90_wprod = np.percentile(water_prod_rate_all, 90, axis=0)
    min_wprod = water_prod_rate_all.min(axis=0)
    max_wprod = water_prod_rate_all.max(axis=0)

    p10_winj = np.percentile(water_inj_rate_all, 10, axis=0)
    p50_winj = np.percentile(water_inj_rate_all, 50, axis=0)
    p90_winj = np.percentile(water_inj_rate_all, 90, axis=0)
    min_winj = water_inj_rate_all.min(axis=0)
    max_winj = water_inj_rate_all.max(axis=0)

    # Create figure
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14))
    fig.suptitle(f'Field-Level Production Rate Envelopes ({len(oil_rate_all)} Scenarios)',
                fontsize=16, fontweight='bold', y=0.995)

    # Plot 1: Oil Production Rate
    ax1.fill_between(t_years, min_oil, max_oil, alpha=0.15, color='darkgreen', label='Min-Max Range')
    ax1.fill_between(t_years, p10_oil, p90_oil, alpha=0.3, color='green', label='P10-P90 Range')
    ax1.plot(t_years, p50_oil, 'g-', linewidth=3, label='P50 (Median)')
    ax1.plot(t_years, p10_oil, 'g--', linewidth=1.5, alpha=0.7, label='P10')
    ax1.plot(t_years, p90_oil, 'g--', linewidth=1.5, alpha=0.7, label='P90')

    ax1.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Oil Production Rate (STB/day)', fontsize=12, fontweight='bold')
    ax1.set_title('Oil Production Rate - Field Total', fontsize=13, fontweight='bold')
    ax1.grid(alpha=0.3, linestyle='--')
    ax1.legend(fontsize=10, loc='upper right')

    # Add statistics text
    initial_p50 = p50_oil[0]
    final_p50 = p50_oil[-1]
    stats_text = f'Rate Statistics:\n'
    stats_text += f'Initial P50: {initial_p50:.0f} STB/day\n'
    stats_text += f'Final P50: {final_p50:.0f} STB/day\n'
    stats_text += f'Decline: {(1 - final_p50/initial_p50)*100:.1f}%\n'
    stats_text += f'\nFinal (5 years):\n'
    stats_text += f'P90: {p90_oil[-1]:.0f} STB/day\n'
    stats_text += f'P50: {final_p50:.0f} STB/day\n'
    stats_text += f'P10: {p10_oil[-1]:.0f} STB/day'

    ax1.text(0.98, 0.97, stats_text, transform=ax1.transAxes,
            fontfamily='monospace', fontsize=9, verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

    # Plot 2: Water Production Rate
    ax2.fill_between(t_years, min_wprod, max_wprod, alpha=0.15, color='darkblue', label='Min-Max Range')
    ax2.fill_between(t_years, p10_wprod, p90_wprod, alpha=0.3, color='blue', label='P10-P90 Range')
    ax2.plot(t_years, p50_wprod, 'b-', linewidth=3, label='P50 (Median)')
    ax2.plot(t_years, p10_wprod, 'b--', linewidth=1.5, alpha=0.7, label='P10')
    ax2.plot(t_years, p90_wprod, 'b--', linewidth=1.5, alpha=0.7, label='P90')

    ax2.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Water Production Rate (STB/day)', fontsize=12, fontweight='bold')
    ax2.set_title('Water Production Rate - Field Total', fontsize=13, fontweight='bold')
    ax2.grid(alpha=0.3, linestyle='--')
    ax2.legend(fontsize=10, loc='upper left')

    # Add statistics text
    initial_p50_wp = p50_wprod[0]
    final_p50_wp = p50_wprod[-1]
    stats_text = f'Rate Statistics:\n'
    stats_text += f'Initial P50: {initial_p50_wp:.0f} STB/day\n'
    stats_text += f'Final P50: {final_p50_wp:.0f} STB/day\n'
    if initial_p50_wp > 0:
        stats_text += f'Increase: {(final_p50_wp/initial_p50_wp - 1)*100:.1f}%\n'
    stats_text += f'\nFinal (5 years):\n'
    stats_text += f'P90: {p90_wprod[-1]:.0f} STB/day\n'
    stats_text += f'P50: {final_p50_wp:.0f} STB/day\n'
    stats_text += f'P10: {p10_wprod[-1]:.0f} STB/day'

    ax2.text(0.98, 0.97, stats_text, transform=ax2.transAxes,
            fontfamily='monospace', fontsize=9, verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

    # Plot 3: Water Injection Rate
    ax3.fill_between(t_years, min_winj, max_winj, alpha=0.15, color='darkred', label='Min-Max Range')
    ax3.fill_between(t_years, p10_winj, p90_winj, alpha=0.3, color='red', label='P10-P90 Range')
    ax3.plot(t_years, p50_winj, 'r-', linewidth=3, label='P50 (Median)')
    ax3.plot(t_years, p10_winj, 'r--', linewidth=1.5, alpha=0.7, label='P10')
    ax3.plot(t_years, p90_winj, 'r--', linewidth=1.5, alpha=0.7, label='P90')

    ax3.set_xlabel('Time (years)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Water Injection Rate (STB/day)', fontsize=12, fontweight='bold')
    ax3.set_title('Water Injection Rate - Field Total', fontsize=13, fontweight='bold')
    ax3.grid(alpha=0.3, linestyle='--')
    ax3.legend(fontsize=10, loc='upper right')

    # Add statistics text
    initial_p50_wi = p50_winj[0]
    final_p50_wi = p50_winj[-1]
    stats_text = f'Rate Statistics:\n'
    stats_text += f'Initial P50: {initial_p50_wi:.0f} STB/day\n'
    stats_text += f'Final P50: {final_p50_wi:.0f} STB/day\n'
    if initial_p50_wi > 0:
        change = (final_p50_wi/initial_p50_wi - 1)*100
        stats_text += f'Change: {change:+.1f}%\n'
    stats_text += f'\nFinal (5 years):\n'
    stats_text += f'P90: {p90_winj[-1]:.0f} STB/day\n'
    stats_text += f'P50: {final_p50_wi:.0f} STB/day\n'
    stats_text += f'P10: {p10_winj[-1]:.0f} STB/day'

    ax3.text(0.98, 0.97, stats_text, transform=ax3.transAxes,
            fontfamily='monospace', fontsize=9, verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))

    plt.tight_layout()

    # Save figure
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved: {output_file}")
    print(f"  File size: {output_file.stat().st_size / 1024:.1f} KB")

    plt.close()


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description='Generate field production rate envelope plots')
    parser.add_argument('--scenario-dir', type=str,
                       default='opm_simulator/scenarios',
                       help='Directory containing scenario_index.json')
    parser.add_argument('--npz-dir', type=str,
                       default='ml/data/npz_scenarios',
                       help='Directory containing NPZ files')
    parser.add_argument('--output-file', type=str,
                       default='opm_simulator/scenarios/analysis/field_rate_envelopes.png',
                       help='Output PNG file')

    args = parser.parse_args()

    # Load scenario index
    print("Loading scenario index...")
    scenario_index = load_scenario_index(args.scenario_dir)
    print(f"Found {scenario_index['total_scenarios']} scenarios")

    # Generate plot
    plot_field_rate_envelopes(scenario_index, args.output_file, args.npz_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
