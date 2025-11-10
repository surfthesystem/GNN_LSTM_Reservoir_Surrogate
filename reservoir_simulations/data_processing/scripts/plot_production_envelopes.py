#!/usr/bin/env python3
"""
Production Envelope Visualization

Generates field-level production envelopes (P10/P50/P90) across all 400 scenarios.

Reads NPZ files and creates:
- Cumulative oil production envelope
- Cumulative water production envelope
- Cumulative water injection envelope
- Production rate envelopes

Output: data_processing/figures/production_envelopes.png

Usage:
    python plot_production_envelopes.py --npz-dir ../npz_data --output-dir ../figures
"""

import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import interpolate
from tqdm import tqdm

def load_all_scenarios(npz_dir, num_scenarios=400):
    """
    Load all scenario NPZ files and extract production data.

    Returns:
        dict with keys:
            - times: list of time arrays (varying lengths)
            - field_oil_cumulative: list of cumulative oil production arrays
            - field_water_cumulative: list of cumulative water production arrays
            - field_injection_cumulative: list of cumulative water injection arrays
    """
    npz_dir = Path(npz_dir)

    times = []
    field_oil_cumulative = []
    field_water_cumulative = []
    field_injection_cumulative = []

    successful = 0

    print(f"\nLoading {num_scenarios} scenarios from {npz_dir}...")

    for scenario_id in tqdm(range(1, num_scenarios + 1)):
        npz_file = npz_dir / f"scenario_{scenario_id:04d}" / f"scenario_{scenario_id:04d}.npz"

        if not npz_file.exists():
            continue

        try:
            data = np.load(npz_file)

            t = data['t']  # days
            well_oil_rate = data['well_oil_rate_stb']  # (n_wells, n_timesteps)
            well_water_rate = data['well_water_rate_stb']  # (n_wells, n_timesteps)
            num_producers = int(data['num_producers'])

            # Split producers and injectors
            producer_oil_rate = well_oil_rate[:num_producers, :]  # (n_prod, n_timesteps)
            producer_water_rate = well_water_rate[:num_producers, :]  # (n_prod, n_timesteps)
            injector_water_rate = well_water_rate[num_producers:, :]  # (n_inj, n_timesteps)

            # Field totals (sum across all wells)
            field_oil_rate = producer_oil_rate.sum(axis=0)  # (n_timesteps,)
            field_water_rate = producer_water_rate.sum(axis=0)  # (n_timesteps,)
            field_injection_rate = injector_water_rate.sum(axis=0)  # (n_timesteps,)

            # Cumulative production (trapezoidal integration)
            field_oil_cum = np.zeros_like(t)
            field_water_cum = np.zeros_like(t)
            field_injection_cum = np.zeros_like(t)

            for i in range(1, len(t)):
                dt = t[i] - t[i-1]
                field_oil_cum[i] = field_oil_cum[i-1] + 0.5 * (field_oil_rate[i] + field_oil_rate[i-1]) * dt
                field_water_cum[i] = field_water_cum[i-1] + 0.5 * (field_water_rate[i] + field_water_rate[i-1]) * dt
                field_injection_cum[i] = field_injection_cum[i-1] + 0.5 * (field_injection_rate[i] + field_injection_rate[i-1]) * dt

            times.append(t)
            field_oil_cumulative.append(field_oil_cum)
            field_water_cumulative.append(field_water_cum)
            field_injection_cumulative.append(field_injection_cum)

            successful += 1

        except Exception as e:
            print(f"\nWarning: Failed to load scenario {scenario_id}: {e}")
            continue

    print(f"\nSuccessfully loaded {successful}/{num_scenarios} scenarios")

    return {
        'times': times,
        'field_oil_cumulative': field_oil_cumulative,
        'field_water_cumulative': field_water_cumulative,
        'field_injection_cumulative': field_injection_cumulative,
    }


def interpolate_to_common_time(times, values, common_time):
    """
    Interpolate all scenarios to a common time grid.

    Args:
        times: list of time arrays (varying lengths)
        values: list of value arrays (varying lengths)
        common_time: target time array

    Returns:
        interpolated_values: (n_scenarios, len(common_time))
    """
    n_scenarios = len(times)
    n_timesteps = len(common_time)

    interpolated = np.zeros((n_scenarios, n_timesteps))

    for i in range(n_scenarios):
        if len(times[i]) < 2:
            continue

        # Interpolate to common time grid
        f = interpolate.interp1d(times[i], values[i],
                                 kind='linear',
                                 bounds_error=False,
                                 fill_value=(values[i][0], values[i][-1]))
        interpolated[i, :] = f(common_time)

    return interpolated


def plot_envelopes(data, output_path):
    """
    Create production envelope plots.

    Args:
        data: dict from load_all_scenarios()
        output_path: output file path
    """
    # Define common time grid (0 to 1825 days = 5 years)
    common_time = np.linspace(0, 1825, 100)

    # Interpolate all scenarios to common time
    print("\nInterpolating to common time grid...")
    oil_interp = interpolate_to_common_time(
        data['times'],
        data['field_oil_cumulative'],
        common_time
    )
    water_interp = interpolate_to_common_time(
        data['times'],
        data['field_water_cumulative'],
        common_time
    )
    injection_interp = interpolate_to_common_time(
        data['times'],
        data['field_injection_cumulative'],
        common_time
    )

    # Calculate percentiles and extremes
    print("Calculating min/P10/P50/P90/max envelopes...")
    oil_min = np.min(oil_interp, axis=0)
    oil_p10 = np.percentile(oil_interp, 10, axis=0)
    oil_p50 = np.percentile(oil_interp, 50, axis=0)
    oil_p90 = np.percentile(oil_interp, 90, axis=0)
    oil_max = np.max(oil_interp, axis=0)

    water_min = np.min(water_interp, axis=0)
    water_p10 = np.percentile(water_interp, 10, axis=0)
    water_p50 = np.percentile(water_interp, 50, axis=0)
    water_p90 = np.percentile(water_interp, 90, axis=0)
    water_max = np.max(water_interp, axis=0)

    injection_p10 = np.percentile(injection_interp, 10, axis=0)
    injection_p50 = np.percentile(injection_interp, 50, axis=0)
    injection_p90 = np.percentile(injection_interp, 90, axis=0)

    # Convert days to years
    time_years = common_time / 365.25

    # Create figure - 2 subplots for oil and water production only
    print("Creating plots...")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Plot 1: Cumulative Oil Production
    ax = axes[0]
    # Min to P10 range (lightest)
    ax.fill_between(time_years, oil_min / 1e6, oil_p10 / 1e6,
                     alpha=0.15, color='green', label='Min-P10')
    # P10 to P90 range (medium)
    ax.fill_between(time_years, oil_p10 / 1e6, oil_p90 / 1e6,
                     alpha=0.3, color='green', label='P10-P90')
    # P90 to Max range (lightest)
    ax.fill_between(time_years, oil_p90 / 1e6, oil_max / 1e6,
                     alpha=0.15, color='green', label='P90-Max')

    # Plot percentile lines
    ax.plot(time_years, oil_p50 / 1e6, 'g-', linewidth=2.5, label='P50 (Median)')
    ax.plot(time_years, oil_p10 / 1e6, 'g--', linewidth=1.5, alpha=0.8, label='P10')
    ax.plot(time_years, oil_p90 / 1e6, 'g--', linewidth=1.5, alpha=0.8, label='P90')
    ax.plot(time_years, oil_min / 1e6, 'g:', linewidth=1, alpha=0.6, label='Min')
    ax.plot(time_years, oil_max / 1e6, 'g:', linewidth=1, alpha=0.6, label='Max')

    # Set y-axis limits to show full range with margin
    y_min = oil_min.min() / 1e6
    y_max = oil_max.max() / 1e6
    y_margin = (y_max - y_min) * 0.05
    ax.set_ylim(y_min - y_margin, y_max + y_margin)

    ax.set_xlabel('Time (years)', fontsize=13)
    ax.set_ylabel('Cumulative Oil Production (MMstb)', fontsize=13)
    ax.set_title('Field Cumulative Oil Production Envelope (400 Scenarios)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 5)
    ax.tick_params(labelsize=11)

    # Plot 2: Cumulative Water Production
    ax = axes[1]
    # Min to P10 range (lightest)
    ax.fill_between(time_years, water_min / 1e6, water_p10 / 1e6,
                     alpha=0.15, color='blue', label='Min-P10')
    # P10 to P90 range (medium)
    ax.fill_between(time_years, water_p10 / 1e6, water_p90 / 1e6,
                     alpha=0.3, color='blue', label='P10-P90')
    # P90 to Max range (lightest)
    ax.fill_between(time_years, water_p90 / 1e6, water_max / 1e6,
                     alpha=0.15, color='blue', label='P90-Max')

    # Plot percentile lines
    ax.plot(time_years, water_p50 / 1e6, 'b-', linewidth=2.5, label='P50 (Median)')
    ax.plot(time_years, water_p10 / 1e6, 'b--', linewidth=1.5, alpha=0.8, label='P10')
    ax.plot(time_years, water_p90 / 1e6, 'b--', linewidth=1.5, alpha=0.8, label='P90')
    ax.plot(time_years, water_min / 1e6, 'b:', linewidth=1, alpha=0.6, label='Min')
    ax.plot(time_years, water_max / 1e6, 'b:', linewidth=1, alpha=0.6, label='Max')

    # Set y-axis limits to show full range with margin
    y_min = water_min.min() / 1e6
    y_max = water_max.max() / 1e6
    y_margin = (y_max - y_min) * 0.05
    ax.set_ylim(y_min - y_margin, y_max + y_margin)

    ax.set_xlabel('Time (years)', fontsize=13)
    ax.set_ylabel('Cumulative Water Production (MMstb)', fontsize=13)
    ax.set_title('Field Cumulative Water Production Envelope (400 Scenarios)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 5)
    ax.tick_params(labelsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved figure to {output_path}")

    # Print statistics
    print("\n" + "="*70)
    print("PRODUCTION ENVELOPE STATISTICS (at 5 years)")
    print("="*70)
    print(f"\nCumulative Oil Production (MMstb):")
    print(f"  Min: {oil_min[-1]/1e6:.2f}")
    print(f"  P10: {oil_p10[-1]/1e6:.2f}")
    print(f"  P50: {oil_p50[-1]/1e6:.2f}")
    print(f"  P90: {oil_p90[-1]/1e6:.2f}")
    print(f"  Max: {oil_max[-1]/1e6:.2f}")
    print(f"  Full Range (Min-Max): {oil_max[-1]/1e6 - oil_min[-1]/1e6:.2f} MMstb")
    print(f"  P10-P90 Range: {oil_p90[-1]/1e6 - oil_p10[-1]/1e6:.2f} MMstb")

    print(f"\nCumulative Water Production (MMstb):")
    print(f"  Min: {water_min[-1]/1e6:.2f}")
    print(f"  P10: {water_p10[-1]/1e6:.2f}")
    print(f"  P50: {water_p50[-1]/1e6:.2f}")
    print(f"  P90: {water_p90[-1]/1e6:.2f}")
    print(f"  Max: {water_max[-1]/1e6:.2f}")
    print(f"  Full Range (Min-Max): {water_max[-1]/1e6 - water_min[-1]/1e6:.2f} MMstb")
    print(f"  P10-P90 Range: {water_p90[-1]/1e6 - water_p10[-1]/1e6:.2f} MMstb")

    print(f"\nCumulative Water Injection (MMstb):")
    print(f"  P10: {injection_p10[-1]/1e6:.2f}")
    print(f"  P50: {injection_p50[-1]/1e6:.2f}")
    print(f"  P90: {injection_p90[-1]/1e6:.2f}")
    print(f"  Range: {injection_p90[-1]/1e6 - injection_p10[-1]/1e6:.2f} MMstb")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Plot production envelopes from NPZ scenarios')
    parser.add_argument('--npz-dir', type=str, default='../npz_data',
                       help='Directory containing NPZ scenario subdirectories')
    parser.add_argument('--output-dir', type=str, default='../figures',
                       help='Output directory for figures')
    parser.add_argument('--num-scenarios', type=int, default=400,
                       help='Number of scenarios to process')

    args = parser.parse_args()

    npz_dir = Path(args.npz_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("PRODUCTION ENVELOPE VISUALIZATION")
    print("="*70)
    print(f"\nNPZ directory: {npz_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Number of scenarios: {args.num_scenarios}")

    # Load all scenarios
    data = load_all_scenarios(npz_dir, args.num_scenarios)

    if len(data['times']) == 0:
        print("\nERROR: No scenarios loaded. Check NPZ directory path.")
        return 1

    # Create plots
    output_path = output_dir / 'production_envelopes.png'
    plot_envelopes(data, output_path)

    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)

    return 0


if __name__ == '__main__':
    exit(main())
