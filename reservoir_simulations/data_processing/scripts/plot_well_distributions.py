#!/usr/bin/env python3
"""
Per-Well Cumulative Production Distribution Plots

Shows distribution of final cumulative production across all 400 scenarios
for each individual well.

Creates:
- 24 producer histograms (final cumulative oil production)
- 6 injector histograms (final cumulative water injection)

Output: data_processing/figures/well_cumulative_distributions.png

Usage:
    python plot_well_distributions.py --npz-dir ../npz_data --output-dir ../figures
"""

import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

def load_final_well_production(npz_dir, num_scenarios=400):
    """
    Load final cumulative production for each well across all scenarios.

    Returns:
        dict with keys:
            - producer_names: list of producer well names
            - injector_names: list of injector well names
            - producer_oil: (n_scenarios, n_producers) - final cumulative oil (stb)
            - producer_water: (n_scenarios, n_producers) - final cumulative water (stb)
            - injector_water: (n_scenarios, n_injectors) - final cumulative injection (stb)
    """
    npz_dir = Path(npz_dir)

    # Storage for all scenarios
    producer_oil_all = []
    producer_water_all = []
    injector_water_all = []
    producer_names = None
    injector_names = None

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

            # Get well names (only once)
            if producer_names is None:
                producer_names = [str(name) for name in data['producer_names']]
                injector_names = [str(name) for name in data['injector_names']]

            # Split producers and injectors
            producer_oil_rate = well_oil_rate[:num_producers, :]  # (n_prod, n_timesteps)
            producer_water_rate = well_water_rate[:num_producers, :]  # (n_prod, n_timesteps)
            injector_water_rate = well_water_rate[num_producers:, :]  # (n_inj, n_timesteps)

            # Calculate cumulative production for each well (trapezoidal integration)
            n_producers = producer_oil_rate.shape[0]
            n_injectors = injector_water_rate.shape[0]
            n_timesteps = len(t)

            producer_oil_cum = np.zeros(n_producers)
            producer_water_cum = np.zeros(n_producers)
            injector_water_cum = np.zeros(n_injectors)

            # Integrate for each well
            for i in range(1, n_timesteps):
                dt = t[i] - t[i-1]

                for p in range(n_producers):
                    producer_oil_cum[p] += 0.5 * (producer_oil_rate[p, i] + producer_oil_rate[p, i-1]) * dt
                    producer_water_cum[p] += 0.5 * (producer_water_rate[p, i] + producer_water_rate[p, i-1]) * dt

                for inj in range(n_injectors):
                    injector_water_cum[inj] += 0.5 * (injector_water_rate[inj, i] + injector_water_rate[inj, i-1]) * dt

            # Store final cumulative values
            producer_oil_all.append(producer_oil_cum)
            producer_water_all.append(producer_water_cum)
            injector_water_all.append(injector_water_cum)

            successful += 1

        except Exception as e:
            print(f"\nWarning: Failed to load scenario {scenario_id}: {e}")
            continue

    print(f"\nSuccessfully loaded {successful}/{num_scenarios} scenarios")

    if successful == 0:
        raise ValueError("No scenarios loaded successfully")

    # Convert to arrays: (n_scenarios, n_wells)
    producer_oil_all = np.array(producer_oil_all)
    producer_water_all = np.array(producer_water_all)
    injector_water_all = np.array(injector_water_all)

    return {
        'producer_names': producer_names,
        'injector_names': injector_names,
        'producer_oil': producer_oil_all,
        'producer_water': producer_water_all,
        'injector_water': injector_water_all,
    }


def plot_producer_distributions(data, output_path):
    """
    Plot histogram of final cumulative oil production for each producer.

    Args:
        data: dict from load_final_well_production()
        output_path: output file path
    """
    producer_oil = data['producer_oil']  # (n_scenarios, n_producers)
    producer_names = data['producer_names']

    n_producers = len(producer_names)

    # Create grid layout: 6 rows x 4 columns = 24 producers
    fig, axes = plt.subplots(6, 4, figsize=(16, 18))
    axes = axes.flatten()

    print("\nCreating producer distribution plots...")

    for i, well_name in enumerate(producer_names):
        ax = axes[i]

        # Get final cumulative oil for this well across all scenarios
        well_oil = producer_oil[:, i] / 1e3  # Convert to Mstb

        # Plot histogram
        ax.hist(well_oil, bins=30, color='green', alpha=0.7, edgecolor='black')

        # Statistics
        p10 = np.percentile(well_oil, 10)
        p50 = np.percentile(well_oil, 50)
        p90 = np.percentile(well_oil, 90)

        # Add vertical lines for percentiles
        ax.axvline(p50, color='darkgreen', linewidth=2, linestyle='-', label=f'P50: {p50:.1f}')
        ax.axvline(p10, color='darkgreen', linewidth=1, linestyle='--', alpha=0.7, label=f'P10: {p10:.1f}')
        ax.axvline(p90, color='darkgreen', linewidth=1, linestyle='--', alpha=0.7, label=f'P90: {p90:.1f}')

        ax.set_xlabel('Cumulative Oil (Mstb)', fontsize=9)
        ax.set_ylabel('Frequency', fontsize=9)
        ax.set_title(f'{well_name}', fontsize=10, fontweight='bold')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Producer Cumulative Oil Production Distribution (400 Scenarios)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved producer distributions to {output_path}")

    # Print statistics
    print("\n" + "="*70)
    print("PRODUCER STATISTICS (Final Cumulative Oil, Mstb)")
    print("="*70)
    for i, well_name in enumerate(producer_names):
        well_oil = producer_oil[:, i] / 1e3
        p10 = np.percentile(well_oil, 10)
        p50 = np.percentile(well_oil, 50)
        p90 = np.percentile(well_oil, 90)
        print(f"{well_name:12s}: P10={p10:7.1f}  P50={p50:7.1f}  P90={p90:7.1f}  Range={p90-p10:7.1f}")


def plot_injector_distributions(data, output_path):
    """
    Plot histogram of final cumulative water injection for each injector.

    Args:
        data: dict from load_final_well_production()
        output_path: output file path
    """
    injector_water = data['injector_water']  # (n_scenarios, n_injectors)
    injector_names = data['injector_names']

    n_injectors = len(injector_names)

    # Create grid layout: 2 rows x 3 columns = 6 injectors
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    print("\nCreating injector distribution plots...")

    for i, well_name in enumerate(injector_names):
        ax = axes[i]

        # Get final cumulative injection for this well across all scenarios
        well_injection = injector_water[:, i] / 1e3  # Convert to Mstb

        # Plot histogram
        ax.hist(well_injection, bins=30, color='red', alpha=0.7, edgecolor='black')

        # Statistics
        p10 = np.percentile(well_injection, 10)
        p50 = np.percentile(well_injection, 50)
        p90 = np.percentile(well_injection, 90)

        # Add vertical lines for percentiles
        ax.axvline(p50, color='darkred', linewidth=2, linestyle='-', label=f'P50: {p50:.1f}')
        ax.axvline(p10, color='darkred', linewidth=1, linestyle='--', alpha=0.7, label=f'P10: {p10:.1f}')
        ax.axvline(p90, color='darkred', linewidth=1, linestyle='--', alpha=0.7, label=f'P90: {p90:.1f}')

        ax.set_xlabel('Cumulative Injection (Mstb)', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=10)
        ax.set_title(f'{well_name}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.3)

    plt.suptitle('Injector Cumulative Water Injection Distribution (400 Scenarios)',
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.995])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved injector distributions to {output_path}")

    # Print statistics
    print("\n" + "="*70)
    print("INJECTOR STATISTICS (Final Cumulative Injection, Mstb)")
    print("="*70)
    for i, well_name in enumerate(injector_names):
        well_injection = injector_water[:, i] / 1e3
        p10 = np.percentile(well_injection, 10)
        p50 = np.percentile(well_injection, 50)
        p90 = np.percentile(well_injection, 90)
        print(f"{well_name:12s}: P10={p10:7.1f}  P50={p50:7.1f}  P90={p90:7.1f}  Range={p90-p10:7.1f}")


def main():
    parser = argparse.ArgumentParser(description='Plot per-well cumulative production distributions')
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
    print("PER-WELL CUMULATIVE PRODUCTION DISTRIBUTIONS")
    print("="*70)
    print(f"\nNPZ directory: {npz_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Number of scenarios: {args.num_scenarios}")

    # Load all scenarios
    data = load_final_well_production(npz_dir, args.num_scenarios)

    # Create producer distributions
    producer_output = output_dir / 'producer_cumulative_distributions.png'
    plot_producer_distributions(data, producer_output)

    # Create injector distributions
    injector_output = output_dir / 'injector_cumulative_distributions.png'
    plot_injector_distributions(data, injector_output)

    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)

    return 0


if __name__ == '__main__':
    exit(main())
