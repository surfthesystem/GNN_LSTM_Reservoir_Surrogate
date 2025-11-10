#!/usr/bin/env python3
"""
Convert OPM Flow simulation results to NPZ format for GNN-LSTM training.

Reads UNSMRY files and creates NPZ files with well rates and other data.

Usage:
    python ml/scripts/convert_opm_to_npz.py --opm-dir opm_simulator/simulation_results --output-dir ml/data/npz_scenarios
"""

import argparse
import numpy as np
from pathlib import Path
from resdata.summary import Summary
from tqdm import tqdm
import sys

def convert_scenario_to_npz(scenario_path, output_path):
    """
    Convert one OPM scenario to NPZ format.

    Args:
        scenario_path: Path to scenario directory containing UNSMRY file
        output_path: Output NPZ file path
    """
    scenario_name = scenario_path.name

    # Find UNSMRY file
    unsmry_file = scenario_path / f"{scenario_name}.UNSMRY"

    if not unsmry_file.exists():
        raise FileNotFoundError(f"UNSMRY file not found: {unsmry_file}")

    # Load summary
    summary = Summary(str(unsmry_file))

    # Get time array
    times = summary.numpy_dates
    time_deltas = times - times[0]
    time_days = (time_deltas / np.timedelta64(1, 'D')).astype(np.float32)

    # Get well lists
    wells = summary.wells()
    producers = sorted([w for w in wells if w.startswith('PROD')])
    injectors = sorted([w for w in wells if w.startswith('INJ')])

    n_producers = len(producers)
    n_injectors = len(injectors)
    n_timesteps = len(time_days)

    # Initialize arrays
    # Wells are indexed: 0-(n_prod-1) producers, n_prod-(n_prod+n_inj-1) injectors
    total_wells = n_producers + n_injectors

    well_oil_rate = np.zeros((total_wells, n_timesteps), dtype=np.float32)
    well_water_rate = np.zeros((total_wells, n_timesteps), dtype=np.float32)
    well_bhp = np.zeros((total_wells, n_timesteps), dtype=np.float32)  # Bottom-hole pressure

    # Extract producer data (oil and water production RATES, not cumulative)
    for i, well in enumerate(producers):
        # Get oil rate (WOPR = Well Oil Production Rate)
        if f"WOPR:{well}" in summary:
            well_oil_rate[i, :] = summary.numpy_vector(f"WOPR:{well}")

        # Get water rate (WWPR = Well Water Production Rate)
        if f"WWPR:{well}" in summary:
            well_water_rate[i, :] = summary.numpy_vector(f"WWPR:{well}")

        # Get bottom-hole pressure (WBHP = Well Bottom-Hole Pressure)
        if f"WBHP:{well}" in summary:
            well_bhp[i, :] = summary.numpy_vector(f"WBHP:{well}")

    # Extract injector data (water injection RATE)
    for i, well in enumerate(injectors):
        idx = n_producers + i

        # Get water injection rate (WWIR = Well Water Injection Rate)
        if f"WWIR:{well}" in summary:
            well_water_rate[idx, :] = summary.numpy_vector(f"WWIR:{well}")

        # Get bottom-hole pressure (WBHP = Well Bottom-Hole Pressure)
        if f"WBHP:{well}" in summary:
            well_bhp[idx, :] = summary.numpy_vector(f"WBHP:{well}")

        # Oil rate is zero for injectors
        well_oil_rate[idx, :] = 0.0

    # Split BHP data by well type
    producer_bhp = well_bhp[:n_producers, :]  # (n_producers, n_timesteps) in bara
    injector_bhp = well_bhp[n_producers:, :]  # (n_injectors, n_timesteps) in bara

    # Save to NPZ
    np.savez(
        output_path,
        t=time_days,
        well_oil_rate_stb=well_oil_rate,  # STB/day (stock tank barrels per day)
        well_water_rate_stb=well_water_rate,  # STB/day
        producer_bhp_bara=producer_bhp,  # bara (bar absolute)
        injector_bhp_bara=injector_bhp,  # bara
        producer_names=np.array(producers),
        injector_names=np.array(injectors),
        num_producers=n_producers,
        num_injectors=n_injectors,
    )

    return True


def main():
    parser = argparse.ArgumentParser(description='Convert OPM results to NPZ format')
    parser.add_argument('--opm-dir', default='opm_simulator/simulation_results',
                       help='Directory with OPM simulation results')
    parser.add_argument('--output-dir', default='ml/data/npz_scenarios',
                       help='Output directory for NPZ files')
    parser.add_argument('--num-scenarios', type=int, default=400,
                       help='Number of scenarios to convert')
    args = parser.parse_args()

    opm_dir = Path(args.opm_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("CONVERT OPM RESULTS TO NPZ FORMAT")
    print("=" * 80)

    print(f"\nOPM directory: {opm_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Expected scenarios: {args.num_scenarios}")

    # Find all scenario directories
    scenario_dirs = []
    for i in range(1, args.num_scenarios + 1):
        scenario_name = f"SCENARIO_{i:04d}"
        scenario_path = opm_dir / scenario_name

        if scenario_path.exists():
            scenario_dirs.append(scenario_path)

    print(f"Found {len(scenario_dirs)} scenario directories")

    if len(scenario_dirs) == 0:
        print("ERROR: No scenario directories found!")
        return 1

    # Convert each scenario
    print("\nConverting scenarios to NPZ format...")

    successful = 0
    failed = 0

    for scenario_path in tqdm(scenario_dirs):
        scenario_id = int(scenario_path.name.split('_')[1])
        output_path = output_dir / f"scenario_{scenario_id:04d}" / f"scenario_{scenario_id:04d}.npz"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            convert_scenario_to_npz(scenario_path, output_path)
            successful += 1
        except Exception as e:
            print(f"\nError converting {scenario_path.name}: {e}")
            failed += 1

    print(f"\n{'=' * 80}")
    print("CONVERSION COMPLETE")
    print("=" * 80)
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Output directory: {output_dir}")

    if successful > 0:
        # Verify one file
        sample_file = list(output_dir.glob("scenario_*/scenario_*.npz"))[0]
        print(f"\nSample file: {sample_file}")
        data = np.load(sample_file)
        print(f"  Time steps: {len(data['t'])}")
        print(f"  Producers: {data['num_producers']}")
        print(f"  Injectors: {data['num_injectors']}")
        print(f"  Oil rates shape: {data['well_oil_rate_stb'].shape}")
        print(f"  Water rates shape: {data['well_water_rate_stb'].shape}")
        print(f"  Producer BHP shape: {data['producer_bhp_bara'].shape}")
        print(f"  Producer BHP range: {data['producer_bhp_bara'].min():.1f} - {data['producer_bhp_bara'].max():.1f} bara")
        print(f"  Injector BHP shape: {data['injector_bhp_bara'].shape}")
        print(f"  Injector BHP range: {data['injector_bhp_bara'].min():.1f} - {data['injector_bhp_bara'].max():.1f} bara")

    return 0


if __name__ == '__main__':
    exit(main())
